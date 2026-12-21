import cv2
import time
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor
import os
from pynput import keyboard
import asyncio


class CorrectionOutput(BaseModel):
    list_of_changes: str
    corrected_text: str


class MouthIt:
    def __init__(self, corrector="none", mode="both", mic="auto"):
        self.vsr_model = None

        # what to recognise from: "audio" (mic + Whisper), "lips" (camera only) or "both"
        if mode not in ("audio", "lips", "both"):
            raise ValueError(f"mode must be audio, lips or both, got {mode!r}")
        self.mode = mode
        self.use_audio = mode in ("audio", "both")
        self.use_lips = mode in ("lips", "both")
        self.mic = None
        self.pending_audio = None
        if self.use_audio:
            import audio as audio_mod
            self.audio_mod = audio_mod
            self.mic = audio_mod.MicRecorder(mic)
            print(f"Microphone: {self.mic.device_name}", flush=True)
            print("Loading Whisper speech model...", flush=True)
            audio_mod.warm_up()

        # how raw VSR output is cleaned up before typing: "claude", "ollama" or "none"
        if corrector not in ("claude", "ollama", "none"):
            raise ValueError(f"corrector must be claude, ollama or none, got {corrector!r}")
        self.corrector = corrector

        # flag to toggle recording
        self.recording = False

        # thread stuff
        self.executor = ThreadPoolExecutor(max_workers=1)

        # video params
        self.output_prefix = "webcam"
        # full camera resolution and light compression: the lip reader crops the mouth,
        # so a sharper image gives it far more to work with than the old 1/3-size, q25 frames
        self.res_factor = 1
        self.frame_compression = 90
        self.min_clip_seconds = 1 if self.mode == "audio" else 2

        # setup keyboard controller for typing
        self.kbd_controller = keyboard.Controller()

        # setup the correction client for the chosen corrector
        self.ollama_client = None
        self.claude_client = None
        if self.corrector == "ollama":
            from ollama import AsyncClient
            self.ollama_client = AsyncClient()
        elif self.corrector == "claude":
            import anthropic
            # only used if you explicitly run with corrector=claude; reads ANTHROPIC_API_KEY
            self.claude_client = anthropic.AsyncAnthropic()

        # setup asyncio event loop in background thread
        self.loop = asyncio.new_event_loop()
        self.async_thread = ThreadPoolExecutor(max_workers=1)
        self.async_thread.submit(self._run_event_loop)

        # sequence tracking to ensure outputs are typed in order
        self.next_sequence_to_type = 0
        self.current_sequence = 0  # counter for assigning sequence numbers
        self.typing_lock = None  # will be created in async loop
        self._init_async_resources()

        # setup global hotkey for toggling recording with option/alt key
        self.hotkey = keyboard.GlobalHotKeys({
            '<alt>': self.toggle_recording
        })
        self.hotkey.start()

    def _run_event_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def _init_async_resources(self):
        """Initialize async resources in the async loop"""
        future = asyncio.run_coroutine_threadsafe(
            self._create_async_lock(), self.loop)
        future.result()  # wait for it to complete

    async def _create_async_lock(self):
        """Create asyncio.Lock and Condition in the event loop's context"""
        self.typing_lock = asyncio.Lock()
        self.typing_condition = asyncio.Condition(self.typing_lock)

    def toggle_recording(self):
        # toggle recording (Option key or Space); the mic follows the camera
        if not self.recording:
            if self.mic:
                self.mic.start()
            self.recording = True
        else:
            self.recording = False
            if self.mic:
                self.pending_audio = self.mic.stop()

    @staticmethod
    def _as_sentence(text):
        # tidy text into one sentence ending in punctuation plus a trailing space
        text = text.strip()
        if not text:
            return ''
        if text.isupper():
            text = text.lower()
        text = text[0].upper() + text[1:]
        if text[-1] not in ['.', '?', '!']:
            text += '.'
        return text + ' '

    async def _type_in_order(self, text, sequence_num):
        # type text once every earlier clip has been typed, so output keeps recording order
        async with self.typing_condition:
            while self.next_sequence_to_type != sequence_num:
                await self.typing_condition.wait()
            try:
                if text:
                    self.kbd_controller.type(text)
            finally:
                self.next_sequence_to_type += 1
                self.typing_condition.notify_all()

    async def type_raw_output_async(self, output, sequence_num):
        text = self._as_sentence(output)
        await self._type_in_order(text, sequence_num)
        return text

    CLAUDE_SYSTEM_PROMPT = (
        "You do the final formatting step for a speech-to-text tool. The recognition models have "
        "already produced the words; your job is light finishing, not rewriting.\n\n"
        "Input: LIPS (from a lip-reading model, all caps) and/or AUDIO (from a speech model on "
        "the microphone; may be empty).\n\n"
        "Do:\n"
        "- Start from AUDIO if it has words, otherwise from LIPS.\n"
        "- Fix capitalization and add punctuation.\n"
        "- Replace a single word only when it is clearly not a real word, or when the other "
        "transcript plainly has the right one.\n\n"
        "Do not: rephrase, reorder, shorten, summarize, drop phrases, replace names, or add words. "
        "Keep the transcript's wording even if it sounds odd.\n\n"
        "Reply with the finished text only. If there are no words at all, reply exactly: <empty>"
    )

    async def correct_with_claude_async(self, audio_text, lips_text, sequence_num):
        # combine and correct the transcripts with Claude; fall back to the best raw text on failure
        import anthropic
        text = self._as_sentence(audio_text or lips_text)
        parts = []
        if self.use_audio:
            parts.append(f"AUDIO: {audio_text or '(empty)'}")
        if self.use_lips:
            parts.append(f"LIPS: {lips_text or '(empty)'}")
        try:
            response = await self.claude_client.beta.messages.create(
                model="claude-opus-5-5",
                max_tokens=1024,
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=self.CLAUDE_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": "\n".join(parts)}],
            )
            if response.stop_reason == "refusal":
                print("Claude declined to correct this one; typing raw output.", flush=True)
            else:
                corrected = "".join(b.text for b in response.content if b.type == "text").strip()
                if corrected == "<empty>":
                    text = ""
                    print("Nothing recognisable in that clip; nothing typed.", flush=True)
                elif corrected:
                    text = self._as_sentence(corrected)
                    print(f"\033[48;5;28m\033[97m\033[1m FINAL \033[0m: {text}", flush=True)
        except anthropic.AuthenticationError:
            print("Claude correction: invalid API key; typing raw output.", flush=True)
        except anthropic.APIConnectionError:
            print("Claude correction: no internet connection; typing raw output.", flush=True)
        except anthropic.APIStatusError as e:
            print(f"Claude correction failed ({e.status_code}): {e.message}; typing raw output.", flush=True)
        except Exception as e:
            print(f"Claude correction failed: {e}; typing raw output.", flush=True)

        await self._type_in_order(text, sequence_num)
        return text

    async def correct_output_async(self, output, sequence_num):
        # perform inference on the raw output to get back a "correct" version
        response = await self.ollama_client.chat(
            model='qwen3:4b',
            messages=[
                {
                    'role': 'system',
                    'content': f"You are an assistant that helps make corrections to the output of a lipreading model. The text you will receive was transcribed using a video-to-text system that attempts to lipread the subject speaking in the video, so the text will likely be imperfect. The input text will also be in all-caps, although your respose should be capitalized correctly and should NOT be in all-caps.\n\nIf something seems unusual, assume it was mistranscribed. Do your best to infer the words actually spoken, and make changes to the mistranscriptions in your response. Do not add more words or content, just change the ones that seem to be out of place (and, therefore, mistranscribed). Do not change even the wording of sentences, just individual words that look nonsensical in the context of all of the other words in the sentence.\n\nAlso, add correct punctuation to the entire text. ALWAYS end each sentence with the appropriate sentence ending: '.', '?', or '!'. \n\nReturn the corrected text in the format of 'list_of_changes' and 'corrected_text'."
                },
                {
                    'role': 'user',
                    'content': f"Transcription:\n\n{output}"
                }
            ],
            format=CorrectionOutput.model_json_schema()
        )

        # get only the corrected text
        chat_output = CorrectionOutput.model_validate_json(
            response['message']['content'])

        # if last character isn't a sentence ending (happens sometimes), add a period
        chat_output.corrected_text = chat_output.corrected_text.strip()
        if chat_output.corrected_text[-1] not in ['.', '?', '!']:
            chat_output.corrected_text += '.'

        # add space at the end
        chat_output.corrected_text += ' '

        # wait until it's this task's turn to type
        async with self.typing_condition:
            while self.next_sequence_to_type != sequence_num:
                await self.typing_condition.wait()

            # this task's turn to type the corrected text
            self.kbd_controller.type(chat_output.corrected_text)

            # increment sequence and notify next task
            self.next_sequence_to_type += 1
            self.typing_condition.notify_all()

        return chat_output.corrected_text

    LAST_READING = os.path.expanduser("~/Library/Caches/mouth-it/last_reading.json")

    def _save_last_reading(self, candidates):
        # latest guesses, for agents via the MCP server's last_lip_reading tool (local file only)
        import json
        os.makedirs(os.path.dirname(self.LAST_READING), exist_ok=True)
        with open(self.LAST_READING, "w") as f:
            json.dump({"time": time.time(), "candidates": candidates}, f)

    def perform_inference(self, video_path, audio_clip=None):
        audio_text, lips_text = "", ""

        # speech from the microphone (fast, on-device)
        if self.use_audio and audio_clip is not None:
            print(self.audio_mod.level_report(audio_clip, self.mic.noise_floor), flush=True)
            self.audio_mod.save_debug_wav(audio_clip)
            try:
                audio_text = self.audio_mod.transcribe(audio_clip, self.mic.noise_floor)
            except Exception as e:
                print(f"\nAudio recognition failed: {e}\n", flush=True)
            print(f"\n\033[48;5;94m\033[97m\033[1m AUDIO \033[0m: {audio_text or '(no speech heard)'}", flush=True)

        # lip reading from the video
        if self.use_lips:
            candidates = []
            try:
                candidates = self.vsr_model.candidates(video_path, 5)
                lips_text = candidates[0]["text"] if candidates else ""
            except Exception as e:
                # e.g. no face detected in the clip: report it and keep the app running
                print(f"\nLip reading failed: {e}\n", flush=True)
            print(f"\033[48;5;21m\033[97m\033[1m LIPS  \033[0m: {lips_text or '(nothing read)'}", flush=True)
            for c in candidates[1:]:
                print(f"         {c['confidence']:.2f}  {c['text']}", flush=True)
            self._save_last_reading(candidates)

        if not audio_text and not lips_text:
            return {"output": "", "video_path": video_path}

        # assign sequence number for this task
        sequence_num = self.current_sequence
        self.current_sequence += 1

        # type the result (optionally corrected) without blocking
        if self.corrector == "claude":
            coro = self.correct_with_claude_async(audio_text, lips_text, sequence_num)
        elif self.corrector == "ollama":
            coro = self.correct_output_async(audio_text or lips_text, sequence_num)
        else:
            coro = self.type_raw_output_async(audio_text or lips_text, sequence_num)
        asyncio.run_coroutine_threadsafe(coro, self.loop)

        return {"output": audio_text or lips_text, "video_path": video_path}

    def _draw_overlay(self, img):
        # status text and a live microphone level bar on the preview window
        h, w = img.shape[:2]
        status = "REC - press Space to stop" if self.recording else "Space to record"
        cv2.putText(img, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
        if self.mic:
            import math
            # log scale so a whisper (~0.003 RMS) visibly moves the bar
            frac = min(1.0, max(0.0, (math.log10(self.mic.level + 1e-6) + 4) / 3.5))
            noise = min(1.0, max(0.0, (math.log10(self.mic.noise_floor * 2.5 + 1e-6) + 4) / 3.5))
            x0, x1, y0, y1 = 10, w - 10, h - 30, h - 12
            cv2.rectangle(img, (x0, y0), (x1, y1), 80, 1)
            cv2.rectangle(img, (x0, y0), (x0 + int((x1 - x0) * frac), y1), 255, -1)
            nx = x0 + int((x1 - x0) * noise)
            cv2.line(img, (nx, y0 - 4), (nx, y1 + 4), 0, 2)  # speech threshold marker
            cv2.putText(img, "mic", (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)

    MODEL_FPS = 25  # the lip-reading model was trained on 25 fps video (configs/*.ini v_fps)

    def _write_clip(self, frames, stamps):
        """Write buffered frames as an mp4 at exactly MODEL_FPS (natural speed for the model)."""
        from pipelines.video_io import write_clip_at_fps
        path = self.output_prefix + str(time.time_ns() // 1_000_000) + '.mp4'
        return path, write_clip_at_fps(frames, stamps, path, self.MODEL_FPS)

    def start_webcam(self):
        # init webcam
        cap = cv2.VideoCapture(0)

        # set webcam resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640 // self.res_factor)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480 // self.res_factor)

        last_space_time = 0.0
        futures = []
        frames, stamps = [], []   # every camera frame of the current recording, with capture time

        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') and time.time() - last_space_time > 0.5:
                # space in the camera window also toggles recording (no OS permissions needed);
                # presses within 0.5s are ignored so key repeat / double taps don't stop it instantly
                last_space_time = time.time()
                self.toggle_recording()
                print("Recording started" if self.recording else "Recording stopped", flush=True)
            if key == ord('q'):
                # remove any remaining videos that were saved to disk
                for file in os.listdir():
                    if file.startswith(self.output_prefix) and file.endswith('.mp4'):
                        os.remove(file)
                break

            # read every camera frame (the camera paces this loop, ~30 fps)
            ret, frame = cap.read()
            if not ret:
                continue
            captured_at = time.time()
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.frame_compression]
            _, buffer = cv2.imencode('.jpg', frame, encode_param)
            gray = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)

            if self.recording:
                frames.append(gray)
                stamps.append(captured_at)
            elif frames:
                # recording just stopped: resample to the model's frame rate and process
                seconds = stamps[-1] - stamps[0]
                cam_fps = (len(frames) - 1) / seconds if seconds > 0 else 0
                audio_clip, self.pending_audio = self.pending_audio, None
                if seconds < self.min_clip_seconds:
                    print(f"Clip: {seconds:.1f}s - too short, skipped", flush=True)
                else:
                    path, n_out = self._write_clip(frames, stamps)
                    print(f"Clip: {seconds:.1f}s (camera {cam_fps:.0f} fps -> {n_out} frames at {self.MODEL_FPS} fps)", flush=True)
                    futures.append(self.executor.submit(self.perform_inference, path, audio_clip))
                frames, stamps = [], []

            # display the frame in the window (recording dot is display-only)
            display = cv2.flip(gray, 1)
            if self.recording:
                cv2.circle(display, (display.shape[1] - 20, 20), 10, 0, -1)
            self._draw_overlay(display)
            cv2.imshow('mouth-it', display)

            # ensures that videos are handled in the order they were recorded
            for fut in futures:
                if fut.done():
                    result = fut.result()
                    # once done processing, delete the video with the video path
                    os.remove(result["video_path"])
                    futures.remove(fut)
                else:
                    break

        # release everything
        cap.release()
        cv2.destroyAllWindows()

        # stop global hotkey listener and microphone
        self.hotkey.stop()
        if self.mic:
            self.mic.close()

        # stop async event loop
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.async_thread.shutdown(wait=True)

        # shutdown executor
        self.executor.shutdown(wait=True)
