"""Microphone capture and on-device speech recognition (Whisper via MLX).

Built to pick up very quiet or whispered speech: the mic stream is always open,
background noise level is learned while idle, and quiet recordings are boosted
before recognition. Clips with no speech above the noise floor are skipped, so
Whisper is not asked to transcribe silence (where it invents text like "Thank you.").
"""
import os
import re
import threading
import wave

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000  # what Whisper expects
WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"

# phrases Whisper tends to invent on silence or noise
HALLUCINATIONS = {
    "thank you", "thank you.", "thanks for watching", "thanks for watching!",
    "thank you for watching", "thank you for watching.", "you", "bye", "bye.",
    "subscribe", ".", "",
}


BUILT_IN = ("macbook", "built-in", "imac")
VIRTUAL = ("blackhole", "zoom", "teams", "soundflower", "loopback", "aggregate", "multi-output", "camo")
WIRED_HINTS = ("external microphone", "usb", "headset", "wired", "line in")


def _is_alive(device, rate):
    """A mic that returns exact digital silence (e.g. a Bluetooth earbud macOS can't use) is dead."""
    try:
        x = sd.rec(int(0.4 * rate), samplerate=rate, channels=1, dtype="float32", device=device)
        sd.wait()
        return float(np.max(np.abs(x))) > 0.0
    except Exception:
        return False


def pick_input_device(preference="auto"):
    """Choose an earphone/earbud mic: wired first, then Bluetooth; never the laptop's own mic.

    preference: "auto", or part of a device name (e.g. "Airdopes", "External") to force one.
    Returns (device_index, name, sample_rate).
    """
    inputs = [(i, d) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
    if preference and preference != "auto":
        matches = [(i, d) for i, d in inputs if preference.lower() in d["name"].lower()]
        if not matches:
            names = ", ".join(d["name"] for _, d in inputs)
            raise RuntimeError(f"No microphone matching {preference!r}. Available: {names}")
        i, d = matches[0]
        return i, d["name"], int(d["default_samplerate"])

    external = [(i, d) for i, d in inputs
                if not any(k in d["name"].lower() for k in BUILT_IN + VIRTUAL)]
    external.sort(key=lambda item: 0 if any(k in item[1]["name"].lower() for k in WIRED_HINTS) else 1)
    for i, d in external:
        rate = int(d["default_samplerate"])
        if _is_alive(i, rate):
            return i, d["name"], rate
        print(f"Skipping {d['name']}: it sends no sound to this Mac.", flush=True)
    raise RuntimeError(
        "No working earphone/earbud microphone found. Plug in wired earphones with a mic, "
        "or connect earbuds whose mic works on this Mac, then restart."
    )


class MicRecorder:
    def __init__(self, preference="auto"):
        self._lock = threading.Lock()
        self._chunks = []
        self._recording = False
        self.level = 0.0          # current RMS level, for the on-screen meter
        self.noise_floor = 0.002  # running estimate of idle background RMS
        # record at the mic's own rate (wired mics are usually 48kHz) and convert at the end
        device, self.device_name, self.rate = pick_input_device(preference)
        self.stream = sd.InputStream(
            samplerate=self.rate, channels=1, dtype="float32",
            blocksize=int(self.rate * 0.05), device=device, callback=self._callback,
        )
        self.stream.start()

    def _callback(self, indata, frames, time_info, status):
        block = indata[:, 0].copy()
        rms = float(np.sqrt(np.mean(block ** 2)) + 1e-9)
        self.level = rms
        with self._lock:
            if self._recording:
                self._chunks.append(block)
            else:
                # learn background noise only while idle; slow average resists spikes
                self.noise_floor = 0.98 * self.noise_floor + 0.02 * min(rms, self.noise_floor * 3)

    def start(self):
        with self._lock:
            self._chunks = []
            self._recording = True

    def stop(self):
        with self._lock:
            self._recording = False
            chunks, self._chunks = self._chunks, []
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(chunks)
        if self.rate != SAMPLE_RATE:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(SAMPLE_RATE, self.rate)
            audio = resample_poly(audio, SAMPLE_RATE // g, self.rate // g).astype(np.float32)
        return audio

    def close(self):
        self.stream.stop()
        self.stream.close()


DEBUG_WAV = os.path.expanduser("~/Library/Caches/mouth-it/last_clip.wav")


def save_debug_wav(audio):
    """Keep the most recent clip (local only, overwritten each time) for diagnosis."""
    os.makedirs(os.path.dirname(DEBUG_WAV), exist_ok=True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(DEBUG_WAV, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


def level_report(audio, noise_floor):
    if len(audio) == 0:
        return "mic: no samples received"
    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak = float(np.max(np.abs(audio)))
    return f"mic: {len(audio) / SAMPLE_RATE:.1f}s, peak {peak:.4f}, avg {rms:.5f}, background {noise_floor:.5f}"


def _is_repetition_loop(text):
    """Whisper on noise often repeats one short phrase many times."""
    phrases = [p.strip().lower() for p in re.split(r"[.,!?]+", text) if p.strip()]
    return len(phrases) >= 3 and len(set(phrases)) <= max(1, len(phrases) // 3)


def has_speech(audio, noise_floor):
    """True if some 100ms window is clearly louder than the background."""
    win = SAMPLE_RATE // 10
    if len(audio) < win:
        return False
    windows = audio[: len(audio) // win * win].reshape(-1, win)
    rms = np.sqrt(np.mean(windows ** 2, axis=1))
    threshold = max(noise_floor * 2.5, 0.0015)
    return int(np.sum(rms > threshold)) >= 3  # at least ~0.3s above background


def boost(audio):
    """Remove DC offset and normalise loudness so whispers reach a usable level."""
    audio = audio - np.mean(audio)
    peak = np.max(np.abs(audio))
    if peak < 1e-5:
        return audio
    return np.clip(audio * (0.9 / peak), -1.0, 1.0).astype(np.float32)


def transcribe(audio, noise_floor):
    """Return the spoken text, or '' when there is no usable speech."""
    if not has_speech(audio, noise_floor):
        return ""
    import mlx_whisper

    result = mlx_whisper.transcribe(
        boost(audio),
        path_or_hf_repo=WHISPER_MODEL,
        language="en",
        temperature=0.0,
        condition_on_previous_text=False,
        initial_prompt="Quiet, whispered dictation of a short sentence.",
    )
    kept = [
        seg["text"].strip() for seg in result.get("segments", [])
        if not (seg.get("no_speech_prob", 0) > 0.6 and seg.get("avg_logprob", 0) < -1.0)
        and seg.get("compression_ratio", 0) < 2.4   # highly repetitive = hallucination
        and seg.get("avg_logprob", 0) > -1.2        # very unsure = likely noise
    ]
    text = " ".join(kept).strip()
    if text.lower().strip(" .!") in {h.strip(" .!") for h in HALLUCINATIONS} or _is_repetition_loop(text):
        return ""
    return text


def warm_up():
    """Load the Whisper weights once at startup so the first clip isn't slow."""
    import mlx_whisper
    mlx_whisper.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                           path_or_hf_repo=WHISPER_MODEL, language="en")
