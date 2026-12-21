"""Record personal calibration clips for fine-tuning the lip-reading model.

Shows one sentence at a time in the camera window. For each:
  Space  - start recording, mouth the sentence, Space again to stop (saved automatically)
  r      - redo the previous sentence
  s      - skip this sentence
  q      - quit (progress is kept; run again to continue where you left off)

Clips are saved at the model's 25 fps in calibration_data/ (git-ignored, stays on this Mac),
with their text in calibration_data/labels.tsv.
"""
import os
import re
import time

import cv2

from pipelines.video_io import write_clip_at_fps

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "calibration_data")
LABELS = os.path.join(DATA_DIR, "labels.tsv")
SENTENCES = os.path.join(HERE, "calibration_sentences.txt")
MODEL_FPS = 25
MAX_SECONDS = 10
JPEG_QUALITY = 90


def normalize(text):
    """Match the model's training labels: upper case, letters/digits/apostrophes only."""
    text = re.sub(r"[^A-Za-z0-9' ]+", " ", text).upper()
    return re.sub(r"\s+", " ", text).strip()


def load_labels():
    if not os.path.exists(LABELS):
        return []
    with open(LABELS) as f:
        return [line.rstrip("\n").split("\t") for line in f if line.strip()]


def save_labels(rows):
    with open(LABELS, "w") as f:
        for name, text in rows:
            f.write(f"{name}\t{text}\n")


def wrap(text, width=34):
    words, lines, line = text.split(), [], ""
    for w in words:
        if len(line) + len(w) + 1 > width and line:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    return lines + ([line] if line else [])


def draw(img, sentence, idx, total, recording, note):
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 150), 0, -1)
    cv2.putText(img, f"{idx + 1} / {total}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 200, 1)
    for i, line in enumerate(wrap(sentence)):
        cv2.putText(img, line, (12, 62 + i * 34), cv2.FONT_HERSHEY_SIMPLEX, 0.95, 255, 2)
    cv2.rectangle(img, (0, h - 40), (w, h), 0, -1)
    hint = "REC - mouth the sentence, then Space" if recording else "Space: record   r: redo   s: skip   q: quit"
    cv2.putText(img, note or hint, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1)
    if recording:
        cv2.circle(img, (w - 24, 24), 11, 255, -1)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(SENTENCES) as f:
        sentences = [s.strip() for s in f if s.strip()]
    rows = load_labels()
    done = {text for _, text in rows}
    todo = [s for s in sentences if normalize(s) not in done]
    total = len(sentences)
    print(f"{len(rows)} clips already recorded, {len(todo)} sentences to go.", flush=True)
    if not todo:
        print("All sentences recorded. Next: run personalize.py", flush=True)
        return

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    i, recording, frames, stamps = 0, False, [], []
    note, note_until, last_key_time = "", 0.0, 0.0
    while i < len(todo):
        ok, frame = cap.read()
        if not ok:
            continue
        now = time.time()
        _, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if recording:
            frames.append(gray)
            stamps.append(now)

        key = cv2.waitKey(1) & 0xFF
        pressed = key != 255 and now - last_key_time > 0.4
        if pressed:
            last_key_time = now
        stop = recording and ((pressed and key == ord(" ")) or now - stamps[0] > MAX_SECONDS)

        if pressed and key == ord("q"):
            break
        elif pressed and key == ord(" ") and not recording:
            recording, frames, stamps = True, [], []
        elif stop:
            recording = False
            seconds = stamps[-1] - stamps[0]
            if seconds < 1.0:
                note, note_until = "Too short - try again", now + 1.5
            else:
                name = f"clip_{int(now * 1000)}.mp4"
                write_clip_at_fps(frames, stamps, os.path.join(DATA_DIR, name), MODEL_FPS)
                rows.append([name, normalize(todo[i])])
                save_labels(rows)
                print(f"[{len(rows)}/{total}] {seconds:.1f}s  {todo[i]}", flush=True)
                i += 1
                note, note_until = "Saved", now + 0.8
        elif pressed and key == ord("s") and not recording:
            i += 1
        elif pressed and key == ord("r") and not recording and rows:
            name, text = rows.pop()
            save_labels(rows)
            path = os.path.join(DATA_DIR, name)
            if os.path.exists(path):
                os.remove(path)
            # put that sentence back in front of the queue
            original = next((s for s in sentences if normalize(s) == text), text)
            todo.insert(i, original)
            note, note_until = "Removed last clip - record it again", now + 1.5

        display = cv2.flip(gray, 1)
        if i < len(todo):
            draw(display, todo[i], len(rows), total, recording, note if now < note_until else "")
        cv2.imshow("mouth-it calibration", display)

    cap.release()
    cv2.destroyAllWindows()
    print(f"Stopped with {len(rows)} clips recorded.", flush=True)
    if len(rows) >= len(sentences):
        print("All sentences recorded. Next: run personalize.py", flush=True)


if __name__ == "__main__":
    main()
