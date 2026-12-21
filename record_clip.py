"""Record one lip-reading clip in a camera window and print its path as JSON.

Used by the MCP server (which can't open windows itself), but also runnable on its own:
    python record_clip.py OUT.mp4 [max_seconds]

Space starts recording, Space again stops (or it stops at max_seconds). Esc cancels.
Prints {"path": ..., "seconds": ...} or {"cancelled": true} on stdout.
"""
import json
import sys
import time

import cv2

from pipelines.video_io import write_clip_at_fps

MODEL_FPS = 25


def record(out_path, max_seconds=8.0):
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        return {"error": "Camera unavailable. Allow camera access for the app running your agent "
                         "(System Settings > Privacy & Security > Camera)."}
    frames, stamps, recording, last_key = [], [], False, 0.0
    title = "mouth-it - lip input"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            now = time.time()
            _, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if recording:
                frames.append(gray)
                stamps.append(now)

            key = cv2.waitKey(1) & 0xFF
            pressed = key != 255 and now - last_key > 0.4
            if pressed:
                last_key = now
            if pressed and key == 27:  # Esc
                return {"cancelled": True}
            if pressed and key == ord(" ") and not recording:
                recording, frames, stamps = True, [], []
            elif recording and ((pressed and key == ord(" ")) or now - stamps[0] >= max_seconds):
                seconds = stamps[-1] - stamps[0]
                if seconds < 1.0:
                    recording = False  # too short: let the user try again
                    continue
                write_clip_at_fps(frames, stamps, out_path, MODEL_FPS)
                return {"path": out_path, "seconds": round(seconds, 1)}

            view = cv2.flip(gray, 1)
            h, w = view.shape[:2]
            cv2.rectangle(view, (0, h - 40), (w, h), 0, -1)
            msg = ("REC - mouth your words, Space to stop" if recording
                   else "Space: start   Esc: cancel")
            cv2.putText(view, msg, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1)
            if recording:
                cv2.circle(view, (w - 24, 24), 11, 255, -1)
            cv2.imshow(title, view)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


if __name__ == "__main__":
    out = sys.argv[1]
    limit = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
    print(json.dumps(record(out, limit)), flush=True)
