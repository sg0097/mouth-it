import cv2
import numpy as np


def read_video_rgb(filename):
    """Read a video into a (T, H, W, C) uint8 RGB array.

    Replacement for torchvision.io.read_video, which newer torchvision removed.
    """
    cap = cv2.VideoCapture(filename)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        return np.zeros((0, 0, 0, 3), dtype=np.uint8)
    return np.stack(frames)


def write_clip_at_fps(frames, stamps, path, fps=25):
    """Write grayscale frames captured at uneven times as an mp4 at exactly `fps`.

    For each 1/fps tick, picks the captured frame closest in time, so motion plays at
    natural speed. Returns the number of frames written.
    """
    stamps = np.asarray(stamps, dtype=np.float64) - stamps[0]
    n_out = max(1, int(stamps[-1] * fps) + 1)
    ticks = np.arange(n_out) / fps
    idx = np.clip(np.searchsorted(stamps, ticks), 0, len(stamps) - 1)
    prev = np.clip(idx - 1, 0, len(stamps) - 1)
    idx = np.where(np.abs(stamps[prev] - ticks) < np.abs(stamps[idx] - ticks), prev, idx)
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h), False)
    for i in idx:
        out.write(frames[i])
    out.release()
    return n_out
