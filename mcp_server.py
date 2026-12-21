"""mouth-it MCP server: lets a terminal agent (Claude Code, etc.) read the user's lips.

The lip-reading model runs locally. It returns its top guesses with relative confidence;
the agent picks the one that fits the conversation and project context, or asks the user.

Tools:
  read_lips(max_seconds)   open a camera window, record one silent utterance, return guesses
  last_lip_reading()       guesses for the most recent clip recorded in the mouth-it app

Register with Claude Code, for example:
  claude mcp add mouth-it -- uv run --directory /path/to/mouth-it \
      --with-requirements requirements.txt --python 3.12 mcp_server.py
"""
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

from mcp.server.mcpserver import MCPServer  # noqa: E402

LAST_READING = os.path.expanduser("~/Library/Caches/mouth-it/last_reading.json")
GUIDANCE = (
    "These are lip-reading guesses, best first, from a model that reads mouth movements only. "
    "Many words look alike on the lips (p/b/m, f/v, t/d/n), so the right sentence may be a "
    "lower-ranked guess or a near variant. Choose the one that fits the conversation and the "
    "project, correcting look-alike words where context makes it clear. If none plausibly fits, "
    "ask the user to repeat or type it. Do not act on a low-confidence reading without confirming."
)

mcp = MCPServer("mouth-it", instructions=GUIDANCE)
_pipeline = None


def _config():
    personal = os.path.join(HERE, "configs", "personal.ini")
    return personal if os.path.exists(personal) else os.path.join(HERE, "configs", "LRS3_V_WER19.1.ini")


def _load():
    """Load the lip-reader once. Its libraries print to stdout, which MCP reserves: redirect."""
    global _pipeline
    if _pipeline is None:
        with contextlib.redirect_stdout(sys.stderr):
            import torch
            from pipelines.pipeline import InferencePipeline
            _pipeline = InferencePipeline(_config(), device=torch.device("cpu"),
                                          detector="mediapipe", face_track=True)
    return _pipeline


def _decode(path):
    with contextlib.redirect_stdout(sys.stderr):
        return _load().candidates(path, 5)


@mcp.tool()
def read_lips(max_seconds: float = 8.0) -> str:
    """Read the user's lips: opens a camera window where the user presses Space, silently mouths
    a short sentence, and presses Space again. Returns the lip-reading model's top guesses with
    relative confidence. Use when the user wants to give input by mouthing instead of typing.
    Takes roughly 10-20 seconds after recording to decode on a laptop CPU."""
    max_seconds = max(1.0, min(float(max_seconds), 15.0))
    _load()  # load before opening the camera so the user isn't kept waiting after speaking
    fd, clip = tempfile.mkstemp(prefix="mouth_it_", suffix=".mp4")
    os.close(fd)
    try:
        proc = subprocess.run([sys.executable, os.path.join(HERE, "record_clip.py"), clip, str(max_seconds)],
                              capture_output=True, text=True, cwd=HERE)
        lines = [l for l in proc.stdout.splitlines() if l.startswith("{")]
        result = json.loads(lines[-1]) if lines else {"error": proc.stderr[-500:] or "recorder failed"}
        if "path" not in result:
            return json.dumps(result)
        started = time.time()
        candidates = _decode(clip)
        return json.dumps({
            "candidates": candidates,
            "clip_seconds": result["seconds"],
            "decode_seconds": round(time.time() - started, 1),
            "model": "personal" if _config().endswith("personal.ini") else "base",
            "guidance": GUIDANCE,
        })
    finally:
        if os.path.exists(clip):
            os.remove(clip)


@mcp.tool()
def last_lip_reading() -> str:
    """Return the lip-reading guesses for the most recent clip the user recorded in the mouth-it
    app (the always-on camera window), with how long ago it was recorded."""
    if not os.path.exists(LAST_READING):
        return json.dumps({"error": "No reading yet. Record a clip in the mouth-it app first, or use read_lips."})
    with open(LAST_READING) as f:
        data = json.load(f)
    data["seconds_ago"] = round(time.time() - data.get("time", 0))
    data["guidance"] = GUIDANCE
    return json.dumps(data)


if __name__ == "__main__":
    mcp.run()
