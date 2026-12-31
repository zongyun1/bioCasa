"""Decode dataset videos with PyAV. LeRobot prefers torchcodec, which needs FFmpeg libraries that match its build; this works everywhere."""
import functools


@functools.lru_cache(maxsize=12)                                                  # per worker process
def _open(path):
    import av
    c = av.open(path); s = c.streams.video[0]; s.codec_context.thread_count = 1; return c, s


def decode(video_path, timestamps, tolerance_s, backend=None):
    """Frames at the timestamps [s] as float (n, 3, h, w) in 0..1. Seeks to the key frame before each time (one in two frames is a key frame)."""
    import numpy as np, torch
    c, s = _open(str(video_path)); out = []
    for t in timestamps:
        c.seek(max(0, round((t - 1e-4) / s.time_base)), stream=s, backward=True); best = None
        for f in c.decode(s):
            x = float(f.pts * s.time_base)
            if best is None or abs(x - t) < abs(best[0] - t):
                best = x, f
            if x >= t - 1e-4:
                break
        assert abs(best[0] - t) < tolerance_s, f"no frame at {t} s in {video_path}, nearest {best[0]}"
        out.append(torch.from_numpy(best[1].to_ndarray(format="rgb24")))
    return torch.stack(out).permute(0, 3, 1, 2).float() / 255


def patch():
    """Replace every reference to LeRobot's decoder."""
    import sys
    import lerobot.datasets.lerobot_dataset, lerobot.datasets.video_utils as V                 # noqa: F401
    old = V.decode_video_frames

    def new(video_path, timestamps, tolerance_s, *a, **k):
        x = decode(video_path, timestamps, tolerance_s)
        return (x * 255).round().byte() if k.get("return_uint8") else x
    for m in list(sys.modules.values()):
        if getattr(m, "__name__", "").startswith("lerobot.") and getattr(m, "decode_video_frames", None) is old:
            m.decode_video_frames = new
