"""Extract session 2 cam05 frames on a fine grid of its own (tag-based) world ticks, wide enough to test time shifts.

Frame name = cam05 tag-world tick - w0 + BASE, where w0 is the first dense-grid tick of the session 2 calibration
window (extract_dense.py). A dense frame k (true world tick w0 + 10 k) seen by cam05 with shift d (cam05 tag world =
true world - d) is file (10 k - d + BASE).
Usage: python cam05_frames.py --lo 600 --hi 720 --step 2
Output: side_calib_work/frames/s2cam05/camera_05-mingle_session_2/*.png
"""
import argparse
from collections import defaultdict

import cv2
import numpy as np

import extract_dense as ed

BASE = 1000


def window():
    ed.SESSION = 2
    cfg = ed.SESSION_CFG[2]
    by_orig = {o: w for _, _, o, w in ed.table(cfg["anchor_cam"])}
    return by_orig[cfg["start"] + cfg["anchor_offset"]], by_orig[cfg["end"] + cfg["anchor_offset"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", type=int, default=600)
    ap.add_argument("--hi", type=int, default=720)
    ap.add_argument("--step", type=int, default=2)
    a = ap.parse_args()
    w0, wend = window()
    t = ed.table(5)
    by_world = {w: (f, r) for f, r, _, w in t}
    out = ed.WORK / "frames/s2cam05/camera_05-mingle_session_2"
    out.mkdir(parents=True, exist_ok=True)
    want = defaultdict(dict)
    for tick in range(w0 - a.hi, wend - a.lo + 1, a.step):
        if tick in by_world:
            f, r = by_world[tick]
            want[f][r] = tick - w0 + BASE
    n = 0
    for f in sorted(want):
        rows = sorted(want[f])
        for r, img in ed.decode_rows(ed.raw_dir(5) / f, rows):
            cv2.imwrite(str(out / f"{want[f][r]:09d}.png"), img); n += 1
    print(f"cam05: {n} frames, w0 {w0}, ticks {w0 - a.hi}..{wend - a.lo} step {a.step} -> {out}", flush=True)


if __name__ == "__main__":
    main()
