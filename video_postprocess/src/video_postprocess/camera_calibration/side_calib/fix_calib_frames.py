"""Re-extract a top camera's old calibration frames (calib_frames/) at the corrected world time (session 2 cam05).

The calib_frames of every camera are every 30th raw frame from the start of the calibration window, cut by the
camera's own timecode tag (extract_frames_from_video.py --use-timecode). cam05's tag is 654 ticks behind, so its
frame i showed the room 10.9 s after the other cameras' frame i. Here frame i is cam05's raw frame START + 30 i, where
START is the raw frame whose corrected world tick (timestamps.py --shift 5:654) equals cam04's frame 0; every frame is
then within 1 tick of the other cameras' frame i (as cam01 and cam04 are with each other).
Frames are written by ffmpeg as 1920x1080 RGB PNGs, like the originals. --check-old first re-extracts the current
frames 0, 100, 331 the same way (from the old start row) and compares them with the existing PNGs pixel by pixel.
Usage: python fix_calib_frames.py --out DIR [--check-old]
"""
import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

import extract_dense as ed
from common import SIDE_CAL

OLD = SIDE_CAL / "calib_frames/top_view_camera-mingle_session_2"
N, STEP = 332, 30
ANCHOR = ("GH010336.MP4", 18195)  # cam04 raw file/row of its calib frame 0 (measured by pixel difference)
OLD_START = ("GH010651.MP4", 24631)  # cam05 raw file/row of its current calib frame 0 (measured the same way)


def ticks_of(rows_csv_dir):
    out = {}
    for f in sorted(Path(rows_csv_dir).glob("*.csv")):
        r = csv.reader(open(f)); next(r)
        for i, x in enumerate(r):
            out[(f.stem + ".MP4", i)] = ed.ticks(x[1])
    return out


def extract(path, start, n, out, step=STEP):
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start / ed.FPS:.6f}", "-i", str(path),
                    "-vf", f"select=not(mod(n\\,{step}))", "-vsync", "0", "-frames:v", str(n), "-start_number", "0",
                    str(out / "%09d.png")], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--check-old", action="store_true")
    a = ap.parse_args()
    ed.SESSION = 2
    raw = ed.raw_dir(5)
    if a.check_old:
        with tempfile.TemporaryDirectory() as tmp:
            for i in (0, 100, 331):
                d = Path(tmp) / str(i)
                extract(raw / OLD_START[0], OLD_START[1] + STEP * i, 1, d)
                x = cv2.imread(str(d / "000000000.png")).astype(int)
                y = cv2.imread(str(OLD / f"camera_05-mingle_session_2/{i:09d}.png")).astype(int)
                print(f"check old frame {i}: max |diff| {np.abs(x - y).max()}, mean {np.abs(x - y).mean():.4f}",
                      flush=True)
    w4 = {(f, r): w for f, r, _, w in ed.table(4)}
    w5 = ticks_of(ed.WORK / "timestamps/mingle_session_2/camera_05-mingle_session_2")
    rows = {r: w for (f, r), w in w5.items() if f == "GH010651.MP4"}
    t0 = w4[ANCHOR]
    start = min(rows, key=lambda r: abs(rows[r] - t0))
    mis = [rows[start + STEP * i] - w4[(ANCHOR[0], ANCHOR[1] + STEP * i)] for i in range(N)]
    print(f"start row {start}; world-tick mismatch to cam04 frame i: {sorted(set(mis))}", flush=True)
    extract(raw / "GH010651.MP4", start, N, a.out)
    print(f"{len(list(a.out.glob('*.png')))} frames -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
