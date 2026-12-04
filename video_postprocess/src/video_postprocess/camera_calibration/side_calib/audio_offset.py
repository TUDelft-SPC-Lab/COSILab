"""Measure a camera's time offset from audio cross-correlation against reference cameras (numbers only).

For each probe world time W (timecode), the reference camera's audio around W is matched against the test camera's
audio around the same world time (from the timestamp CSVs); the lag is reported in seconds and in world ticks
(1/60 s). lag > 0 means the test camera recorded an event later in its world time than the reference, i.e. the test
camera's world timestamps must be reduced by lag to match.
Usage: python audio_offset.py --session 2 --test 5 --ref 1 4 --at 14:48:00 15:10:00 15:40:00
"""
import argparse
import subprocess

import numpy as np

import extract_dense as ed

SR = 8000


def locate(cam, W):
    """(file path, seconds into file) of the raw frame whose world tick is nearest W."""
    rows = ed.table(cam)
    w = np.array([r[3] for r in rows])
    i = int(np.argmin(np.abs(w - W)))
    f, row = rows[i][0], rows[i][1]
    return ed.raw_dir(cam) / f, row / ed.FPS, int(w[i] - W)


def audio(path, t0, dur):
    t0 = max(t0, 0.0)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t0:.4f}", "-i", str(path), "-t", f"{dur:.4f}", "-vn",
           "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    x = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).astype(np.float64)
    return x


def xcorr(ref, test, max_lag):
    """Lag (samples) of ref inside test, test is longer by 2*max_lag; normalized peak and second-peak ratio."""
    ref = (ref - ref.mean()) / (ref.std() + 1e-12)
    n = len(test) + len(ref)
    nfft = 1 << (n - 1).bit_length()
    c = np.fft.irfft(np.fft.rfft(test, nfft) * np.conj(np.fft.rfft(ref, nfft)), nfft)[: len(test) - len(ref) + 1]
    # local normalization of test windows
    cs = np.concatenate([[0], np.cumsum(test)]); cs2 = np.concatenate([[0], np.cumsum(test ** 2)])
    m = len(ref)
    mu = (cs[m:] - cs[:-m]) / m
    sd = np.sqrt(np.maximum((cs2[m:] - cs2[:-m]) / m - mu ** 2, 1e-12))
    c = c / (m * sd)
    k = int(np.argmax(c))
    c2 = c.copy(); c2[max(0, k - SR // 10): k + SR // 10] = -np.inf
    return k - max_lag, c[k], c[k] / max(c2.max(), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, default=2)
    ap.add_argument("--test", type=int, default=5)
    ap.add_argument("--ref", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--at", nargs="+", default=["14:48:00"])
    ap.add_argument("--dur", type=float, default=30.0)
    ap.add_argument("--search", type=float, default=40.0, help="max |lag| in seconds")
    a = ap.parse_args()
    ed.SESSION = a.session
    for at in a.at:
        h, m, s = map(int, at.split(":"))
        W = ((h * 60 + m) * 60 + s) * 60
        tp, tt, _ = locate(a.test, W)
        test = audio(tp, tt - a.search, a.dur + 2 * a.search)
        max_lag = int(round(min(a.search, tt) * SR))
        for r in a.ref:
            rp, rt, _ = locate(r, W)
            lag, peak, ratio = xcorr(audio(rp, rt, a.dur), test, max_lag)
            sec = lag / SR
            print(f"{at} test cam{a.test:02d} vs ref cam{r:02d}: lag {sec:+.4f} s = {sec * 60:+.1f} world ticks "
                  f"= {sec * ed.FPS:+.1f} frames  (peak {peak:.2f}, peak/2nd {ratio:.2f})", flush=True)


if __name__ == "__main__":
    main()
