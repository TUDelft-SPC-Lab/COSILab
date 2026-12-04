"""Find the time shift of session 2 cam05 from the calibration boards (numbers only).

Board world poses per dense frame k come from the joint session 2 fit (s2joint/reviewed.json; true world tick
w0 + 10 k). cam05 frames are on its own tag-world grid (cam05_frames.py): with shift d (cam05 tag world = true world
- d), dense frame k is cam05 file 10 k - d + BASE. For each d, cam05's pose is estimated robustly from the matched
boards and the median reprojection error and the inlier count are reported; the true d gives the smallest error.
Usage: python cam05_shift.py [--joint s2joint] [--lo 600 --hi 720]
"""
import argparse
import json
from collections import defaultdict

import cv2
import numpy as np

from cam05_frames import BASE
from common import OBJ, WORK, board_world_points, compose, corner_orders, invert, load_intrinsics, pnp, project, \
    reorder, undistort

K, D = load_intrinsics(5)
ORDERS = list(corner_orders().values())


def load(joint):
    boards = defaultdict(list)
    for b in json.loads((WORK / joint / "reviewed.json").read_text()):
        if b["frame"] < 10000:
            boards[b["frame"]].append(board_world_points(b["pose"][:3], b["pose"][3:]))
    z = np.load(WORK / "detections_s2cam05.npz")
    dets = defaultdict(list)
    for c, f, x in zip(z["cam"], z["frame"], z["corners"]):
        if int(c) == 5:
            dets[int(f)].append(np.asarray(x, float).reshape(15, 2))
    return boards, dets


def pairs(boards, dets, d):
    """(detection, list of candidate board world points) for every cam05 detection that meets a dense frame."""
    out = []
    for k, bl in boards.items():
        for x in dets.get(10 * k - d + BASE, []):
            out.append((x, bl))
    return out


def initial_pose(boards, dets, ds, rng):
    """Mode of world->cam05 hypotheses (detection PnP composed with a candidate board), over shifts ds."""
    hyp = []
    for d in ds:
        for x, bl in pairs(boards, dets, d):
            for perm in ORDERS:
                xb = reorder(x, perm)
                r_bc, t_bc = pnp(xb, K, D)
                for W in bl:
                    # board->world from its world points: fit rigid transform OBJ -> W
                    r_bw, t_bw = rigid(OBJ, W)
                    r_wb, t_wb = invert(r_bw, t_bw)
                    r_wc, t_wc = compose(r_bc, t_bc, r_wb, t_wb)
                    hyp.append(np.concatenate([r_wc, t_wc]))
    hyp = np.array(hyp)
    centres = np.array([-cv2.Rodrigues(h[:3])[0].T @ h[3:] for h in hyp])
    idx = rng.choice(len(hyp), min(len(hyp), 3000), replace=False)
    best, bi = -1, 0
    for i in idx:
        dc = np.linalg.norm(centres - centres[i], axis=1)
        n = np.sum(dc < 0.3)
        if n > best:
            best, bi = n, i
    return hyp[bi, :3], hyp[bi, 3:], best, len(hyp)


def rigid(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    S = np.eye(3); S[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ S @ U.T
    return cv2.Rodrigues(R)[0].ravel(), cb - R @ ca


def match(pr, r, t, gate):
    """Best (board, order) per detection under pose (r, t): list of (err_px, detection by id, world points)."""
    out = []
    for x, bl in pr:
        best = None
        for W in bl:
            p = project(W, r, t, K, D)
            for perm in ORDERS:
                e = np.linalg.norm(reorder(x, perm) - p, axis=1).mean()
                if best is None or e < best[0]:
                    best = (e, reorder(x, perm), W)
        if best[0] < gate:
            out.append(best)
    return out


def refine(m, r, t):
    X = np.concatenate([w for _, _, w in m])
    n = undistort(np.concatenate([x for _, x, _ in m]), K, D)
    ok, r2, t2 = cv2.solvePnP(X, n, np.eye(3), None, r.reshape(3, 1).copy(), t.reshape(3, 1).copy(), True,
                              flags=cv2.SOLVEPNP_ITERATIVE)
    return r2.ravel(), t2.ravel()


def fit_shift(pr, r, t, gates=(120, 60, 30, 20, 15)):
    for g in gates:
        m = match(pr, r, t, g)
        if len(m) < 6:
            return r, t, m
        r, t = refine(m, r, t)
    return r, t, match(pr, r, t, gates[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", default="s2joint")
    ap.add_argument("--lo", type=int, default=600)
    ap.add_argument("--hi", type=int, default=720)
    a = ap.parse_args()
    boards, dets = load(a.joint)
    rng = np.random.default_rng(0)
    print(f"{len(boards)} dense frames with boards, {sum(map(len, dets.values()))} cam05 detections", flush=True)
    r0, t0, n, nh = initial_pose(boards, dets, range(a.lo, a.hi + 1, 10), rng)
    print(f"initial pose: {n} of {nh} hypotheses within 30 cm", flush=True)
    # refine the start once on the whole range of shifts (moving boards still agree to within a few px)
    allp = [p for d in range(a.lo, a.hi + 1, 10) for p in pairs(boards, dets, d)]
    r0, t0, _ = fit_shift(allp, r0, t0, gates=(200, 120, 80))
    res = []
    for d in range(a.lo, a.hi + 1, 2):
        pr = pairs(boards, dets, d)
        r, t, m = fit_shift(pr, r0, t0)
        e = np.array([x[0] for x in m]) if m else np.array([np.nan])
        res.append((d, len(pr), len(m), float(np.median(e)), float(np.mean(e))))
        print(f"d {d:4d}: {len(pr):4d} detections, {len(m):4d} inliers (<15 px), median {np.median(e):6.2f} px, "
              f"mean {np.mean(e):6.2f}", flush=True)
    best = max(res, key=lambda x: (x[2], -x[3]))
    print(f"best by inliers: d = {best[0]} ticks ({best[2]} inliers, median {best[3]:.2f} px)")
    best = min((x for x in res if x[2] >= 20), key=lambda x: x[3])
    print(f"best by median error: d = {best[0]} ticks ({best[2]} inliers, median {best[3]:.2f} px)")


if __name__ == "__main__":
    main()
