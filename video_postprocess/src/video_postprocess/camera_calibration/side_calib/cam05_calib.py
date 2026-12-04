"""Extrinsics of session 2 cam05 in the world frame of the joint session 2 fit, with every other camera fixed at
that fit (so the delivered extrinsics of cams 01-04 and 12-15 are unchanged).

Data: cam05 detections on its fine grid (cam05_frames.py + detect_multi.py --subdir s2cam05), read at the measured
shift (cam05 tag world = true world - SHIFT ticks) on the dense grid of the joint fit. The old calib_frames of cam05
are not used: they were taken with the wrong tag.
  1. joint boards: the boards of the joint fit (s2joint/reviewed.json, poses fixed), matched to cam05 detections by
     projection (best board and corner order, gates tightening); cam05 pose by robust least squares (soft_l1, px).
  2. shared boards: cam05 detections of boards that the joint fit did not keep, matched to a detection of the same
     board in a fixed camera (01-04, 12-15; detections_s2dense_{top,side}.npz) through its single-view pose. Board
     poses (from all their views) and the cam05 pose are then refined in turn, with gates tightening.
Evaluation: 5 contiguous blocks of dense frames held out in turn. The fold's cam05 pose is fitted without the block;
each held-out board is posed from its other views only (joint boards: the joint pose; shared boards: their fixed
views) and projected into cam05.
Usage: python cam05_calib.py [--shift 654] [--joint s2joint] [--out cam05]
Output: side_calib_work/{out}/{calib.log, boards.json, idiap_params/mingling_2_top/camera_05/extrinsic.json}
"""
import argparse
import json
from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import least_squares

from cam05_shift import K, D, ORDERS, initial_pose, load, match, pairs, rigid
from common import OBJ, WORK, board_world_points, cam_center, compose, invert, load_extrinsics, load_intrinsics, pnp, \
    project, reorder

GATES = (120, 60, 30, 20, 15, 12)
FIXED = [1, 2, 3, 4, 12, 13, 14, 15]
OTHER_GATE = 8.0  # px, fixed-camera views of a shared board


def fixed_cams(joint):
    cams = {}
    for c in FIXED:
        kind = "top" if c < 11 else "side"
        p = WORK / joint / f"idiap_params/mingling_2_{kind}/camera_{c:02d}/extrinsic.json"
        if p.exists():
            j = json.loads(p.read_text()); r, t = np.ravel(j["rvec"]), np.ravel(j["tvec"])
        else:  # cam01: the world origin, kept at its original pose
            r, t = load_extrinsics(2, c)
        Kc, Dc = load_intrinsics(c)
        cams[c] = dict(r=r, t=t, K=Kc, D=Dc)
    return cams


def other_dets():
    out = defaultdict(list)
    for part in ("top", "side"):
        z = np.load(WORK / f"detections_s2dense_{part}.npz")
        for c, f, x in zip(z["cam"], z["frame"], z["corners"]):
            if int(c) in FIXED:
                out[int(f)].append((int(c), np.asarray(x, float).reshape(15, 2)))
    return out


def single_view_world(c, y, cams):
    """World points of a board from one fixed view, per corner order."""
    cm = cams[c]
    rw, tw = invert(cm["r"], cm["t"])
    res = []
    for perm in ORDERS:
        yb = reorder(y, perm)
        r_bc, t_bc = pnp(yb, cm["K"], cm["D"])
        r_bw, t_bw = compose(rw, tw, r_bc, t_bc)
        res.append((yb, board_world_points(r_bw, t_bw)))
    return res


def pose_board(views, cams, W0, r5=None, t5=None, x5=None):
    """Board->world pose from fixed views [(cam, corners by id)] (+ cam05 when x5 given), started at W0."""
    r0, t0 = rigid(OBJ, W0)

    def f(p):
        W = board_world_points(p[:3], p[3:])
        res = [(project(W, cams[c]["r"], cams[c]["t"], cams[c]["K"], cams[c]["D"]) - y).ravel() for c, y in views]
        if x5 is not None:
            res.append((project(W, r5, t5, K, D) - x5).ravel())
        return np.concatenate(res)
    s = least_squares(f, np.r_[r0, t0], loss="soft_l1", f_scale=2.0)
    return board_world_points(s.x[:3], s.x[3:])


def view_err(c, y, W, cams):
    cm = cams[c]
    return np.linalg.norm(project(W, cm["r"], cm["t"], cm["K"], cm["D"]) - y, axis=1).mean()


def refine(m, r, t):
    X = np.concatenate([w for _, _, w in m])
    x = np.concatenate([c for _, c, _ in m])
    f = lambda p: (project(X, p[:3], p[3:], K, D) - x).ravel()
    s = least_squares(f, np.r_[r, t], loss="soft_l1", f_scale=2.0)
    return s.x[:3], s.x[3:]


def fit_joint(pr, r, t):
    for g in GATES:
        r, t = refine(match(pr, r, t, g), r, t)
    return r, t, match(pr, r, t, GATES[-1])


def shared_candidates(ks, dets5, others, used, cams, shift, r, t, gate):
    """cam05 detections not used by the joint boards, each with the fixed views of the same board."""
    out = []
    for k in ks:
        for i, x in enumerate(dets5.get(10 * k - shift + 1000, [])):
            if (k, i) in used:
                continue
            views, best = [], None
            for c, y in others.get(k, []):
                cand = None
                for yb, W in single_view_world(c, y, cams):
                    p = project(W, r, t, K, D)
                    for perm in ORDERS:
                        e = np.linalg.norm(reorder(x, perm) - p, axis=1).mean()
                        if cand is None or e < cand[0]:
                            cand = (e, yb, W, reorder(x, perm))
                if cand[0] < gate:
                    views.append((c, cand[1], cand))
            if not views:
                continue
            # keep the views consistent with the best one (same physical board and corner order)
            v0 = min(views, key=lambda v: v[2][0])
            x5 = v0[2][3]
            keep = []
            for c, yb, cand in views:
                if np.linalg.norm(cand[3] - x5, axis=1).mean() < 1e-6 and all(c != kc for kc, _ in keep):
                    keep.append((c, yb))
            out.append(dict(k=k, i=i, x5=x5, views=keep, W=v0[2][2]))
    return out


def fit_all(joint_pr, shared, cams, r, t, gates=(60, 30, 20, 15, 12)):
    """Alternate board poses (fixed views + cam05) and the cam05 pose. Returns pose, matched joint boards, kept shared."""
    for g in gates:
        kept = []
        for s in shared:
            W = pose_board(s["views"], cams, s["W"], r, t, s["x5"])
            vs = [(c, y) for c, y in s["views"] if view_err(c, y, W, cams) < OTHER_GATE]
            e5 = np.linalg.norm(project(W, r, t, K, D) - s["x5"], axis=1).mean()
            if vs and e5 < g:
                kept.append(dict(s, W=W, views=vs))
        m = match(joint_pr, r, t, g)
        r, t = refine(m + [(0, s["x5"], s["W"]) for s in kept], r, t)
    m = match(joint_pr, r, t, gates[-1])
    return r, t, m, kept


def stats(e):
    e = np.asarray(e)
    if not len(e):
        return "n    0"
    return f"n {len(e):4d}, median {np.median(e):5.2f} px, p90 {np.percentile(e, 90):5.2f} px"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", type=int, default=654)
    ap.add_argument("--joint", default="s2joint")
    ap.add_argument("--out", default="cam05")
    a = ap.parse_args()
    out = WORK / a.out
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    boards, dets5 = load(a.joint)
    cams = fixed_cams(a.joint)
    others = other_dets()
    ks_all = np.arange(0, 998)
    joint_pr = pairs(boards, dets5, a.shift)
    n5 = sum(len(dets5.get(10 * k - a.shift + 1000, [])) for k in ks_all)
    log(f"shift {a.shift} ticks: {n5} cam05 detections on the dense grid, {len(joint_pr)} at frames with joint boards")

    # 1. joint boards only
    r0, t0, n, nh = initial_pose(boards, dets5, [a.shift], np.random.default_rng(0))
    log(f"initial pose: {n} of {nh} hypotheses within 30 cm")
    r1, t1, m1 = fit_joint(joint_pr, r0, t0)
    log(f"stage 1 (joint boards): {stats([x[0] for x in m1])}")

    # 2. + boards shared with one or more fixed cameras
    def used_ids(r, t):
        u = set()
        for k in boards:
            for i, x in enumerate(dets5.get(10 * k - a.shift + 1000, [])):
                if match([(x, boards[k])], r, t, GATES[-1]):
                    u.add((k, i))
        return u
    shared = shared_candidates(ks_all, dets5, others, used_ids(r1, t1), cams, a.shift, r1, t1, 60)
    log(f"shared-board candidates: {len(shared)}")
    r, t, m, kept = fit_all(joint_pr, shared, cams, r1, t1)
    log(f"stage 2: joint boards {stats([x[0] for x in m])}")
    e_sh = [np.linalg.norm(project(s['W'], r, t, K, D) - s['x5'], axis=1).mean() for s in kept]
    log(f"         shared boards {stats(e_sh)}; fixed views per board "
        f"{dict(zip(*np.unique([len(s['views']) for s in kept], return_counts=True)))}")
    log(f"pose change stage 1 -> 2: centre {np.linalg.norm(cam_center(r, t) - cam_center(r1, t1)) * 100:.1f} cm, "
        f"{np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(r)[0] @ cv2.Rodrigues(r1)[0].T)[0])):.2f} deg")

    # 5-fold evaluation: held-out boards posed without cam05
    blocks = np.array_split(ks_all, 5)
    held_j, held_s, held_rows = [], [], []
    for bi, b in enumerate(blocks):
        inb = lambda k: b[0] <= k <= b[-1]
        jr = [p for k in boards if not inb(k) for p in pairs({k: boards[k]}, dets5, a.shift)]
        jt = [p for k in boards if inb(k) for p in pairs({k: boards[k]}, dets5, a.shift)]
        rf, tf, _, _ = fit_all(jr, [s for s in shared if not inb(s["k"])], cams, r1, t1)
        ej = [x[0] for x in match(jt, rf, tf, 30)]
        es = []
        for s in shared:
            if not inb(s["k"]):
                continue
            W = pose_board(s["views"], cams, s["W"])
            vs = [(c, y) for c, y in s["views"] if view_err(c, y, W, cams) < OTHER_GATE]
            if not vs:
                continue
            e = np.linalg.norm(project(W, rf, tf, K, D) - s["x5"], axis=1).mean()
            if e < 30:
                es.append(e)
                held_rows.append((s["x5"].mean(0)[1], e, len(vs)))
        held_j += ej; held_s += es
        log(f"fold {bi}: frames {b[0]}-{b[-1]}: joint boards {stats(ej)} | shared boards {stats(es)}")
    log(f"held-out (5-fold): joint boards {stats(held_j)}")
    log(f"                   shared boards {stats(held_s)}")
    hr = np.array(held_rows) if held_rows else np.zeros((0, 3))
    for lo, hi in ((0, 360), (360, 720), (720, 1080)):
        sel = (hr[:, 0] >= lo) & (hr[:, 0] < hi)
        log(f"  shared, image rows {lo}-{hi}: {stats(hr[sel, 1])}")
    sel = hr[:, 2] >= 2
    log(f"  shared, >= 2 fixed views: {stats(hr[sel, 1])}; 1 fixed view: {stats(hr[~sel, 1])}")

    c5 = cam_center(r, t)
    log(f"cam05 centre {np.round(c5, 3).tolist()} m")
    C = np.array([cam_center(cams[c]["r"], cams[c]["t"]) for c in (1, 2, 3, 4)] + [c5])
    c0 = C.mean(0); u = np.linalg.svd(C - c0)[2][0]
    off = np.linalg.norm((C - c0) - np.outer((C - c0) @ u, u), axis=1)
    log(f"  distances to the line through cams 01-05 (cm): {np.round(off * 100, 1).tolist()}; "
        f"spacing (m): {np.round(np.linalg.norm(np.diff(C, axis=0), axis=1), 3).tolist()}")
    d = out / "idiap_params/mingling_2_top/camera_05"
    d.mkdir(parents=True, exist_ok=True)
    (d / "extrinsic.json").write_text(json.dumps({"rvec": [[float(v)] for v in r], "tvec": [[float(v)] for v in t]},
                                                 indent=1))
    (out / "boards.json").write_text(json.dumps(
        [dict(frame=int(s["k"]), cam05=np.round(s["x5"], 3).tolist(), fixed_views=[int(c) for c, _ in s["views"]])
         for s in kept]))
    (out / "calib.log").write_text("\n".join(lines) + "\n")
    log(f"-> {d / 'extrinsic.json'}")


if __name__ == "__main__":
    main()
