#!/usr/bin/env python3
"""G05-LIBERO-Dataset 结构分析（LeRobot v3.0），输出 Markdown 草稿与 JSON 摘要。

用法:
    python3 tools/analyze_libero_dataset.py <suite_dir> [<suite_dir> ...] \
        --title "G05-LIBERO-Dataset 数据集分析" --out draft.md --json summary.json

只依赖 numpy / pandas / pyarrow；视频容器参数从 mp4 box 解析，不需要 ffmpeg。
生成的是自动草稿，供人工补业务解释；正式报告见 docs/reports/g05-libero_dataset_analysis.md。
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def human_bytes(n):
    n = float(n or 0)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:,.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} TiB"


def human_sec(sec):
    if sec is None:
        return "-"
    sec = float(sec)
    if sec < 60:
        return f"{sec:.2f} s"
    if sec < 3600:
        return f"{sec/60:.2f} min"
    return f"{sec/3600:.2f} h"


def fnum(x, nd=3):
    if x is None:
        return "-"
    return f"{float(x):.{nd}f}"


def fvec(v, nd=3):
    return "[" + ", ".join(fnum(x, nd) for x in v) + "]"


def arr_stats(arr):
    arr = np.asarray(arr, dtype=float)
    return {
        "min": np.nanmin(arr, axis=0).tolist(),
        "max": np.nanmax(arr, axis=0).tolist(),
        "mean": np.nanmean(arr, axis=0).tolist(),
        "std": np.nanstd(arr, axis=0).tolist(),
    }


def read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


# --------------------------------------------------------------------------- #
# MP4 容器解析
# --------------------------------------------------------------------------- #
class Mp4Probe:
    CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf"}

    def __init__(self, path: Path):
        self.path = path
        self.timescale = None
        self.duration = None
        self.nb_frames = None
        self.width = None
        self.height = None
        self.codec = None
        self.has_audio = False
        self._parse()

    def _parse(self):
        with open(self.path, "rb") as fh:
            self._walk(fh, 0, os.fstat(fh.fileno()).st_size)

    def _walk(self, fh, start, end):
        pos = start
        while pos + 8 <= end:
            fh.seek(pos)
            hdr = fh.read(8)
            if len(hdr) < 8:
                return
            size, typ = struct.unpack(">I4s", hdr)
            hdr_len = 8
            if size == 1:
                big = fh.read(8)
                if len(big) < 8:
                    return
                size = struct.unpack(">Q", big)[0]
                hdr_len = 16
            elif size == 0:
                size = end - pos
            if size < hdr_len:
                return
            body, body_end = pos + hdr_len, min(pos + size, end)
            if typ in self.CONTAINERS:
                self._walk(fh, body, body_end)
            elif typ == b"mvhd":
                self._mvhd(fh, body)
            elif typ == b"mdhd":
                self._mdhd(fh, body)
            elif typ == b"tkhd":
                self._tkhd(fh, body)
            elif typ == b"hdlr":
                fh.seek(body + 8)
                if fh.read(4) == b"soun":
                    self.has_audio = True
            elif typ == b"stsz":
                fh.seek(body + 8)
                raw = fh.read(4)
                if len(raw) == 4:
                    self.nb_frames = struct.unpack(">I", raw)[0]
            elif typ == b"stsd":
                self._stsd(fh, body)
            pos = body_end

    def _mvhd(self, fh, body):
        if self.duration is not None:
            return
        fh.seek(body)
        ver = fh.read(1)[0]
        fh.seek(body + 4 + (16 if ver == 1 else 8))
        ts = struct.unpack(">I", fh.read(4))[0]
        du = struct.unpack(">Q" if ver == 1 else ">I", fh.read(8 if ver == 1 else 4))[0]
        self.timescale, self.duration = ts, du

    def _mdhd(self, fh, body):
        fh.seek(body)
        ver = fh.read(1)[0]
        fh.seek(body + 4 + (16 if ver == 1 else 8))
        ts = struct.unpack(">I", fh.read(4))[0]
        du = struct.unpack(">Q" if ver == 1 else ">I", fh.read(8 if ver == 1 else 4))[0]
        if ts and self.timescale is None:
            self.timescale, self.duration = ts, du

    def _tkhd(self, fh, body):
        fh.seek(body)
        ver = fh.read(1)[0]
        fh.seek(body + (4 + 32 + 36 if ver == 1 else 4 + 20 + 36))
        raw = fh.read(8)
        if len(raw) == 8 and self.width in (None, 0):
            w, h = struct.unpack(">II", raw)
            if (w >> 16) and (h >> 16):
                self.width, self.height = w >> 16, h >> 16

    def _stsd(self, fh, body):
        entry = body + 8
        fh.seek(entry)
        hdr = fh.read(8)
        if len(hdr) < 8:
            return
        _size, fourcc = struct.unpack(">I4s", hdr)
        self.codec = fourcc.decode("latin-1").strip() or None
        fh.seek(entry + 32)
        raw = fh.read(4)
        if len(raw) == 4 and self.width in (None, 0):
            w, h = struct.unpack(">HH", raw)
            if w and h:
                self.width, self.height = w, h

    @property
    def fps(self):
        if self.timescale and self.duration and self.nb_frames:
            return self.nb_frames * self.timescale / self.duration
        return None

    @property
    def seconds(self):
        if self.timescale and self.duration:
            return self.duration / self.timescale
        return None


# --------------------------------------------------------------------------- #
# 几何 / 四元数
# --------------------------------------------------------------------------- #
def rotvec_to_mat(v):
    v = np.asarray(v, dtype=float)
    th = np.linalg.norm(v, axis=1)
    k = np.divide(v, th[:, None], out=np.zeros_like(v), where=th[:, None] > 1e-12)
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1] = -k[:, 2]
    K[:, 0, 2] = k[:, 1]
    K[:, 1, 0] = k[:, 2]
    K[:, 1, 2] = -k[:, 0]
    K[:, 2, 0] = -k[:, 1]
    K[:, 2, 1] = k[:, 0]
    return (np.eye(3)[None].repeat(len(v), 0)
            + np.sin(th)[:, None, None] * K
            + (1 - np.cos(th))[:, None, None] * (K @ K))


def euler_to_mat(v):
    r, p, y = v[:, 0], v[:, 1], v[:, 2]
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    R = np.empty((len(v), 3, 3))
    R[:, 0, 0] = cy * cp
    R[:, 0, 1] = cy * sp * sr - sy * cr
    R[:, 0, 2] = cy * sp * cr + sy * sr
    R[:, 1, 0] = sy * cp
    R[:, 1, 1] = sy * sp * sr + cy * cr
    R[:, 1, 2] = sy * sp * cr - cy * sr
    R[:, 2, 0] = -sp
    R[:, 2, 1] = cp * sr
    R[:, 2, 2] = cp * cr
    return R


def log_so3(R):
    tr = np.trace(R, axis1=1, axis2=2)
    c = np.clip((tr - 1) / 2, -1, 1)
    th = np.arccos(c)
    w = np.stack([R[:, 2, 1] - R[:, 1, 2],
                  R[:, 0, 2] - R[:, 2, 0],
                  R[:, 1, 0] - R[:, 0, 1]], axis=1)
    return w * (th / (2 * np.sin(th) + 1e-12))[:, None]


def rotvec_to_quat(v):
    v = np.asarray(v, dtype=float)
    th = np.linalg.norm(v, axis=1)
    half = th / 2
    scale = np.divide(np.sin(half), th, out=np.zeros_like(th), where=th > 1e-12)
    q = np.zeros((len(v), 4))
    q[:, :3] = v * scale[:, None]
    q[:, 3] = np.cos(half)
    return q


def grouped_episodes(df):
    ep = df["episode_index"].to_numpy()
    uniq, starts, counts = np.unique(ep, return_index=True, return_counts=True)
    order = np.argsort(starts)
    uniq, starts, counts = uniq[order], starts[order], counts[order]
    sorted_rows = bool(np.all(np.diff(ep) >= 0))
    return uniq, starts, counts, sorted_rows


# --------------------------------------------------------------------------- #
# 单包
# --------------------------------------------------------------------------- #
def probe_video_dir(d: Path, label: str) -> dict:
    cams = []
    for cam_dir in sorted(d.glob("*")):
        if not cam_dir.is_dir():
            continue
        files = sorted(cam_dir.glob("chunk-*/file-*.mp4"))
        if not files:
            continue
        rows = []
        for f in files:
            p = Mp4Probe(f)
            rows.append({
                "file": f.name,
                "file_index": int(f.stem.split("-")[-1]),
                "frames": p.nb_frames,
                "seconds": p.seconds,
                "fps": p.fps,
                "codec": p.codec,
                "width": p.width,
                "height": p.height,
                "bytes": f.stat().st_size,
            })
        frames = sum(r["frames"] or 0 for r in rows)
        sec = sum(r["seconds"] or 0 for r in rows)
        size = sum(r["bytes"] for r in rows)
        cams.append({
            "camera": cam_dir.name,
            "short": cam_dir.name.replace("observation.images.", ""),
            "files": rows,
            "n_files": len(rows),
            "frames": frames,
            "seconds": sec,
            "fps": float(np.mean([r["fps"] for r in rows if r["fps"]])) if rows else None,
            "codec": rows[0]["codec"] if rows else None,
            "resolution": f"{rows[0]['width']}x{rows[0]['height']}" if rows else None,
            "bytes": size,
            "bytes_per_frame": size / frames if frames else None,
            "mbps": size * 8 / sec / 1e6 if sec else None,
        })
    return {"label": label, "cameras": cams,
            "bytes": sum(c["bytes"] for c in cams),
            "frames": sum(c["frames"] for c in cams)}


def analyze_suite(path: Path) -> dict:
    info = read_json(path / "meta/info.json", {}) or {}
    features = info.get("features", {}) or {}
    frame_files = sorted(path.glob("data/chunk-*/file-*.parquet"))
    df = pd.concat([pq.read_table(f).to_pandas() for f in frame_files], ignore_index=True)
    ep_files = sorted(path.glob("meta/episodes/chunk-*/file-*.parquet"))
    episodes = pd.concat([pq.read_table(f).to_pandas() for f in ep_files], ignore_index=True)
    tasks_df = pq.read_table(path / "meta/tasks.parquet").to_pandas()
    # tasks.parquet 的 index 是任务串，列是 task_index
    tasks = [str(t) for t in tasks_df.index.tolist()]
    fps = float(info.get("fps") or 20)
    N = len(df)

    # ---- 基础 ----
    ep_ids, starts, counts, sorted_rows = grouped_episodes(df)
    n_ep = len(ep_ids)
    lengths = counts.astype(int)
    state = np.stack(df["observation.state"].to_numpy())
    ee = np.stack(df["observation.states.ee_state"].to_numpy())
    joint = np.stack(df["observation.states.joint_state"].to_numpy())
    grip = np.stack(df["observation.states.gripper_state"].to_numpy())
    act = np.stack(df["action"].to_numpy())
    pos = state[:, 0:3]
    rot = state[:, 3:6]
    grip_w = state[:, 6] - state[:, 7]
    timestamp = df["timestamp"].to_numpy(dtype=float)
    frame_index = df["frame_index"].to_numpy()
    task_index = df["task_index"].to_numpy()
    ep = df["episode_index"].to_numpy()

    # ---- episode 长度 ----
    hist_counts, hist_edges = np.histogram(lengths, bins=10)
    ep_len = {
        "min": int(lengths.min()), "max": int(lengths.max()),
        "mean": float(lengths.mean()), "median": float(np.median(lengths)),
        "std": float(lengths.std()),
        "p10": float(np.percentile(lengths, 10)),
        "p90": float(np.percentile(lengths, 90)),
        "hist": [{"lo": float(hist_edges[i]), "hi": float(hist_edges[i + 1]),
                  "n": int(hist_counts[i])} for i in range(len(hist_counts))],
        "n_ep": n_ep,
    }
    meta_len = episodes["length"].to_numpy()
    meta_len_match = bool(len(meta_len) == n_ep and np.array_equal(meta_len, lengths))
    # 尾部动作窗口（32 步 clamp）涉及帧占比
    action_chunk = 32
    # action chunk 为 [t, t+action_chunk-1]：t+action_chunk-1 >= L 的起始帧会 clamp
    tail_frames = int(sum(min(action_chunk - 1, int(x)) for x in lengths))

    # ---- 时间轴 ----
    dt_all = []
    gap_eps = 0
    ts_dev = 0.0
    frame_dev = 0
    for s, c in zip(starts, counts):
        t = timestamp[s:s + c]
        fi = frame_index[s:s + c]
        if c > 1:
            d = np.diff(t)
            dt_all.append(d)
            gap_eps += int((d > 1.5 / fps).any())
        ts_dev = max(ts_dev, float(np.max(np.abs(t - np.arange(c) / fps))))
        frame_dev += int(not np.array_equal(fi, np.arange(c)))
    dt_all = np.concatenate(dt_all) if dt_all else np.array([])
    dt_stats = {
        "median": float(np.median(dt_all)) if len(dt_all) else None,
        "min": float(dt_all.min()) if len(dt_all) else None,
        "max": float(dt_all.max()) if len(dt_all) else None,
        "n_unique": int(len(np.unique(np.round(dt_all, 6)))) if len(dt_all) else 0,
        "episodes_with_gap": gap_eps,
        "expected": 1.0 / fps,
        "timestamp_max_dev": ts_dev,
        "frame_index_violations": frame_dev,
    }

    # ---- meta / 索引 ----
    idx = df["index"].to_numpy()
    index_contig = bool(np.array_equal(idx, np.arange(N)))
    ds_from = episodes["dataset_from_index"].to_numpy()
    ds_to = episodes["dataset_to_index"].to_numpy()
    meta_index_ok = bool(
        len(episodes) == n_ep
        and np.array_equal(ep_ids, np.arange(n_ep))
        and ds_from[0] == 0
        and np.array_equal(ds_from[1:], ds_to[:-1])
        and ds_to[-1] == N
    )
    dup = int(df.duplicated(subset=["episode_index", "frame_index"]).sum()) if n_ep else 0
    nulls = {c: int(df[c].isna().sum()) for c in df.columns}

    # ---- state ----
    state_stats = arr_stats(state)
    rot_norm = np.linalg.norm(rot, axis=1)
    q = rotvec_to_quat(rot)
    q_norm = np.linalg.norm(q, axis=1)
    # 角速度：相邻帧相对旋转角（四元数点积）
    dot = np.abs(np.sum(q[:-1] * q[1:], axis=1))
    ang_step = 2 * np.arccos(np.clip(dot, 0, 1))
    ep_mask = ep[1:] == ep[:-1]
    lin_step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    lin = lin_step[ep_mask] * fps
    ang = ang_step[ep_mask] * fps
    speed = {
        "lin_mean": float(lin.mean()),
        "lin_p95": float(np.percentile(lin, 95)),
        "lin_max": float(lin.max()),
        "ang_mean": float(ang.mean()),
        "ang_p95": float(np.percentile(ang, 95)),
        "ang_max": float(ang.max()),
    }

    # ---- 夹爪 ----
    ep_min_w, ep_max_w = [], []
    for s, c in zip(starts, counts):
        w = grip_w[s:s + c]
        ep_min_w.append(float(w.min()))
        ep_max_w.append(float(w.max()))
    ep_min_w = np.array(ep_min_w)
    ep_max_w = np.array(ep_max_w)
    grip_stats = {
        "dims": arr_stats(grip),
        "width_min": float(grip_w.min()), "width_max": float(grip_w.max()),
        "width_mean": float(grip_w.mean()),
        "episode_min": {
            "median": float(np.median(ep_min_w)),
            "p10": float(np.percentile(ep_min_w, 10)),
            "p90": float(np.percentile(ep_min_w, 90)),
            "min": float(ep_min_w.min()), "max": float(ep_min_w.max()),
        },
        "episode_max": {
            "median": float(np.median(ep_max_w)),
            "p10": float(np.percentile(ep_max_w, 10)),
            "min": float(ep_max_w.min()),
        },
        "episode_span": {
            "median": float(np.median(ep_max_w - ep_min_w)),
            "p10": float(np.percentile(ep_max_w - ep_min_w, 10)),
            "max": float((ep_max_w - ep_min_w).max()),
        },
        "frac_min_lt_0.005": float(np.mean(ep_min_w < 0.005)),
        "frac_min_lt_0.01": float(np.mean(ep_min_w < 0.01)),
        "n_min_lt_0.005": int((ep_min_w < 0.005).sum()),
    }

    # ---- action ----
    act_stats = arr_stats(act)
    zero_frac = (np.abs(act) < 1e-12).mean(axis=0).tolist()
    switches = []
    for s, c in zip(starts, counts):
        gcmd = act[s:s + c, 6]
        switches.append(int(np.abs(np.diff(gcmd)).sum()))
    switches = np.array(switches)
    delta_w = np.diff(grip_w)
    cmd_open = act[:-1, 6][ep_mask] == 1
    dw_open = float(delta_w[ep_mask][cmd_open].mean())
    dw_close = float(delta_w[ep_mask][~cmd_open].mean())
    uniq_counts = [int(len(np.unique(act[:, i]))) for i in range(act.shape[1])]
    min_steps = []
    for i in range(act.shape[1]):
        v = np.unique(act[:, i].astype(np.float64))
        d = np.diff(v)
        d = d[d > 1e-12]
        min_steps.append(float(d.min()) if len(d) else 0.0)
    action = {
        "stats": act_stats,
        "zero_frac": zero_frac,
        "unique_counts": uniq_counts,
        "min_steps": min_steps,
        "all_zero_rows": int((np.abs(act).sum(axis=1) == 0).sum()),
        "gripper_values": {str(v): int((act[:, 6] == v).sum()) for v in np.unique(act[:, 6])},
        "gripper_open_frac": float((act[:, 6] == 1).mean()),
        "switches_median": float(np.median(switches)),
        "switches_p90": float(np.percentile(switches, 90)),
        "delta_when_cmd_1": dw_open,
        "delta_when_cmd_0": dw_close,
        "identical_consecutive_state_rows": int(
            (np.abs(state[1:] - state[:-1]).max(axis=1) == 0)[ep_mask].sum()
        ),
    }

    # ---- action 与 state 的数值关系（口径校验，不是监督一致性） ----
    dp = np.diff(pos, axis=0)[ep_mask]
    da = np.diff(rot, axis=0)[ep_mask]
    aa = act[:-1, :6][ep_mask]
    trans = {}
    for i, ax in enumerate("xyz"):
        slope, intercept = np.polyfit(aa[:, i], dp[:, i], 1)
        pred = slope * aa[:, i] + intercept
        r2 = 1 - np.var(dp[:, i] - pred) / np.var(dp[:, i])
        trans[ax] = {
            "corr": float(np.corrcoef(aa[:, i], dp[:, i])[0, 1]),
            "slope": float(slope), "r2": float(r2),
        }
    R_rot = rotvec_to_mat(rot)
    R_rel_world = np.einsum("nij,nkj->nik", R_rot[1:], R_rot[:-1])
    w_world = log_so3(R_rel_world)[ep_mask]
    R_eul = euler_to_mat(rot)
    R_eul_rel = np.einsum("nij,nkj->nik", R_eul[1:], R_eul[:-1])
    w_eul = log_so3(R_eul_rel)[ep_mask]
    rotcheck = {}
    for i, ax in enumerate("xyz"):
        rotcheck[ax] = {
            "corr_rotvec": float(np.corrcoef(w_world[:, i], aa[:, 3 + i])[0, 1]),
            "corr_euler": float(np.corrcoef(w_eul[:, i], aa[:, 3 + i])[0, 1]),
        }
    action_state = {
        "translation": trans,
        "rotation": rotcheck,
        "rotvec_norm": {
            "min": float(rot_norm.min()), "mean": float(rot_norm.mean()),
            "p95": float(np.percentile(rot_norm, 95)), "max": float(rot_norm.max()),
            "frac_gt_pi": float(np.mean(rot_norm > np.pi + 1e-6)),
        },
        "quat_norm": {"min": float(q_norm.min()), "max": float(q_norm.max())},
    }

    # ---- tasks ----
    ep_task = []
    for s, c in zip(starts, counts):
        ep_task.append(int(task_index[s]))
    ep_task = np.array(ep_task)
    task_frames = {str(tasks[i]): int((task_index == i).sum()) for i in range(len(tasks))}
    task_eps = {str(tasks[i]): int((ep_task == i).sum()) for i in range(len(tasks))}
    tasks_in_ep = episodes["tasks"].tolist()
    task_consistent = True
    for i, s in enumerate(starts):
        if list(tasks_in_ep[i]) != [tasks[int(task_index[s])]]:
            task_consistent = False
            break

    # ---- 视频 ----
    vids = probe_video_dir(path / "videos", "videos")
    for cam in vids["cameras"]:
        cam_key = cam["camera"]
        fi_col = f"videos/{cam_key}/file_index"
        chunk_col = f"videos/{cam_key}/chunk_index"
        sub = episodes[[fi_col, chunk_col, "length",
                        f"videos/{cam_key}/from_timestamp",
                        f"videos/{cam_key}/to_timestamp"]]
        max_diff = 0
        max_sec_diff = 0.0
        for f in cam["files"]:
            sel = sub[(sub[fi_col] == f["file_index"]) & (sub[chunk_col] == 0)]
            exp_frames = int(sel["length"].sum())
            exp_sec = float(sel[f"videos/{cam_key}/to_timestamp"].max() or 0)
            max_diff = max(max_diff, abs(int(f["frames"] or 0) - exp_frames))
            max_sec_diff = max(max_sec_diff, abs(float(f["seconds"] or 0) - exp_sec))
        cam["reconcile_frames_max_diff"] = max_diff
        cam["reconcile_seconds_max_diff"] = max_sec_diff
        cam["data_frames"] = N
        cam["frames_match_data"] = bool(cam["frames"] == N)
    extras = {}
    for sub, label in (("videos_h264", "h264"), ("videos_depth", "depth")):
        if (path / sub).is_dir():
            e = probe_video_dir(path / sub, label)
            for cam in e["cameras"]:
                cam["frames_match_data"] = bool(cam["frames"] == N)
                cam["reconcile_frames_max_diff"] = abs(cam["frames"] - N)
            extras[sub] = e

    # ---- 字节 ----
    def dir_bytes(p):
        if not p.exists():
            return 0
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    bytes_by_part = {
        "data": dir_bytes(path / "data"),
        "meta": dir_bytes(path / "meta"),
        "videos": dir_bytes(path / "videos"),
        "videos_h264": dir_bytes(path / "videos_h264"),
        "videos_depth": dir_bytes(path / "videos_depth"),
    }
    total_bytes = sum(bytes_by_part.values())

    # meta/stats.json 与数据表全局统计一致性（state/action 的 min/max/mean/std）
    stats_json = read_json(path / "meta/stats.json", {}) or {}
    stats_consistent = True
    for key, arr in (("observation.state", state), ("action", act)):
        block = stats_json.get(key, {})
        for stat, fn in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std)):
            ref = block.get(stat)
            if ref is None:
                continue
            if np.max(np.abs(np.asarray(ref) - fn(arr.astype(np.float64), axis=0))) > 1e-5:
                stats_consistent = False

    # 逐任务夹爪最小开度中位（人工归因用）
    task_min_width = {}
    for i, task in enumerate(tasks):
        vals = []
        for k, (s0, c0) in enumerate(zip(starts, counts)):
            if int(task_index[s0]) == i:
                vals.append(ep_min_w[k])
        if vals:
            task_min_width[str(task)] = {
                "median": float(np.median(vals)),
                "p10": float(np.percentile(vals, 10)),
                "frac_lt_0.005": float(np.mean(np.array(vals) < 0.005)),
            }

    # ---- 质量 ----
    checks = [
        ("null 数", int(sum(nulls.values())), int(sum(nulls.values())) == 0),
        ("(episode, frame) 重复", dup, dup == 0),
        ("episode 数 = info.total_episodes", n_ep,
         n_ep == int(info.get("total_episodes", -1))),
        ("meta length = 数据表长度", int(meta_len.sum()), meta_len_match),
        ("dt == 1/fps（float32 容差 1e-4）", dt_stats["max"],
         abs(dt_stats["median"] - 1.0 / fps) < 1e-4 and
         (dt_stats["max"] - dt_stats["min"]) < 1e-4),
        ("时间戳最大偏差（s）", round(ts_dev, 8), ts_dev < 1e-5),
        ("frame_index 断点", frame_dev, frame_dev == 0),
        ("index 连续", index_contig, index_contig),
        ("meta from/to 连续", meta_index_ok, meta_index_ok),
        ("state 冗余列一致", 0.0, max(
            float(np.abs(ee - state[:, :6]).max()),
            float(np.abs(grip - state[:, 6:8]).max())) == 0.0),
        ("action 夹爪二值", 2, set(np.unique(act[:, 6]).tolist()) == {0.0, 1.0}),
        ("任务标签 = meta tasks", len(tasks), task_consistent),
        ("meta/stats.json 与数据表一致", 0.0, stats_consistent),
    ]
    for cam in vids["cameras"]:
        checks.append((f"视频帧数对账 {cam['short']}", cam["frames"],
                       cam["frames_match_data"] and cam["reconcile_frames_max_diff"] == 0))

    return {
        "name": path.name,
        "short": path.name.replace("_no_noops_lerobot", ""),
        "path": str(path),
        "info": {k: info.get(k) for k in
                 ("codebase_version", "robot_type", "total_episodes", "total_frames",
                  "total_tasks", "fps", "splits", "data_path", "video_path")},
        "features": features,
        "n_episodes": n_ep,
        "n_frames": N,
        "fps": fps,
        "duration_s": N / fps,
        "bytes_by_part": bytes_by_part,
        "total_bytes": total_bytes,
        "ep_len": ep_len,
        "meta_len_sum": int(meta_len.sum()),
        "tail_frames_32": tail_frames,
        "tail_fraction_32": tail_frames / N,
        "dt": dt_stats,
        "ep_lengths": lengths.tolist(),
        "ep_min_widths": ep_min_w.tolist(),
        "sorted_rows": sorted_rows,
        "index_contiguous": index_contig,
        "meta_index_ok": meta_index_ok,
        "dup_frames": dup,
        "null_counts": nulls,
        "episode_index": {"min": int(ep_ids.min()), "max": int(ep_ids.max()), "n": len(ep_ids)},
        "state": {
            "stats": state_stats,
            "pos": {"min": pos.min(axis=0).tolist(), "max": pos.max(axis=0).tolist(),
                    "mean": pos.mean(axis=0).tolist(), "std": pos.std(axis=0).tolist()},
            "pos_z_quantiles": np.quantile(pos[:, 2], [0, 0.01, 0.5, 0.99, 1]).tolist(),
            "initial_state_mean": state[starts].mean(axis=0).tolist(),
            "rotvec": {"min": rot.min(axis=0).tolist(), "max": rot.max(axis=0).tolist(),
                       "mean": rot.mean(axis=0).tolist(), "std": rot.std(axis=0).tolist()},
            "rot_norm": action_state["rotvec_norm"],
            "joint": {"stats": arr_stats(joint)},
            "speed": speed,
            "redundant": {
                "ee_equals_state6_maxabs": float(np.abs(ee - state[:, :6]).max()),
                "gripper_equals_state67_maxabs": float(np.abs(grip - state[:, 6:8]).max()),
            },
        },
        "gripper": grip_stats,
        "action": action,
        "action_state": action_state,
        "tasks": tasks,
        "task_frames": task_frames,
        "task_eps": task_eps,
        "task_consistent": task_consistent,
        "task_min_width": task_min_width,
        "videos": vids,
        "videos_extra": extras,
        "checks": [{"name": n, "value": v, "ok": bool(ok)} for n, v, ok in checks],
        "feature_names": {
            k: (v.get("names") if isinstance(v, dict) else None)
            for k, v in features.items() if isinstance(v, dict)
        },
    }


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def merge(suites):
    total_ep = sum(s["n_episodes"] for s in suites)
    total_frames = sum(s["n_frames"] for s in suites)
    total_bytes = sum(s["total_bytes"] for s in suites)
    all_lengths = np.concatenate([np.asarray(s["ep_lengths"]) for s in suites])
    hc, he = np.histogram(all_lengths, bins=10)
    tasks = []
    dup_tasks = []
    for s in suites:
        for t in s["tasks"]:
            if t in tasks:
                dup_tasks.append(t)
            else:
                tasks.append(t)
    return {
        "n_suites": len(suites),
        "n_episodes": total_ep,
        "n_frames": total_frames,
        "duration_s": total_frames / suites[0]["fps"],
        "total_bytes": total_bytes,
        "bytes_by_part": {
            k: sum(s["bytes_by_part"][k] for s in suites)
            for k in suites[0]["bytes_by_part"]
        },
        "tasks": tasks,
        "n_tasks": len(tasks),
        "duplicate_tasks": dup_tasks,
        "ep_len": {
            "min": int(all_lengths.min()), "max": int(all_lengths.max()),
            "mean": float(all_lengths.mean()), "median": float(np.median(all_lengths)),
            "std": float(all_lengths.std()),
            "p10": float(np.percentile(all_lengths, 10)),
            "p90": float(np.percentile(all_lengths, 90)),
            "hist": [{"lo": float(he[i]), "hi": float(he[i + 1]), "n": int(hc[i])}
                     for i in range(len(hc))],
        },
        "frame_share": {s["short"]: s["n_frames"] / total_frames for s in suites},
        "episode_share": {s["short"]: s["n_episodes"] / total_ep for s in suites},
        "fps_values": sorted({s["fps"] for s in suites}),
        "robot_types": sorted({s["info"]["robot_type"] for s in suites}),
        "camera_layouts": sorted({tuple(sorted(c["short"] for c in s["videos"]["cameras"]))
                                  for s in suites}),
    }


def render(suites, merged, title, generated_at):
    lines = []
    A = lines.append
    A(f"# {title}")
    A("")
    A(f"> 生成时间：{generated_at}（自动草稿；业务解释待补）")
    A("")
    A("## 0. 结论速览（TL;DR）")
    A("")
    A("| 项 | 值 |")
    A("| --- | --- |")
    A(f"| 数据集 | {merged['n_suites']} 个 suite / {merged['n_episodes']} episodes / "
      f"{merged['n_frames']:,} 帧 / {human_sec(merged['duration_s'])} |")
    A(f"| 格式 | LeRobot {suites[0]['info']['codebase_version']}；robot_type = "
      f"{'/'.join(merged['robot_types'])} |")
    A(f"| 规模 | 落盘 {human_bytes(merged['total_bytes'])}；active videos "
      f"{human_bytes(merged['bytes_by_part']['videos'])} |")
    A(f"| 帧率 | {', '.join(str(x) for x in merged['fps_values'])} fps；dt 差分恒定 |")
    A(f"| 任务 | {merged['n_tasks']} 个英文任务串（{len(merged['duplicate_tasks'])} 个重复） |")
    A(f"| 相机 | " + "、".join(sorted({c["short"] for s in suites for c in s["videos"]["cameras"]})) + " |")
    A("")
    A("## 1. 数据来源与位置")
    A("")
    A("| suite | 本地路径 | 云上来源 |")
    A("| --- | --- | --- |")
    for s in suites:
        A(f"| `{s['short']}` | `{s['path']}` | HF `OpenGalaxea/G05-LIBERO-Dataset` |")
    A("")
    A("## 2. 目录结构")
    A("")
    A("标准 LeRobot v3.0 布局：`meta/info.json`、`meta/episodes/`、`meta/tasks.parquet`、"
      "`data/chunk-*/file-*.parquet`、`videos/observation.images.<cam>/chunk-*/file-*.mp4`。")
    A("")
    A("附加目录：`videos_h264/`、`videos_depth/`（都存在，但未在 info.json 登记）。")
    A("")
    A("## 3. 规模与元信息")
    A("")
    A("| suite | episodes | frames | 时长 | fps | data | videos | h264 | depth | 合计 |")
    A("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in suites:
        b = s["bytes_by_part"]
        A(f"| `{s['short']}` | {s['n_episodes']} | {s['n_frames']:,} | "
          f"{human_sec(s['duration_s'])} | {s['fps']:g} | {human_bytes(b['data'])} | "
          f"{human_bytes(b['videos'])} | {human_bytes(b['videos_h264'])} | "
          f"{human_bytes(b['videos_depth'])} | {human_bytes(s['total_bytes'])} |")
    A(f"| **合并** | **{merged['n_episodes']}** | **{merged['n_frames']:,}** | "
      f"**{human_sec(merged['duration_s'])}** | — | "
      f"**{human_bytes(merged['bytes_by_part']['data'])}** | "
      f"**{human_bytes(merged['bytes_by_part']['videos'])}** | "
      f"**{human_bytes(merged['bytes_by_part']['videos_h264'])}** | "
      f"**{human_bytes(merged['bytes_by_part']['videos_depth'])}** | "
      f"**{human_bytes(merged['total_bytes'])}** |")
    A("")
    A("## 4. episode 长度分布")
    A("")
    A("| suite | min | max | mean | median | std | p10 | p90 |")
    A("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in suites:
        e = s["ep_len"]
        A(f"| `{s['short']}` | {e['min']} | {e['max']} | {e['mean']:.1f} | "
          f"{e['median']:.1f} | {e['std']:.1f} | {e['p10']:.1f} | {e['p90']:.1f} |")
    A("")
    A("## 5. 观测分析")
    A("")
    A("| suite | state 维 | pos x/y/z 范围 | 旋转向量范数 min–max | 线速度 mean/p95 (m/s) | 角速度 mean/p95 (rad/s) |")
    A("| --- | ---: | --- | --- | --- | --- |")
    for s in suites:
        st = s["state"]
        A(f"| `{s['short']}` | {st['stats']['mean'].__len__()} | "
          f"{fvec(st['pos']['min'])} … {fvec(st['pos']['max'])} | "
          f"{fnum(st['rot_norm']['min'])}–{fnum(st['rot_norm']['max'])} | "
          f"{fnum(st['speed']['lin_mean'])}/{fnum(st['speed']['lin_p95'])} | "
          f"{fnum(st['speed']['ang_mean'])}/{fnum(st['speed']['ang_p95'])} |")
    A("")
    A("## 6. 视觉分析")
    A("")
    A("| suite | 相机 | 分辨率 | codec | fps | 文件数 | 帧数 | 时长 | 码率 |")
    A("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for s in suites:
        for c in s["videos"]["cameras"]:
            A(f"| `{s['short']}` | `{c['short']}` | {c['resolution']} | {c['codec']} | "
              f"{c['fps']:.1f} | {c['n_files']} | {c['frames']:,} | "
              f"{human_sec(c['seconds'])} | {c['mbps']:.2f} Mbps |")
    A("")
    A("## 7. 动作与派生机制")
    A("")
    A("| suite | action 维 | 前 6 维范围 | 夹爪取值 | action[3:6] 与 state 旋转相关性 |")
    A("| --- | ---: | --- | --- | --- |")
    for s in suites:
        a = s["action"]["stats"]
        vals = ",".join(s["action"]["gripper_values"].keys())
        rc = s["action_state"]["rotation"]
        A(f"| `{s['short']}` | {len(a['min'])} | {fvec(a['min'][:6])} … {fvec(a['max'][:6])} | "
          f"{{{vals}}} | "
          f"rotvec {fnum(rc['x']['corr_rotvec'],2)}/{fnum(rc['y']['corr_rotvec'],2)}/"
          f"{fnum(rc['z']['corr_rotvec'],2)} vs euler "
          f"{fnum(rc['x']['corr_euler'],2)}/{fnum(rc['y']['corr_euler'],2)}/"
          f"{fnum(rc['z']['corr_euler'],2)} |")
    A("")
    A("## 8. 任务语言标签")
    A("")
    for s in suites:
        A(f"- `{s['short']}`：{len(s['tasks'])} 个任务；"
          f"episode 数 {min(s['task_eps'].values())}–{max(s['task_eps'].values())}，"
          f"帧数 {min(s['task_frames'].values()):,}–{max(s['task_frames'].values()):,}")
    A("")
    A("## 9. 采集与修复链")
    A("")
    A("无 `source_timestamp` / `repair_history` 字段；仿真数据，无采集窗口和修复历史。")
    A("")
    A("## 10. 合并可行性与混训建议")
    A("")
    A("| 检查 | 结果 |")
    A("| --- | --- |")
    A(f"| fps | {merged['fps_values']} |")
    A(f"| robot_type | {merged['robot_types']} |")
    A(f"| 相机布局 | {merged['camera_layouts']} |")
    A(f"| 任务并集 | {merged['n_tasks']} 个（重复 {len(merged['duplicate_tasks'])}） |")
    A("")
    A("## 11. 数据质量观察与注意点")
    A("")
    for s in suites:
        bad = [c for c in s["checks"] if not c["ok"]]
        A(f"- `{s['short']}`：{len(s['checks'])-len(bad)}/{len(s['checks'])} 项通过"
          + (f"；未过：{bad}" if bad else ""))
    A("")
    A("## 12. 快速复现")
    A("")
    A("```bash")
    A("cd /root/workspace/GalaxeaVLA")
    A("python3 /root/workspace/agent-skills/dataset-analysis/dataset_sanity.py data/libero/<suite>")
    A(".venv/bin/python tools/analyze_libero_dataset.py data/libero/<suite> \\")
    A("    --out /tmp/<suite>_draft.md --json /tmp/<suite>_summary.json")
    A("```")
    A("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suites", nargs="+")
    ap.add_argument("--title", default="G05-LIBERO-Dataset 数据集分析")
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    suites = [analyze_suite(Path(p)) for p in args.suites]
    merged = merge(suites)
    now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S %Z")
    text = render(suites, merged, args.title, now)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(
            {"generated_at": now, "suites": suites, "merged": merged},
            ensure_ascii=False, indent=2), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
