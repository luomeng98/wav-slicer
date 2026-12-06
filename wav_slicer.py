#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wav_slicer.py — 长音频自动切句 + 可视化编辑（用于 AI 音色训练数据准备）

特点
  * 只用 Python 标准库 + numpy，不需要 ffmpeg / soundfile / scipy，不用装任何东西
  * 自动估计静音阈值，也可手动拖滑块微调
  * 切点落在静音中间，不切掉字头字尾；超长段自动在能量最低处再切开；碎段自动合并
  * 输出保持原采样率 / 原位深 / 原声道，不重采样不转码
  * 切完可直接在波形上拖边界、删段、合并、拆分、试听，改完重新导出
  * 支持命令行批量跑

用法
  GUI:      python wav_slicer.py
  打开文件: python wav_slicer.py 录音.wav
  命令行:   python wav_slicer.py --auto 录音.wav -o 输出目录
  批量:     python wav_slicer.py --auto D:/音频目录 -o D:/切好
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile
import time
import wave

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.stderr.write("缺少 numpy，请先执行:  python -m pip install numpy\n")
    raise

APP_NAME = "WAV 切句器"
PROJECT_SUFFIX = ".segments.json"

# 默认参数（中文朗读/配音习惯）
DEFAULTS = {
    "threshold_db": None,     # None = 自动估计
    "min_silence_ms": 300,    # 多长的静音才算一句话的分界
    "min_length_ms": 800,     # 短于此的碎段会被合并掉
    "max_length_ms": 10000,   # 长于此的段会在低能量处再切一刀
    "pad_ms": 60,             # 切点两侧各留一点余量，避免削掉字头字尾
}


# --------------------------------------------------------------------------
# 音频读取 / 分析
# --------------------------------------------------------------------------

class WavInfo:
    __slots__ = ("path", "channels", "sampwidth", "framerate", "nframes")

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        with wave.open(self.path, "rb") as w:
            if w.getcomptype() != "NONE":
                raise ValueError("只支持非压缩 PCM 格式的 wav：%s" % self.path)
            self.channels = w.getnchannels()
            self.sampwidth = w.getsampwidth()
            self.framerate = w.getframerate()
            self.nframes = w.getnframes()
        if self.sampwidth not in (1, 2, 3, 4):
            raise ValueError("不支持的位深：%d 字节/采样" % self.sampwidth)

    @property
    def frame_bytes(self) -> int:
        return self.channels * self.sampwidth

    @property
    def duration(self) -> float:
        return self.nframes / float(self.framerate or 1)

    def read_frames(self, start: int, end: int) -> bytes:
        start = max(0, int(start))
        end = min(self.nframes, int(end))
        if end <= start:
            return b""
        with wave.open(self.path, "rb") as w:
            w.setpos(start)
            return w.readframes(end - start)

    def params(self):
        with wave.open(self.path, "rb") as w:
            return w.getparams()


def decode_mono(raw: bytes, channels: int, sampwidth: int) -> np.ndarray:
    """把交错 PCM 字节解成单声道 float32（[-1, 1]）。"""
    if not raw:
        return np.zeros(0, dtype=np.float32)
    if sampwidth == 1:
        a = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        a = (a - 128.0) / 128.0
    elif sampwidth == 2:
        a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8)
        b = b[: (len(b) // 3) * 3].reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 0x800000, v - 0x1000000, v)
        a = v.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        a = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError("不支持的位深")
    if channels > 1:
        n = (a.size // channels) * channels
        a = a[:n].reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(a, dtype=np.float32)


class Analysis:
    """单遍扫描得到的分桶包络 + 分桶 dB。桶宽默认 5ms。"""

    __slots__ = ("info", "bucket", "db", "env_min", "env_max", "bucket_sec")

    def __init__(self, info: WavInfo, bucket: int, db, env_min, env_max):
        self.info = info
        self.bucket = int(bucket)
        self.db = db
        self.env_min = env_min
        self.env_max = env_max
        self.bucket_sec = self.bucket / float(info.framerate or 1)

    @property
    def n_buckets(self) -> int:
        return int(self.db.size)


def analyze(path: str, bucket_ms: float = 5.0, chunk_frames: int = 1 << 20,
            progress=None) -> Analysis:
    info = WavInfo(path)
    bucket = max(1, int(round(info.framerate * bucket_ms / 1000.0)))

    mins, maxs, sqs = [], [], []
    carry = np.zeros(0, dtype=np.float32)
    done = 0
    with wave.open(info.path, "rb") as w:
        while True:
            raw = w.readframes(chunk_frames)
            if not raw:
                break
            x = decode_mono(raw, info.channels, info.sampwidth)
            if carry.size:
                x = np.concatenate([carry, x])
            nb = x.size // bucket
            if nb:
                y = x[: nb * bucket].reshape(nb, bucket)
                mins.append(y.min(axis=1))
                maxs.append(y.max(axis=1))
                sqs.append(np.einsum("ij,ij->i", y, y, dtype=np.float64) / bucket)
            carry = x[nb * bucket:]
            done += nb
            if progress and done % 20000 == 0:
                progress(min(1.0, (w.tell() / max(1, info.nframes))))

    env_min = np.concatenate(mins).astype(np.float32) if mins else np.zeros(0, np.float32)
    env_max = np.concatenate(maxs).astype(np.float32) if maxs else np.zeros(0, np.float32)
    sq = np.concatenate(sqs) if sqs else np.zeros(0, np.float64)
    db = (10.0 * np.log10(sq + 1e-13)).astype(np.float32)
    return Analysis(info, bucket, db, env_min, env_max)


def auto_threshold(db: np.ndarray) -> float:
    """按整段能量分布估一个把语音/静音分开的阈值（dB）。

    特意分两种情况：
      * 能量起伏明显（正常录音）—— 在低分位和高分位之间取一个偏低的点；
      * 能量几乎是平的（整段连续发声，或整段纯静音）—— 用绝对电平判断：
        有明显声音就整体当语音（阈值压到最低之下），否则整体当静音。
    """
    if db.size == 0:
        return -40.0
    lo = float(np.percentile(db, 5))
    hi = float(np.percentile(db, 97))
    if hi - lo < 6.0:
        # 平的一段：靠绝对电平分辨「确实有声音」还是「什么都没录到」
        if lo > -50.0:
            return lo - 6.0          # 有声音：全部算语音
        return lo + 3.0              # 太安静：全部算静音
    thr = lo + 0.35 * (hi - lo)
    thr = min(max(thr, lo + 6.0), hi - 6.0)
    return float(thr)


def _runs(mask: np.ndarray):
    """返回 mask 中连续 True 的区间列表 [(start, end_exclusive), ...]。"""
    if mask.size == 0:
        return []
    m = mask.astype(np.int8)
    d = np.diff(np.concatenate(([0], m, [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _db_at(db: np.ndarray, bucket: int, sample: int) -> float:
    if db.size == 0:
        return -120.0
    i = int(sample // bucket)
    i = max(0, min(db.size - 1, i))
    return float(db[i])


def detect_segments(an: Analysis, threshold_db=None, min_silence_ms=None,
                    min_length_ms=None, max_length_ms=None, pad_ms=None):
    """在分析结果上跑一遍自动切分，返回 [[start, end], ...]（采样点索引）。"""
    thr = auto_threshold(an.db) if threshold_db is None else float(threshold_db)
    min_sil_ms = DEFAULTS["min_silence_ms"] if min_silence_ms is None else float(min_silence_ms)
    min_len_ms = DEFAULTS["min_length_ms"] if min_length_ms is None else float(min_length_ms)
    max_len_ms = DEFAULTS["max_length_ms"] if max_length_ms is None else float(max_length_ms)
    pad_ms = DEFAULTS["pad_ms"] if pad_ms is None else float(pad_ms)

    info = an.info
    sr = info.framerate
    n = info.nframes
    bucket = an.bucket
    db = an.db
    if n <= 0 or db.size == 0:
        return []

    mask = db > thr
    runs = _runs(mask)
    if not runs:
        return []

    # 丢掉过短的静音间隔
    merged = []
    cur = list(runs[0])
    for a, b in runs[1:]:
        gap_ms = (a - cur[1]) * bucket * 1000.0 / sr
        if gap_ms < max(1.0, min_sil_ms):
            cur[1] = b
        else:
            merged.append(tuple(cur))
            cur = [a, b]
    merged.append(tuple(cur))

    segs = []
    for a, b in merged:
        s = int(a * bucket)
        e = min(n, int(b * bucket) + bucket)
        if e > s:
            segs.append([s, e])
    if not segs:
        return []

    # 两侧留余量，但不越过与邻居的中点
    pad = int(sr * pad_ms / 1000.0)
    padded = []
    for i, (s, e) in enumerate(segs):
        lo = max(0, s - pad)
        hi = min(n, e + pad)
        if i > 0:
            prev_end = segs[i - 1][1]
            mid = (prev_end + s) // 2
            lo = max(lo, min(mid, s))
        if i < len(segs) - 1:
            nxt = segs[i + 1][0]
            mid = (e + nxt) // 2
            hi = min(hi, max(mid, e))
        if hi - lo > 0:
            padded.append([lo, hi])

    out = _split_long(padded, db, bucket, sr, min_len_ms, max_len_ms)
    out = _merge_short(out, db, bucket, sr, min_len_ms)
    return [[int(s), int(e)] for s, e in out if e > s]


def _split_long(segs, db, bucket, sr, min_len_ms, max_len_ms):
    """把超长段在「能量最低处」再切开；没有明显静音时就均分成几段。"""
    min_len = int(sr * min_len_ms / 1000.0)
    max_len = int(sr * max_len_ms / 1000.0)
    if max_len <= 0:
        return [list(s) for s in segs]
    max_len = max(max_len, min_len * 2)

    result = []

    def lowest_cut(x, y):
        """在 [x,y] 中段找一个能量最低点；找不到明显下陷返回 None。"""
        lo = x + min_len
        hi = y - min_len
        if hi <= lo:
            return None
        b0 = max(0, lo // bucket)
        b1 = min(db.size, hi // bucket)
        if b1 <= b0:
            return None
        win = db[b0:b1]
        if float(np.percentile(win, 90) - np.percentile(win, 10)) < 2.0:
            return None                      # 能量太平，硬切没意义
        cut = (b0 + int(np.argmin(win))) * bucket
        return cut if lo <= cut <= hi else None

    def rec(x, y, depth=0):
        length = y - x
        if length <= max_len or depth > 300:
            result.append([x, y])
            return
        cut = lowest_cut(x, y) if length <= max_len * 2 else None
        if cut is not None and x + min_len < cut < y - min_len:
            result.append([x, cut])
            rec(cut, y, depth + 1)
            return
        # 没有可用的静音下陷：整段按最长句均分，避免切出一堆碎片
        pieces = int(math.ceil(length / float(max_len)))
        pieces = max(2, pieces)
        step = length / float(pieces)
        for i in range(pieces):
            a = int(round(x + i * step))
            b = int(round(x + (i + 1) * step)) if i < pieces - 1 else y
            if b > a:
                result.append([a, b])

    for s, e in segs:
        rec(int(s), int(e))
    return result


def _merge_short(segs, db, bucket, sr, min_len_ms):
    min_len = int(sr * min_len_ms / 1000.0)
    if min_len <= 0 or len(segs) < 2:
        return [list(s) for s in segs]
    segs = [list(s) for s in segs]
    guard = 0
    while len(segs) > 1 and guard < 10000:
        guard += 1
        short = [i for i, s in enumerate(segs) if s[1] - s[0] < min_len]
        if not short:
            break
        i = min(short, key=lambda k: segs[k][1] - segs[k][0])
        if i == 0:
            j = 1
        elif i == len(segs) - 1:
            j = i - 1
        else:
            left = _db_at(db, bucket, segs[i][0])
            right = _db_at(db, bucket, segs[i][1])
            j = i - 1 if left <= right else i + 1
        a = min(segs[i][0], segs[j][0])
        b = max(segs[i][1], segs[j][1])
        lo, hi = min(i, j), max(i, j)
        segs[lo] = [a, b]
        del segs[hi]
    return segs


# --------------------------------------------------------------------------
# 导出
# --------------------------------------------------------------------------

def _safe_name(name: str) -> str:
    bad = '<>:"/\\|?*'
    out = "".join("_" if c in bad else c for c in name).strip(" .")
    return out or "audio"


def segment_dir_for(src_path: str, out_root: str = None) -> str:
    stem = _safe_name(os.path.splitext(os.path.basename(src_path))[0])
    if out_root:
        return os.path.join(out_root, stem)
    return os.path.join(os.path.dirname(os.path.abspath(src_path)), stem + "_slices")


def write_slice(info: WavInfo, start: int, end: int, out_path: str):
    data = info.read_frames(start, end)
    with wave.open(out_path, "wb") as w:
        w.setnchannels(info.channels)
        w.setsampwidth(info.sampwidth)
        w.setframerate(info.framerate)
        w.writeframes(data)


def export_segments(info: WavInfo, segments, out_dir: str, progress=None,
                    write_csv: bool = True,
                    meta_dir: str = None) -> list:
    """把片段写成 wav。

    write_csv=False 时不写 segments.csv（训练目录只想要纯 wav 时用）。
    meta_dir 默认就是 out_dir；给了别的目录就把 csv 挪过去。
    """
    os.makedirs(out_dir, exist_ok=True)
    stem = _safe_name(os.path.splitext(os.path.basename(info.path))[0])
    written = []
    total = len(segments)
    for i, (s, e) in enumerate(segments):
        name = "%s_%04d.wav" % (stem, i + 1)
        p = os.path.join(out_dir, name)
        write_slice(info, s, e, p)
        written.append((name, s, e))
        if progress:
            progress((i + 1) / float(max(1, total)), i + 1, total)

    if write_csv:
        csv_dir = meta_dir or out_dir
        os.makedirs(csv_dir, exist_ok=True)
        csv_path = os.path.join(csv_dir, "segments.csv")
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            cw = csv.writer(f)
            cw.writerow(["index", "file", "start_sec", "end_sec", "duration_sec"])
            sr = float(info.framerate)
            for i, (name, s, e) in enumerate(written, 1):
                cw.writerow([i, name, "%.3f" % (s / sr), "%.3f" % (e / sr),
                             "%.3f" % ((e - s) / sr)])
    return written


def clean_meta_files(out_dir: str) -> list:
    """删掉输出目录里的 csv 和工程文件，只留 wav。返回删掉的文件名。"""
    removed = []
    if not os.path.isdir(out_dir):
        return removed
    try:
        entries = os.listdir(out_dir)
    except OSError:
        return removed
    for fn in entries:
        low = fn.lower()
        if low == "segments.csv" or low.endswith(PROJECT_SUFFIX):
            p = os.path.join(out_dir, fn)
            try:
                if os.path.isfile(p):
                    os.remove(p)
                    removed.append(fn)
            except OSError:
                pass
    return removed


def save_project(info: WavInfo, segments, out_dir: str, params: dict, path: str = None):
    obj = {
        "version": 1,
        "app": APP_NAME,
        "source": info.path,
        "sample_rate": info.framerate,
        "channels": info.channels,
        "sampwidth": info.sampwidth,
        "total_frames": info.nframes,
        "out_dir": out_dir,
        "params": params,
        "segments": [{"start": int(s), "end": int(e)} for s, e in segments],
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if path is None:
        path = os.path.join(out_dir, _safe_name(os.path.splitext(os.path.basename(info.path))[0]) + PROJECT_SUFFIX)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return path


def load_project(path: str):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    src = obj.get("source")
    if not src or not os.path.isfile(src):
        raise ValueError("工程指向的原始音频不存在：\n%s" % src)
    segs = [[int(d["start"]), int(d["end"])] for d in obj.get("segments", [])]
    return src, segs, obj


# --------------------------------------------------------------------------
# 命令行
# --------------------------------------------------------------------------

def collect_wavs(paths) -> list:
    out = []
    for p in paths:
        p = os.path.abspath(p)
        if os.path.isdir(p):
            for root, _dirs, files in os.walk(p):
                for fn in sorted(files):
                    if fn.lower().endswith(".wav"):
                        out.append(os.path.join(root, fn))
        elif os.path.isfile(p):
            out.append(p)
        else:
            sys.stderr.write("跳过（不存在）：%s\n" % p)
    return out


def run_cli(args) -> int:
    files = collect_wavs(args.auto)
    if not files:
        sys.stderr.write("没找到 wav 文件\n")
        return 2
    rc = 0
    for idx, f in enumerate(files, 1):
        try:
            print("[%d/%d] %s" % (idx, len(files), f))
            an = analyze(f)
            segs = detect_segments(
                an,
                threshold_db=args.threshold_db,
                min_silence_ms=args.min_silence_ms,
                min_length_ms=args.min_length_ms,
                max_length_ms=args.max_length_ms,
                pad_ms=args.pad_ms,
            )
            if not segs:
                print("    没有检测到语音段，跳过")
                rc = 1
                continue
            out_dir = segment_dir_for(f, args.out)
            params = {
                "threshold_db": args.threshold_db,
                "min_silence_ms": args.min_silence_ms,
                "min_length_ms": args.min_length_ms,
                "max_length_ms": args.max_length_ms,
                "pad_ms": args.pad_ms,
            }
            if args.keep_meta:
                written = export_segments(an.info, segs, out_dir, write_csv=True)
                save_project(an.info, segs, out_dir, params)
                note = "（保留工程文件与 segments.csv）"
            else:
                written = export_segments(an.info, segs, out_dir, write_csv=False)
                removed = clean_meta_files(out_dir)
                note = "（已清理 %d 个辅助文件）" % len(removed) if removed else ""
            total = sum(e - s for s, e in segs) / float(an.info.framerate)
            print("    -> %d 句，有效时长 %.1fs，输出 %s%s"
                  % (len(written), total, out_dir, note))
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write("    失败：%s\n" % exc)
            rc = 1
    return rc


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------

def _enable_dpi_awareness():
    """让 Windows 按真实分辨率渲染，否则 125%/150% 缩放下界面会发虚、窗口尺寸也算错。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)   # Win8.1+
        except Exception:  # noqa: BLE001
            ctypes.windll.user32.SetProcessDPIAware()        # Win7
    except Exception:  # noqa: BLE001
        pass


try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
except ImportError:  # 无 GUI 环境（纯命令行机器）
    tk = None

try:
    import winsound
except ImportError:  # 非 Windows
    winsound = None

FONT = ("Microsoft YaHei UI", 9)
MONO = ("Consolas", 9)

COL_BG = "#1e1f22"
COL_WAVE = "#5b9bd5"
COL_WAVE_SEL = "#f0b429"
COL_GRID = "#33363b"
COL_TEXT = "#e6e6e6"
COL_CURSOR = "#e74c3c"


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root._app = self
        self.info: WavInfo | None = None
        self.an: Analysis | None = None
        self.segments = []
        self.undo_stack = []
        self.sel = []
        self.cursor = None
        self.view = (0, 1)
        self.drag = None
        self.out_dir = None
        self.project_path = None
        self.tmp_wav = os.path.join(tempfile.gettempdir(), "wavslicer_preview.wav")
        self._playing = False
        self._pan = None
        self._dirty = False

        root.title(APP_NAME)
        self._fit_geometry(root)
        root.minsize(900, 560)
        self._build_ui()
        self._bind_keys()

    # ---------------- 界面 ----------------
    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        bar = ttk.Frame(self.root, padding=(8, 6))
        bar.pack(side="top", fill="x")

        ttk.Button(bar, text="打开音频", command=self.open_file).pack(side="left", padx=2)
        ttk.Button(bar, text="打开工程", command=self.open_project).pack(side="left", padx=2)
        ttk.Button(bar, text="批量处理", command=self.batch).pack(side="left", padx=2)
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Button(bar, text="重新自动切分", command=self.auto_split).pack(side="left", padx=2)
        ttk.Button(bar, text="撤销", command=self.undo).pack(side="left", padx=2)
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Button(bar, text="导出全部", command=self.export_all).pack(side="left", padx=2)
        ttk.Button(bar, text="保存工程", command=self.save_proj).pack(side="left", padx=2)
        self.btn_folder = ttk.Button(bar, text="打开输出文件夹", command=self.open_folder)
        self.btn_folder.pack(side="left", padx=2)

        # 导出后要不要留 csv 和工程文件（默认不留，训练目录只要 wav）
        self.var_keep_meta = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="导出后保留工程文件", variable=self.var_keep_meta).pack(
            side="left", padx=(10, 2))

        # 参数区
        pf = ttk.LabelFrame(self.root, text="切分参数", padding=(8, 4))
        pf.pack(side="top", fill="x", padx=8, pady=(0, 4))

        self.var_thr = tk.DoubleVar(value=-40.0)
        self.var_auto_thr = tk.BooleanVar(value=True)
        self.var_min_sil = tk.IntVar(value=DEFAULTS["min_silence_ms"])
        self.var_min_len = tk.IntVar(value=DEFAULTS["min_length_ms"])
        self.var_max_len = tk.IntVar(value=DEFAULTS["max_length_ms"])
        self.var_pad = tk.IntVar(value=DEFAULTS["pad_ms"])

        # 参数区分两行，避免窄屏下最后一栏被裁掉
        row = ttk.Frame(pf)
        row.pack(side="top", fill="x")
        ttk.Checkbutton(row, text="静音阈值自动", variable=self.var_auto_thr,
                        command=self._on_auto_thr).pack(side="left", padx=(0, 4))
        self.lbl_thr = ttk.Label(row, text="-40.0 dB", width=9, font=MONO)
        self.lbl_thr.pack(side="left")
        self.scale_thr = ttk.Scale(row, from_=-80, to=0, variable=self.var_thr,
                                   orient="horizontal", length=170,
                                   command=self._on_thr_slide)
        self.scale_thr.pack(side="left", padx=4)
        self.lbl_stat = ttk.Label(row, text="", font=MONO, foreground="#2e7d32")
        self.lbl_stat.pack(side="left", padx=16)

        row2 = ttk.Frame(pf)
        row2.pack(side="top", fill="x", pady=(3, 0))

        def spin(parent, label, var, lo, hi, step):
            ttk.Label(parent, text=label).pack(side="left", padx=(0, 2))
            sp = ttk.Spinbox(parent, from_=lo, to=hi, increment=step,
                             textvariable=var, width=6, font=MONO)
            sp.pack(side="left", padx=(0, 4))
            ttk.Label(parent, text="ms").pack(side="left", padx=(0, 10))
            sp.bind("<Return>", lambda e: self.auto_split())
            sp.bind("<KP_Enter>", lambda e: self.auto_split())
            return sp

        spin(row2, "最短静音", self.var_min_sil, 30, 3000, 50)
        spin(row2, "最短句", self.var_min_len, 100, 8000, 100)
        spin(row2, "最长句", self.var_max_len, 1000, 60000, 500)
        spin(row2, "两边余量", self.var_pad, 0, 500, 10)
        ttk.Label(row2, text="（改完按回车生效）", foreground="#888").pack(side="left")

        # 主体：波形 + 右侧列表
        body = ttk.PanedWindow(self.root, orient="horizontal")
        body.pack(side="top", fill="both", expand=True, padx=8)

        left = ttk.Frame(body)
        body.add(left, weight=4)

        self.canvas = tk.Canvas(left, bg=COL_BG, highlightthickness=0, height=300)
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Double-Button-1>", self.on_double)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Shift-MouseWheel>", self.on_shift_wheel)
        self.canvas.bind("<Button-3>", self.on_pan_start)
        self.canvas.bind("<B3-Motion>", self.on_pan)
        self.canvas.bind("<ButtonRelease-3>", self.on_pan_end)

        # 先占住底部两条，canvas 最后 pack 吃掉剩余空间，否则窄屏下会被挤掉
        act = ttk.Frame(left)
        act.pack(side="bottom", fill="x", pady=(0, 6))
        ttk.Button(act, text="试听选中", command=self.play_sel).pack(side="left", padx=2)
        ttk.Button(act, text="试听全部", command=self.play_all).pack(side="left", padx=2)
        ttk.Button(act, text="停止", command=self.stop_play).pack(side="left", padx=2)
        ttk.Separator(act, orient="vertical").pack(side="left", fill="y", padx=6)
        ttk.Button(act, text="删除选中", command=self.delete_sel).pack(side="left", padx=2)
        ttk.Button(act, text="合并选中", command=self.merge_sel).pack(side="left", padx=2)
        ttk.Button(act, text="在光标处拆分", command=self.split_at_cursor).pack(side="left", padx=2)
        ttk.Separator(act, orient="vertical").pack(side="left", fill="y", padx=6)
        ttk.Label(act, text="剔除短于").pack(side="left", padx=(2, 2))
        self.var_prune = tk.IntVar(value=300)
        ttk.Spinbox(act, from_=0, to=5000, increment=50, textvariable=self.var_prune,
                    width=5, font=MONO).pack(side="left")
        ttk.Button(act, text="剔除", command=self.prune_short).pack(side="left", padx=(4, 2))

        nav = ttk.Frame(left)
        nav.pack(side="bottom", fill="x", pady=2)
        ttk.Button(nav, text="全览", command=self.zoom_all).pack(side="left", padx=2)
        ttk.Button(nav, text="放大", command=lambda: self.zoom(0.6)).pack(side="left", padx=2)
        ttk.Button(nav, text="缩小", command=lambda: self.zoom(1.7)).pack(side="left", padx=2)
        self.lbl_view = ttk.Label(nav, text="", font=MONO)
        self.lbl_view.pack(side="left", padx=12)

        self.canvas.pack(side="top", fill="both", expand=True)

        right = ttk.Frame(body)
        body.add(right, weight=1)
        ttk.Label(right, text="片段列表（Ctrl/Shift 可多选）").pack(anchor="w", padx=2)
        lf = ttk.Frame(right)
        lf.pack(side="top", fill="both", expand=True)
        self.listbox = tk.Listbox(lf, selectmode="extended", font=MONO,
                                  activestyle="none", exportselection=False)
        sb = ttk.Scrollbar(lf, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.listbox.bind("<<ListboxSelect>>", self.on_list_select)

        self.status = ttk.Label(self.root, text="就绪 —— 先「打开音频」", anchor="w",
                                relief="sunken", padding=(6, 3))
        self.status.pack(side="bottom", fill="x")

    def _bind_keys(self):
        # 只绑在波形和列表上，避免在输入框里敲空格/Delete 触发动作
        for w in (self.canvas, self.listbox):
            w.bind("<Delete>", lambda e: (self.delete_sel(), "break")[1])
            w.bind("<space>", lambda e: (self.play_sel(), "break")[1])
        self.root.bind("<Control-z>", lambda e: self.undo())

    @staticmethod
    def _fit_geometry(root):
        """窗口大小按屏幕来，别默认开到屏幕外面去。"""
        try:
            sw = root.winfo_screenwidth()
            sh = root.winfo_screenheight()
        except tk.TclError:
            sw, sh = 1280, 800
        w = min(1320, max(900, sw - 120))
        h = min(860, max(560, sh - 140))
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2 - 20)
        root.geometry("%dx%d+%d+%d" % (w, h, x, y))

    @staticmethod
    def open_file_for(root, path):
        app = getattr(root, "_app", None)
        if app is not None:
            app.load_audio(path)

    # ---------------- 小工具 ----------------
    def say(self, msg):
        self.status.configure(text=msg)
        self.root.update_idletasks()

    def _fmt(self, seconds: float) -> str:
        if seconds < 0:
            seconds = 0
        m, s = divmod(seconds, 60.0)
        h, m = divmod(int(m), 60)
        if h:
            return "%d:%02d:%05.2f" % (h, m, s)
        return "%02d:%05.2f" % (m, s)

    def _push_undo(self):
        self.undo_stack.append([list(s) for s in self.segments])
        if len(self.undo_stack) > 60:
            self.undo_stack.pop(0)
        self._dirty = True

    def undo(self):
        if not self.undo_stack:
            self.say("没有可撤销的操作")
            return
        self.segments = self.undo_stack.pop()
        self.sel = []
        self._dirty = True
        self.refresh_list()
        self.redraw()

    # ---------------- 打开 / 加载 ----------------
    def open_file(self, path=None):
        if path is None:
            path = filedialog.askopenfilename(
                title="选择 wav 音频", filetypes=[("WAV 音频", "*.wav"), ("所有文件", "*.*")])
        if not path:
            return
        self.load_audio(path)

    def load_audio(self, path):
        self.stop_play()
        self.say("正在分析 %s ..." % os.path.basename(path))
        try:
            an = analyze(path, progress=lambda p: self.root.update_idletasks())
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("打不开", "%s\n\n%s" % (path, exc))
            self.say("打开失败")
            return
        self.info = an.info
        self.an = an
        self.segments = []
        self.undo_stack = []
        self.sel = []
        self.cursor = 0
        self.project_path = None
        self.out_dir = segment_dir_for(self.info.path)
        self.zoom_all()
        self.root.title("%s — %s" % (APP_NAME, os.path.basename(self.info.path)))

        thr = auto_threshold(an.db)
        self.var_auto_thr.set(True)
        self.var_thr.set(round(thr, 1))
        self.lbl_thr.configure(text="%.1f dB" % thr)
        self.auto_split()

    def open_project(self):
        path = filedialog.askopenfilename(
            title="选择工程文件", filetypes=[("切句工程", "*" + PROJECT_SUFFIX), ("JSON", "*.json")])
        if not path:
            return
        try:
            src, segs, obj = load_project(path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("打不开工程", str(exc))
            return
        self.load_audio(src)
        self.segments = [[max(0, s), min(self.info.nframes, e)] for s, e in segs]
        self.segments = [s for s in self.segments if s[1] > s[0]]
        self.project_path = path
        self.out_dir = obj.get("out_dir") or self.out_dir
        p = obj.get("params") or {}
        if p.get("threshold_db") is not None:
            self.var_auto_thr.set(False)
            self.var_thr.set(float(p["threshold_db"]))
            self.lbl_thr.configure(text="%.1f dB" % float(p["threshold_db"]))
        for key, var in (("min_silence_ms", self.var_min_sil), ("min_length_ms", self.var_min_len),
                         ("max_length_ms", self.var_max_len), ("pad_ms", self.var_pad)):
            if p.get(key) is not None:
                try:
                    var.set(int(p[key]))
                except Exception:  # noqa: BLE001
                    pass
        self._dirty = False
        self.refresh_list()
        self.redraw()
        self.say("已载入工程：%d 段" % len(self.segments))

    # ---------------- 切分 ----------------
    def _params(self):
        return {
            "threshold_db": None if self.var_auto_thr.get() else float(self.var_thr.get()),
            "min_silence_ms": int(self.var_min_sil.get()),
            "min_length_ms": int(self.var_min_len.get()),
            "max_length_ms": int(self.var_max_len.get()),
            "pad_ms": int(self.var_pad.get()),
        }

    def auto_split(self):
        if not self.an:
            self.say("先打开一个 wav 文件")
            return
        self.stop_play()
        self._push_undo()
        p = self._params()
        self.segments = detect_segments(
            self.an, p["threshold_db"], p["min_silence_ms"],
            p["min_length_ms"], p["max_length_ms"], p["pad_ms"])
        self.sel = []
        self.refresh_list()
        self.redraw()
        self._update_stat()
        if self.segments:
            self.say("已自动切出 %d 句 —— 满意就「导出全部」，不满意就调参数或拖绿线改"
                     % len(self.segments))
        else:
            self.say("没检测到语音段 —— 试试把「静音阈值」调高一点")

    def _update_stat(self):
        if not self.info:
            return
        sr = float(self.info.framerate)
        total = sum(e - s for s, e in self.segments) / sr
        self.lbl_stat.configure(
            text="共 %d 句 ｜ 有效 %.1fs ｜ 原长 %.1fs" %
                 (len(self.segments), total, self.info.duration))

    def _on_auto_thr(self):
        if self.var_auto_thr.get() and self.an is not None:
            thr = auto_threshold(self.an.db)
            self.var_thr.set(round(thr, 1))
            self.lbl_thr.configure(text="%.1f dB" % thr)

    def _on_thr_slide(self, _val=None):
        v = self.var_thr.get()
        self.lbl_thr.configure(text="%.1f dB" % v)
        if self.var_auto_thr.get():
            self.var_auto_thr.set(False)
        self._redraw_mask()

    # ---------------- 绘制 ----------------
    def zoom_all(self):
        if not self.info:
            return
        self.view = (0, max(1, self.info.nframes))
        self.redraw()

    def zoom(self, factor, anchor_x=None):
        if not self.info:
            return
        a, b = self.view
        span = max(1, b - a)
        if anchor_x is None:
            center = (a + b) // 2
        else:
            w = max(1, self.canvas.winfo_width())
            center = int(a + (anchor_x / float(w)) * span)
        new_span = int(span * factor)
        new_span = max(int(self.info.framerate * 0.02), min(self.info.nframes, new_span))
        na = center - new_span // 2
        na = max(0, min(self.info.nframes - new_span, na))
        self.view = (na, na + new_span)
        self.redraw()

    def on_wheel(self, event):
        self.zoom(0.7 if event.delta > 0 else 1.4, event.x)

    def on_shift_wheel(self, event):
        a, b = self.view
        span = b - a
        shift = int(span * (0.15 if event.delta < 0 else -0.15))
        na = max(0, min(self.info.nframes - span, a + shift))
        self.view = (na, na + span)
        self.redraw()

    # ---- 右键拖动平移视图 ----
    def on_pan_start(self, event):
        if not self.info:
            return
        self._pan = {"x": event.x, "view": self.view}
        self.canvas.configure(cursor="fleur")

    def on_pan(self, event):
        if not self.info or not getattr(self, "_pan", None):
            return
        a, b = self._pan["view"]
        span = b - a
        width = max(1, self.canvas.winfo_width())
        # 鼠标往右拖 -> 视图往左移（跟手）
        delta = int((self._pan["x"] - event.x) / float(width) * span)
        na = max(0, min(self.info.nframes - span, a + delta))
        self.view = (na, na + span)
        self.redraw()

    def on_pan_end(self, _event):
        if getattr(self, "_pan", None):
            self._pan = None
            self.canvas.configure(cursor="")

    def _s2x(self, sample, width=None):
        if width is None:
            width = max(1, self.canvas.winfo_width())
        a, b = self.view
        return (sample - a) / float(max(1, b - a)) * width

    def _x2s(self, x):
        width = max(1, self.canvas.winfo_width())
        a, b = self.view
        return int(a + (x / float(width)) * (b - a))

    def redraw(self):
        c = self.canvas
        c.delete("all")
        w = c.winfo_width()
        h = c.winfo_height()
        if w < 10 or h < 10:
            return
        if not self.an or self.an.n_buckets == 0:
            c.create_text(w // 2, h // 2, text="打开一个 wav 文件开始",
                          fill="#77787c", font=FONT)
            return

        pad_top = 18
        mid = pad_top + (h - pad_top) / 2.0
        amp = (h - pad_top) / 2.0 - 6

        a, b = self.view
        c.create_line(0, mid, w, mid, fill=COL_GRID)
        self._draw_time_ruler(w, pad_top)

        env_min = self.an.env_min
        env_max = self.an.env_max
        nb = env_min.size
        bucket = self.an.bucket

        xs = np.arange(w, dtype=np.float64)
        t0 = a + (xs / w) * (b - a)
        bi = np.clip((t0 / bucket).astype(np.int64), 0, nb - 1)
        bi = np.maximum.accumulate(bi)          # reduceat 要求下标非递减
        lo = np.minimum.reduceat(env_min, bi)
        hi = np.maximum.reduceat(env_max, bi)

        y_hi = mid - np.clip(hi, -1, 1) * amp
        y_lo = mid - np.clip(lo, -1, 1) * amp
        coords = []
        for i in range(w):
            coords.append(xs[i])
            coords.append(y_hi[i])
        for i in range(w - 1, -1, -1):
            coords.append(xs[i])
            coords.append(y_lo[i])
        c.create_polygon(*coords, fill=COL_WAVE, outline="")

        # 选中片段高亮
        for k in self.sel:
            if 0 <= k < len(self.segments):
                s, e = self.segments[k]
                x1 = self._s2x(s, w)
                x2 = self._s2x(e, w)
                if x2 < 0 or x1 > w:
                    continue
                c.create_rectangle(max(-5, x1), pad_top, min(w + 5, x2), h,
                                   fill=COL_WAVE_SEL, stipple="gray25", outline="")

        # 分割线
        for k, (s, e) in enumerate(self.segments):
            x1 = self._s2x(s, w)
            if -2 <= x1 <= w + 2:
                col = "#ffffff" if k in self.sel else "#8fd18f"
                c.create_line(x1, pad_top, x1, h, fill=col)
        if self.segments:
            xr = self._s2x(self.segments[-1][1], w)
            if -2 <= xr <= w + 2:
                c.create_line(xr, pad_top, xr, h, fill="#8fd18f")

        # 游标
        if self.cursor is not None:
            xc = self._s2x(self.cursor, w)
            if -2 <= xc <= w + 2:
                c.create_line(xc, pad_top, xc, h, fill=COL_CURSOR, dash=(3, 2))

        self._update_view_label()

        if self.sel:
            k = self.sel[0]
            s, e = self.segments[k]
            c.create_text(10, 8, anchor="w", fill=COL_TEXT, font=MONO,
                          text="#%d %s → %s (%.2fs)" % (k + 1, self._fmt(s / float(self.info.framerate)),
                                                        self._fmt(e / float(self.info.framerate)),
                                                        (e - s) / float(self.info.framerate)))

    def _draw_time_ruler(self, w, pad_top):
        a, b = self.view
        sr = float(self.info.framerate)
        span = (b - a) / sr
        # 选一个「整」的刻度间隔
        target = span / 8.0
        steps = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600]
        step = steps[-1]
        for s in steps:
            if s >= target:
                step = s
                break
        t = math.ceil((a / sr) / step) * step
        while t * sr < b:
            x = self._s2x(int(t * sr), w)
            if 0 <= x <= w:
                self.canvas.create_line(x, 0, x, pad_top - 6, fill="#4a4d52")
                self.canvas.create_text(x + 2, 2, anchor="nw", text=self._fmt(t),
                                        fill="#77787c", font=("Consolas", 7))
            t += step

    def _redraw_mask(self):
        # 阈值变化时只影响参数显示，波形本身不变，简单重绘即可
        self.redraw()

    def _update_view_label(self):
        sr = float(self.info.framerate) if self.info else 1
        a, b = self.view
        self.lbl_view.configure(text="视图 %s → %s" % (self._fmt(a / sr), self._fmt(b / sr)))

    # ---------------- 列表 ----------------
    def refresh_list(self):
        self.listbox.delete(0, "end")
        sr = float(self.info.framerate) if self.info else 1
        for i, (s, e) in enumerate(self.segments, 1):
            self.listbox.insert("end", "%4d  %s → %s  %5.2fs" %
                                (i, self._fmt(s / sr), self._fmt(e / sr), (e - s) / sr))
        self._update_stat()

    def on_list_select(self, _e=None):
        self.sel = list(self.listbox.curselection())
        self.redraw()

    def _sync_listbox(self):
        self.listbox.selection_clear(0, "end")
        for k in self.sel:
            if 0 <= k < self.listbox.size():
                self.listbox.selection_set(k)
        if self.sel:
            self.listbox.see(self.sel[0])

    # ---------------- 鼠标交互 ----------------
    def _hit_boundary(self, x, tol=5):
        w = max(1, self.canvas.winfo_width())
        best = None
        for k, (s, e) in enumerate(self.segments):
            for side, val in (("start", s), ("end", e)):
                xx = self._s2x(val, w)
                if abs(xx - x) <= tol:
                    if best is None or abs(xx - x) < best[0]:
                        best = (abs(xx - x), k, side)
        return None if best is None else (best[1], best[2])

    def on_click(self, event):
        if not self.info:
            return
        hit = self._hit_boundary(event.x)
        if hit:
            k, side = hit
            self._push_undo()
            linked_prev = k > 0 and self.segments[k][0] == self.segments[k - 1][1]
            linked_next = k + 1 < len(self.segments) and self.segments[k][1] == self.segments[k + 1][0]
            self.drag = {"k": k, "side": side, "linked_prev": linked_prev,
                         "linked_next": linked_next}
            self.sel = [k]
            self._sync_listbox()
            self.redraw()
            return

        s = self._x2s(event.x)
        self.cursor = max(0, min(self.info.nframes, s))
        # 选中光标所在片段
        idx = None
        for k, (a, b) in enumerate(self.segments):
            if a <= self.cursor <= b:
                idx = k
                break
        self.sel = [idx] if idx is not None else []
        self._sync_listbox()
        self.redraw()

    def on_drag(self, event):
        if not self.drag or not self.info:
            return
        k = self.drag["k"]
        side = self.drag["side"]
        s, e = self.segments[k]
        gap = int(self.info.framerate * 0.02)
        new = max(0, min(self.info.nframes, self._x2s(event.x)))

        if side == "start":
            lo = 0
            if self.drag["linked_prev"] and k > 0:
                lo = self.segments[k - 1][0] + gap
            hi_bound = e - gap
            new = max(lo, min(hi_bound, new))
            if new >= hi_bound or new < lo:
                return
            self.segments[k][0] = new
            if self.drag["linked_prev"] and k > 0:
                self.segments[k - 1][1] = new
        else:
            hi_bound = self.info.nframes
            if self.drag["linked_next"] and k + 1 < len(self.segments):
                hi_bound = self.segments[k + 1][1] - gap
            lo_bound = s + gap
            new = max(lo_bound, min(hi_bound, new))
            if new <= lo_bound or new > hi_bound:
                return
            self.segments[k][1] = new
            if self.drag["linked_next"] and k + 1 < len(self.segments):
                self.segments[k + 1][0] = new
        self.redraw()

    def on_release(self, _event):
        if self.drag:
            self.drag = None
            self.refresh_list()
            self.redraw()
            self._dirty = True

    def on_double(self, event):
        if not self.info:
            return
        s = max(0, min(self.info.nframes, self._x2s(event.x)))
        self.cursor = s
        # 播放光标所在片段，否则从光标播到文件尾
        for a, b in self.segments:
            if a <= s <= b:
                self.play_range(a, b)
                self.redraw()
                return
        self.play_range(s, self.info.nframes)
        self.redraw()

    # ---------------- 编辑 ----------------
    def delete_sel(self):
        if not self.info or not self.sel:
            self.say("先选中要删的片段")
            return
        self._push_undo()
        for k in sorted(set(self.sel), reverse=True):
            if 0 <= k < len(self.segments):
                del self.segments[k]
        self.sel = []
        self.refresh_list()
        self.redraw()

    def merge_sel(self):
        if not self.info or not self.segments:
            return
        if not self.sel:
            self.say("先用列表或波形选中片段（可多选）")
            return
        idx = sorted(set(self.sel))
        if len(idx) == 1:
            if idx[0] + 1 >= len(self.segments):
                self.say("已经是最后一段了，没法往后合并")
                return
            idx = [idx[0], idx[0] + 1]
        self._push_undo()
        a = min(self.segments[k][0] for k in idx)
        b = max(self.segments[k][1] for k in idx)
        first = idx[0]
        self.segments[first] = [a, b]
        for k in sorted(idx[1:], reverse=True):
            del self.segments[k]
        self.sel = [first]
        self.refresh_list()
        self._sync_listbox()
        self.redraw()

    def split_at_cursor(self):
        if not self.info:
            return
        if self.cursor is None:
            self.say("先在波形上点一下确定拆分位置")
            return
        target = None
        for k in self.sel:
            if 0 <= k < len(self.segments):
                a, b = self.segments[k]
                if a < self.cursor < b:
                    target = k
                    break
        if target is None:
            for k, (a, b) in enumerate(self.segments):
                if a < self.cursor < b:
                    target = k
                    break
        if target is None:
            self.say("光标不在任何片段内部")
            return
        gap = int(self.info.framerate * 0.02)
        a, b = self.segments[target]
        if self.cursor - a < gap or b - self.cursor < gap:
            self.say("离边界太近，拆不出有效片段")
            return
        self._push_undo()
        self.segments[target] = [a, self.cursor]
        self.segments.insert(target + 1, [self.cursor, b])
        self.sel = [target, target + 1]
        self.refresh_list()
        self._sync_listbox()
        self.redraw()

    def prune_short(self):
        if not self.info or not self.segments:
            return
        ms = int(self.var_prune.get())
        limit = int(self.info.framerate * ms / 1000.0)
        keep = [s for s in self.segments if s[1] - s[0] >= limit]
        if len(keep) == len(self.segments):
            self.say("没有短于 %d ms 的片段" % ms)
            return
        self._push_undo()
        removed = len(self.segments) - len(keep)
        self.segments = keep
        self.sel = []
        self.refresh_list()
        self.redraw()
        self.say("剔除了 %d 个过短片段" % removed)

    # ---------------- 播放 ----------------
    def play_range(self, a, b):
        if winsound is None:
            self.say("当前系统不支持试听（只有 Windows 能用 winsound）")
            return
        if not self.info or b <= a:
            return
        self.stop_play()
        try:
            write_slice(self.info, a, b, self.tmp_wav)
            winsound.PlaySound(self.tmp_wav, winsound.SND_FILENAME | winsound.SND_ASYNC)
            self._playing = True
            self.say("试听 %s → %s" % (self._fmt(a / float(self.info.framerate)),
                                      self._fmt(b / float(self.info.framerate))))
        except Exception as exc:  # noqa: BLE001
            self.say("试听失败：%s" % exc)

    def play_sel(self):
        if not self.info:
            return
        if not self.sel:
            self.say("先选一段再试听")
            return
        k = self.sel[0]
        a, b = self.segments[k]
        self.play_range(a, b)

    def play_all(self):
        if not self.info:
            return
        self.play_range(0, self.info.nframes)

    def stop_play(self):
        if winsound is not None and self._playing:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:  # noqa: BLE001
                pass
        self._playing = False

    # ---------------- 导出 ----------------
    def export_all(self):
        if not self.info or not self.segments:
            self.say("没有可导出的片段")
            return
        self.stop_play()
        out_dir = self.out_dir or segment_dir_for(self.info.path)
        keep_meta = bool(self.var_keep_meta.get())
        self.say("正在导出 %d 段到 %s ..." % (len(self.segments), out_dir))
        try:
            if keep_meta:
                export_segments(self.info, self.segments, out_dir, write_csv=True)
                self.project_path = save_project(self.info, self.segments, out_dir, self._params())
                extra = "工程文件和 segments.csv 已保留"
            else:
                # 训练目录只要 wav：不写 csv，写完顺手清掉旧工程文件
                export_segments(self.info, self.segments, out_dir, write_csv=False)
                removed = clean_meta_files(out_dir)
                self.project_path = None
                extra = "已清理 %d 个辅助文件" % len(removed) if removed else "未产生辅助文件"
            self.out_dir = out_dir
            self._dirty = False
            self.say("导出完成：%d 段 → %s（%s）" % (len(self.segments), out_dir, extra))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("导出失败", str(exc))
            self.say("导出失败")
            return
        messagebox.showinfo("完成", "%d 段已导出到：\n%s\n\n%s" %
                            (len(self.segments), out_dir, extra))

    def save_proj(self):
        if not self.info:
            return
        out_dir = self.out_dir or segment_dir_for(self.info.path)
        try:
            self.project_path = save_project(self.info, self.segments, out_dir, self._params())
            self.out_dir = out_dir
            self._dirty = False
            self.say("工程已保存：%s" % self.project_path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("保存失败", str(exc))

    def open_folder(self):
        d = self.out_dir
        if not d or not os.path.isdir(d):
            self.say("还没有输出目录")
            return
        try:
            os.startfile(d)  # noqa: S606
        except Exception as exc:  # noqa: BLE001
            self.say("打不开文件夹：%s" % exc)

    # ---------------- 批量 ----------------
    def batch(self):
        if not self.info:
            messagebox.showinfo("提示", "先打开任意一个 wav（用它的参数），再点批量处理")
            return
        paths = filedialog.askopenfilenames(
            title="选择要批量处理的 wav（可多选）",
            filetypes=[("WAV 音频", "*.wav"), ("所有文件", "*.*")])
        if not paths:
            return
        out_root = filedialog.askdirectory(title="选择输出根目录（每首歌一个子文件夹）")
        if not out_root:
            return
        p = self._params()
        keep_meta = bool(self.var_keep_meta.get())
        ok, fail = 0, []
        for i, f in enumerate(paths, 1):
            self.say("批量处理 %d/%d：%s" % (i, len(paths), os.path.basename(f)))
            self.root.update()
            try:
                an = analyze(f)
                segs = detect_segments(an, p["threshold_db"], p["min_silence_ms"],
                                       p["min_length_ms"], p["max_length_ms"], p["pad_ms"])
                if not segs:
                    fail.append((f, "没检测到语音"))
                    continue
                out_dir = segment_dir_for(f, out_root)
                if keep_meta:
                    export_segments(an.info, segs, out_dir, write_csv=True)
                    save_project(an.info, segs, out_dir, p)
                else:
                    export_segments(an.info, segs, out_dir, write_csv=False)
                    clean_meta_files(out_dir)
                ok += 1
            except Exception as exc:  # noqa: BLE001
                fail.append((f, str(exc)))
        self.say("批量完成：成功 %d 个，失败 %d 个" % (ok, len(fail)))
        msg = "成功 %d 个，输出在：\n%s" % (ok, out_root)
        if fail:
            msg += "\n\n失败：\n" + "\n".join("%s → %s" % (os.path.basename(f), e) for f, e in fail[:10])
        messagebox.showinfo("批量处理", msg)


def launch_gui(initial_file=None):
    """打开图形界面。"""
    if tk is None:
        sys.stderr.write("当前 Python 没有 tkinter，只能用命令行模式（--auto）。\n")
        return

    _enable_dpi_awareness()
    root = tk.Tk()
    App(root)

    def on_close():
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    if initial_file:
        root.after(120, lambda: App.open_file_for(root, initial_file))
    root.mainloop()


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------

def build_parser():
    ap = argparse.ArgumentParser(
        prog="wav_slicer.py",
        description="长音频自动切句 + 可视化编辑（AI 音色训练数据准备）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="不带 --auto 就是打开图形界面。")
    ap.add_argument("file", nargs="?", help="可选：启动时直接打开的 wav")
    ap.add_argument("--auto", nargs="+", metavar="PATH",
                    help="命令行自动切分：一个或多个 wav 文件 / 目录")
    ap.add_argument("-o", "--out", help="输出根目录（默认与源文件同级）")
    ap.add_argument("--threshold-db", type=float, default=None, help="静音阈值 dB（默认自动估计）")
    ap.add_argument("--min-silence-ms", type=float, default=DEFAULTS["min_silence_ms"])
    ap.add_argument("--min-length-ms", type=float, default=DEFAULTS["min_length_ms"])
    ap.add_argument("--max-length-ms", type=float, default=DEFAULTS["max_length_ms"])
    ap.add_argument("--pad-ms", type=float, default=DEFAULTS["pad_ms"])
    ap.add_argument("--keep-meta", action="store_true",
                    help="保留 segments.csv 和工程文件（默认导出后清理，只留 wav）")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.auto:
        return run_cli(args)
    launch_gui(args.file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
