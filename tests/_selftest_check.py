# -*- coding: utf-8 -*-
"""自测：检查切片是否保持原采样规格、边界是否干净。"""
import os
import sys
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from wav_slicer import analyze, detect_segments, export_segments, save_project, decode_mono  # noqa


def params_of(p):
    with wave.open(p, "rb") as w:
        return (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())


def edge_silence_ms(path, thr_db, win_ms=10):
    """切片头尾各有几毫秒低于阈值的静音。"""
    with wave.open(path, "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    x = decode_mono(raw, ch, sw)
    win = max(1, int(sr * win_ms / 1000))
    nb = x.size // win
    if nb == 0:
        return 0.0, 0.0
    y = x[: nb * win].reshape(nb, win)
    db = 10 * np.log10((y ** 2).mean(axis=1) + 1e-13)

    head = 0
    for v in db:
        if v > thr_db:
            break
        head += 1
    tail = 0
    for v in db[::-1]:
        if v > thr_db:
            break
        tail += 1
    return head * win_ms, tail * win_ms


def main():
    src_dir = "_tmp/src"
    out_root = "_tmp/out"
    problems = []

    for fn in sorted(os.listdir(src_dir)):
        if not fn.lower().endswith(".wav"):
            continue
        src = os.path.join(src_dir, fn)
        an = analyze(src)
        segs = detect_segments(an)
        thr = an.db
        out_dir = os.path.join(out_root, os.path.splitext(fn)[0])
        written = export_segments(an.info, segs, out_dir)

        sp = params_of(src)
        bad_spec = 0
        durs = []
        heads, tails = [], []
        auto_thr = np.percentile(thr, 5) + 0.35 * (np.percentile(thr, 97) - np.percentile(thr, 5))

        for name, s, e in written:
            p = os.path.join(out_dir, name)
            cp = params_of(p)
            if cp[0] != sp[0] or cp[1] != sp[1] or cp[2] != sp[2]:
                bad_spec += 1
            durs.append(cp[3] / float(cp[2]))
            h, t = edge_silence_ms(p, auto_thr)
            heads.append(h)
            tails.append(t)

        total = sum(e - s for s, e in segs) / float(an.info.framerate)
        print("=" * 70)
        print("%s  %dch/%dbit/%dHz  %.1fs" % (fn, sp[0], sp[1] * 8, sp[2], sp[3] / float(sp[2])))
        print("  切出 %d 段, 有效 %.1fs / 总 %.1fs (%.0f%%), 句长 %.2f~%.2fs" %
              (len(written), total, an.info.duration, 100 * total / an.info.duration,
               min(durs), max(durs)))
        print("  规格不一致的切片数: %d" % bad_spec)
        print("  头静音 中位 %.0fms 最大 %.0fms  |  尾静音 中位 %.0fms 最大 %.0fms" %
              (np.median(heads), max(heads), np.median(tails), max(tails)))
        if bad_spec:
            problems.append("%s: 规格不一致 %d 个" % (fn, bad_spec))
        if min(durs) < 0.3:
            problems.append("%s: 有过短切片 %.2fs" % (fn, min(durs)))
        if max(durs) > 10.5:
            problems.append("%s: 超长切片 %.2fs" % (fn, max(durs)))
        if max(heads) > 400 or max(tails) > 400:
            problems.append("%s: 边缘静音过多 head=%.0f tail=%.0f" % (fn, max(heads), max(tails)))

    print("=" * 70)
    if problems:
        print("发现问题:")
        for p in problems:
            print("  -", p)
        return 1
    print("所有检查通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())


