# -*- coding: utf-8 -*-
"""边界情况自测。"""
import json
import os
import struct
import sys
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import wav_slicer as W  # noqa

TMP = "_tmp/edge"
FAIL = []


def ok(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


def write_raw(path, samples, sr=16000, ch=1, sw=2):
    """samples: float32 [-1,1] mono list/np"""
    a = np.asarray(samples, dtype=np.float32)
    if sw == 2:
        data = (np.clip(a, -1, 1) * 32767).astype("<i2").tobytes()
    elif sw == 4:
        data = (np.clip(a, -1, 1) * 2147483647).astype("<i4").tobytes()
    elif sw == 3:
        iv = (np.clip(a, -1, 1) * 8388607).astype("<i4")
        b = iv.tobytes()
        b = np.frombuffer(b, dtype=np.uint8).reshape(-1, 4)[:, :3].tobytes()
        data = b
    a2 = data
    if ch == 2:
        arr = np.frombuffer(data, dtype=np.uint8)
        a2 = data * 2  # 粗略复制，仅用于通道数测试
    with wave.open(path, "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(sw)
        w.setframerate(sr)
        w.writeframes(a2)


def main():
    os.makedirs(TMP, exist_ok=True)
    sr = 16000

    # 1) 全静音
    print("[1] 全静音文件")
    p = os.path.join(TMP, "silence.wav")
    write_raw(p, np.zeros(sr * 5, np.float32), sr=sr)
    an = W.analyze(p)
    segs = W.detect_segments(an)
    ok(len(segs) == 0, "全静音不产出片段 (得到 %d 段)" % len(segs))

    # 2) 极短文件（0.3s 人声）
    print("[2] 极短文件")
    p = os.path.join(TMP, "tiny.wav")
    t = np.arange(int(sr * 0.3)) / sr
    write_raw(p, (np.sin(2 * np.pi * 200 * t) * 0.4), sr=sr)
    an = W.analyze(p)
    segs = W.detect_segments(an)
    ok(len(segs) == 1, "极短文件出 1 段 (得到 %d)" % len(segs))
    if segs:
        ok(segs[0][1] <= an.info.nframes, "片段不越界")

    # 3) 完全无停顿的长音频 -> 必须按最长句强制切开
    print("[3] 无停顿连续 30s 人声")
    p = os.path.join(TMP, "nosilence.wav")
    t = np.arange(sr * 30) / sr
    sig = (np.sin(2 * np.pi * 180 * t) * 0.35 +
           np.sin(2 * np.pi * 360 * t) * 0.15).astype(np.float32)
    write_raw(p, sig, sr=sr)
    an = W.analyze(p)
    segs = W.detect_segments(an, max_length_ms=8000, min_length_ms=500)
    durs = [(e - s) / sr for s, e in segs]
    ok(len(segs) >= 3, "被切成多段 (%d 段)" % len(segs))
    ok(max(durs) <= 8.2, "最长段 <= 8s (实际 %.2fs)" % max(durs))
    ok(sum(durs) > 28.0, "覆盖大部分音频 (%.1fs)" % sum(durs))

    # 4) 32bit wav
    print("[4] 32bit wav")
    p = os.path.join(TMP, "s32.wav")
    write_raw(p, sig[: sr * 3], sr=sr, sw=4)
    an = W.analyze(p)
    segs = W.detect_segments(an)
    ok(len(segs) >= 1, "32bit 能读能切 (%d 段)" % len(segs))
    out = os.path.join(TMP, "s32_out")
    W.export_segments(an.info, segs, out)
    first_wav = sorted(f for f in os.listdir(out) if f.lower().endswith(".wav"))[0]
    with wave.open(os.path.join(out, first_wav), "rb") as w:
        ok(w.getsampwidth() == 4, "输出保持 32bit")

    # 5) 工程保存 / 载入往返
    print("[5] 工程往返")
    segs0 = [[1000, 5000], [6000, 12000], [13000, 20000]]
    proj = W.save_project(an.info, segs0, out, {"threshold_db": -30.0, "pad_ms": 60})
    src2, segs1, obj = W.load_project(proj)
    ok(os.path.normcase(src2) == os.path.normcase(an.info.path), "工程指向同一源文件")
    ok(segs1 == segs0, "片段完全还原")

    # 6) 切点落在静音中 + 短段合并
    print("[6] 参数敏感性")
    p = os.path.join(TMP, "thr.wav")
    t = np.arange(sr * 6) / sr
    s = np.zeros_like(t)
    m1 = (t > 0.5) & (t < 2.0)
    m2 = (t > 3.0) & (t < 4.5)
    s[m1 | m2] = np.sin(2 * np.pi * 200 * t[m1 | m2]) * 0.4
    write_raw(p, s, sr=sr)
    an = W.analyze(p)
    a_thr = W.auto_threshold(an.db)
    segs = W.detect_segments(an, threshold_db=a_thr)
    ok(len(segs) == 2, "阈值区分出 2 段 (得到 %d, thr=%.1f)" % (len(segs), a_thr))
    if len(segs) == 2:
        mid1 = (segs[0][0] + segs[0][1]) / 2 / sr
        ok(0.5 < mid1 < 2.0, "第 1 段中心在人声区 (%.2fs)" % mid1)

    # 7) 空文件 / 非 wav
    print("[7] 异常输入")
    p = os.path.join(TMP, "empty.wav")
    with wave.open(p, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(b"")
    an = W.analyze(p)
    ok(W.detect_segments(an) == [], "空文件返回空片段")

    print()
    if FAIL:
        print("失败 %d 项" % len(FAIL))
        return 1
    print("边界测试全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())


