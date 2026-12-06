# -*- coding: utf-8 -*-
"""生成测试用 wav：模拟「说话 - 停顿 - 说话」的长音频。仅用于自测。"""
import math
import os
import struct
import sys
import wave


def make_speechlike(duration_s=45.0, sr=44100, channels=1, sampwidth=2, seed=7, out="test_speech.wav"):
    import random
    rnd = random.Random(seed)
    n = int(duration_s * sr)
    buf = [0.0] * n

    t = 0.6
    while t < duration_s - 1.0:
        # 一句话：几个字，中间有短促的弱间隙
        sentence = rnd.uniform(1.2, 3.4)
        end = min(duration_s - 0.4, t + sentence)
        pos = t
        while pos < end:
            ch = rnd.uniform(0.12, 0.26)          # 一个字
            f0 = rnd.uniform(110, 260)            # 基频
            for k in range(int(ch * sr)):
                idx = int(pos * sr) + k
                if idx >= n:
                    break
                tt = k / sr
                env = math.sin(math.pi * (k / (ch * sr))) ** 0.8
                v = 0.0
                for h in range(1, 6):
                    v += math.sin(2 * math.pi * f0 * h * tt + h) / h
                v *= env * 0.35 + 0.05 * (rnd.random() - 0.5)
                buf[idx] += v * 0.5
            pos += ch
            # 字与字之间偶尔有 40~90ms 的小缝（不该被当成句子边界）
            if rnd.random() < 0.25:
                pos += rnd.uniform(0.04, 0.09)
        # 句间停顿
        t = end + rnd.uniform(0.55, 1.4)

    peak = max(1e-6, max(abs(v) for v in buf))
    scale = 0.75 / peak
    frames = bytearray()
    for v in buf:
        v = max(-1.0, min(1.0, v * scale))
        if sampwidth == 2:
            frames += struct.pack("<h", int(v * 32767))
        elif sampwidth == 3:
            iv = int(v * 8388607)
            frames += struct.pack("<i", iv)[:3]
        elif sampwidth == 1:
            frames += bytes([int(v * 127 + 128)])
        else:
            frames += struct.pack("<i", int(v * 2147483647))
        if channels == 2:
            frames += frames[-sampwidth:]  # 右声道复制左声道

    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(sr)
        w.writeframes(bytes(frames))
    return out


if __name__ == "__main__":
    outdir = sys.argv[1] if len(sys.argv) > 1 else "_tmp/src"
    os.makedirs(outdir, exist_ok=True)
    cases = [
        ("test_44k_16bit_mono.wav", dict(sr=44100, channels=1, sampwidth=2)),
        ("test_48k_24bit_stereo.wav", dict(sr=48000, channels=2, sampwidth=3)),
        ("test_16k_16bit_mono.wav", dict(sr=16000, channels=1, sampwidth=2)),
        ("test_22k_8bit_mono.wav", dict(sr=22050, channels=1, sampwidth=1)),
    ]
    for name, kw in cases:
        p = os.path.join(outdir, name)
        make_speechlike(out=p, **kw)
        print("wrote", p, os.path.getsize(p))

