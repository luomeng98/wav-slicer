# -*- coding: utf-8 -*-
"""性能测试：10 分钟 44.1k 立体声，看分析与切分耗时。"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import wav_slicer as W
from _selftest_gen import make_speechlike

p = "_tmp/perf/long10min.wav"
os.makedirs("_tmp/perf", exist_ok=True)
if not os.path.isfile(p):
    t0 = time.time()
    make_speechlike(duration_s=600.0, sr=44100, channels=2, sampwidth=2, out=p)
    print("生成耗时 %.1fs, 大小 %.1f MB" % (time.time() - t0, os.path.getsize(p) / 1e6))

t0 = time.time()
an = W.analyze(p)
t1 = time.time()
print("analyze: %.2fs  (桶数 %d)" % (t1 - t0, an.n_buckets))

t0 = time.time()
segs = W.detect_segments(an)
t1 = time.time()
sr = an.info.framerate
print("detect_segments: %.3fs -> %d 段" % (t1 - t0, len(segs)))
durs = [(e - s) / sr for s, e in segs]
print("句长 %.2f ~ %.2fs, 总有效 %.1fs / %.1fs" % (min(durs), max(durs),
                                                 sum(durs), an.info.duration))

t0 = time.time()
W.export_segments(an.info, segs, "_tmp/perf/out")
print("export %d 段: %.2fs" % (len(segs), time.time() - t0))


