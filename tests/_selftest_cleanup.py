# -*- coding: utf-8 -*-
"""验证导出后的遗留文件处理（默认清理 / 勾选保留）。"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import wav_slicer as W

FAIL = []


def ok(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


def names(d):
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def main():
    src = os.path.join("_tmp", "src", "test_44k_16bit_mono.wav")
    an = W.analyze(src)
    segs = W.detect_segments(an)
    print("源文件 %s -> %d 段" % (os.path.basename(src), len(segs)))

    # 1) 默认：不写 csv、不留 json
    print("[1] 导出默认只留 wav")
    d1 = os.path.join("_tmp", "exp_clean")
    shutil.rmtree(d1, ignore_errors=True)
    W.export_segments(an.info, segs, d1, write_csv=False)
    n = names(d1)
    wavs = [x for x in n if x.lower().endswith(".wav")]
    others = [x for x in n if not x.lower().endswith(".wav")]
    ok(len(wavs) == len(segs), "wav 数量正确 (%d)" % len(wavs))
    ok(others == [], "没有多余文件 (多余: %s)" % others)

    # 2) clean_meta_files 能把旧 csv / json 清掉
    print("[2] 清理旧的辅助文件")
    W.export_segments(an.info, segs, d1, write_csv=True)          # 故意写 csv
    W.save_project(an.info, segs, d1, {})                          # 故意写 json
    before = names(d1)
    ok(any(x == "segments.csv" for x in before), "确实写入了 segments.csv")
    ok(any(x.endswith(W.PROJECT_SUFFIX) for x in before), "确实写入了工程文件")
    removed = W.clean_meta_files(d1)
    after = names(d1)
    ok(len(removed) == 2, "清理掉 2 个文件 (实际 %d: %s)" % (len(removed), removed))
    ok(after == sorted([x for x in before if x.lower().endswith(".wav")]),
       "清理后只剩 wav")
    ok(all(x.lower().endswith(".wav") for x in after), "没有残留非 wav")

    # 3) 清理不碰 wav
    print("[3] 清理不能误删 wav")
    cnt_before = len([x for x in after if x.lower().endswith(".wav")])
    W.clean_meta_files(d1)
    cnt_after = len([x for x in names(d1) if x.lower().endswith(".wav")])
    ok(cnt_before == cnt_after, "重复清理 wav 数量不变 (%d)" % cnt_after)

    # 4) 保留模式：csv + json 都在
    print("[4] 勾选保留时两个文件都在")
    d2 = os.path.join("_tmp", "exp_keep")
    shutil.rmtree(d2, ignore_errors=True)
    W.export_segments(an.info, segs, d2, write_csv=True)
    W.save_project(an.info, segs, d2, {"pad_ms": 60})
    n2 = names(d2)
    ok("segments.csv" in n2, "有 segments.csv")
    ok(any(x.endswith(W.PROJECT_SUFFIX) for x in n2), "有工程文件")
    ok(len([x for x in n2 if x.lower().endswith(".wav")]) == len(segs), "wav 齐全")

    # 5) 清理空目录 / 不存在目录不报错
    print("[5] 边界：不存在的目录")
    removed = W.clean_meta_files(os.path.join("_tmp", "no_such_dir"))
    ok(removed == [], "不存在的目录返回空列表且不报错")

    # 6) clean_meta_files 不删子目录
    print("[6] 不误删子目录")
    sub = os.path.join(d2, "subdir")
    os.makedirs(sub, exist_ok=True)
    W.clean_meta_files(d2)
    ok(os.path.isdir(sub), "子目录还在")
    ok("segments.csv" not in names(d2), "csv 被清掉")

    print()
    if FAIL:
        print("失败 %d 项" % len(FAIL))
        return 1
    print("遗留文件处理测试全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
