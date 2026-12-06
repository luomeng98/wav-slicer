# -*- coding: utf-8 -*-
"""GUI 冒烟测试：真实建窗口（不 mainloop），驱动加载/编辑/导出/工程往返。"""
import os
import sys
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import tkinter as tk

import wav_slicer as W

FAIL = []


def ok(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


def main():
    # 屏蔽会阻塞的弹窗
    class _MB:
        @staticmethod
        def showinfo(*a, **k):
            return "ok"

        @staticmethod
        def showerror(*a, **k):
            print("  [showerror]", a)
            return "ok"

        @staticmethod
        def showwarning(*a, **k):
            return "ok"

    W.messagebox = _MB

    root = tk.Tk()
    app = W.App(root)
    root.update()

    src = os.path.join("_tmp/src", "test_44k_16bit_mono.wav")
    app.load_audio(src)
    root.update()
    ok(app.info is not None, "load_audio 成功")
    ok(len(app.segments) > 5, "自动切出 %d 段" % len(app.segments))
    n0 = len(app.segments)

    # 画布已渲染（有图元）
    root.update()
    ok(len(app.canvas.find_all()) > 0, "波形已绘制 (%d 个图元)" % len(app.canvas.find_all()))

    # 拖边界：把第 2 段的 start 往右拖 60px
    app.sel = [1]
    s_before = app.segments[1][0]
    x = app._s2x(s_before)
    class E: pass
    e = E(); e.x = x
    app.on_click(e)
    ok(app.drag is not None and app.drag["k"] == 1, "点中边界进入拖拽模式")
    e.x = x + 60
    app.on_drag(e)
    app.on_release(e)
    root.update()
    ok(app.segments[1][0] != s_before, "边界被拖动 (%d → %d)" % (s_before, app.segments[1][0]))

    # 撤销
    app.undo()
    root.update()
    ok(app.segments[1][0] == s_before, "撤销恢复边界")

    # 拆分
    k = 2
    a, b = app.segments[k]
    app.cursor = (a + b) // 2
    app.sel = [k]
    before = len(app.segments)
    app.split_at_cursor()
    root.update()
    ok(len(app.segments) == before + 1, "拆分后多一段 (%d)" % len(app.segments))

    # 合并
    app.sel = [k, k + 1]
    app.merge_sel()
    root.update()
    ok(len(app.segments) == before, "合并后恢复段数 (%d)" % len(app.segments))
    ok(app.segments[k] == [a, b], "合并后边界回到原值")

    # 删除
    app.sel = [0]
    app.delete_sel()
    root.update()
    ok(len(app.segments) == n0 - 1, "删除一段 (%d)" % len(app.segments))

    # 剔除短段
    app.var_prune.set(100000)   # 强制全部过短
    app.prune_short()
    root.update()
    ok(len(app.segments) == 0, "剔除全部过短片段")

    # 重新自动切分 -> 恢复
    app.auto_split()
    root.update()
    ok(len(app.segments) > 5, "重新自动切分恢复 (%d 段)" % len(app.segments))

    # 缩放
    span0 = app.view[1] - app.view[0]
    app.zoom(0.5)
    root.update()
    ok(app.view[1] - app.view[0] < span0, "放大缩小视图")
    app.zoom_all()
    root.update()

    # 导出：默认模式（不勾选保留）——只该剩 wav
    out = os.path.join("_tmp/edge", "gui_out")
    app.out_dir = out
    app.var_keep_meta.set(False)
    app.export_all()
    root.update()
    entries = os.listdir(out) if os.path.isdir(out) else []
    wavs = [f for f in entries if f.lower().endswith(".wav")]
    others = [f for f in entries if not f.lower().endswith(".wav")]
    ok(len(wavs) == len(app.segments), "导出 %d 个 wav (期望 %d)" % (len(wavs), len(app.segments)))
    ok(others == [], "默认导出后没有遗留辅助文件 (实际: %s)" % others)

    # 再导出一次，勾选保留 -> csv 和工程文件都在
    app.var_keep_meta.set(True)
    app.export_all()
    root.update()
    entries = os.listdir(out)
    ok("segments.csv" in entries, "勾选保留后有 segments.csv")
    proj = [f for f in entries if f.endswith(W.PROJECT_SUFFIX)]
    ok(len(proj) == 1, "勾选保留后有工程文件")

    # 工程往返
    segs_before = [list(s) for s in app.segments]
    proj_path = os.path.join(out, proj[0])
    src2, segs2, obj = W.load_project(proj_path)
    ok(segs2 == segs_before, "工程里片段与界面一致")

    # 载入工程到界面
    app.segments = []
    app.load_audio(src2)
    root.update()
    app.project_path = proj_path
    app.segments = segs2
    app.refresh_list()
    app.redraw()
    root.update()
    ok(len(app.segments) == len(segs_before), "载入工程后段数一致")

    # 从保留切回默认：旧辅助文件应被清掉
    app.out_dir = out          # 载入工程会重置 out_dir，这里显式指回同一目录
    app.var_keep_meta.set(False)
    app.export_all()
    root.update()
    entries = os.listdir(out)
    leftovers = [f for f in entries if not f.lower().endswith(".wav")]
    ok(leftovers == [], "改回默认导出会清掉旧辅助文件 (残留: %s)" % leftovers)

    # 试听路径（不真的有声音，只验证写临时文件不炸）
    if W.winsound is not None:
        app.sel = [0]
        app.play_range(0, min(app.info.nframes, 1000))
        ok(os.path.isfile(app.tmp_wav), "试听临时文件已写出")
        app.stop_play()

    root.update()
    root.destroy()

    print()
    if FAIL:
        print("失败 %d 项" % len(FAIL))
        return 1
    print("GUI 冒烟测试全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())


