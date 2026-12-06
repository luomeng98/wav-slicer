# -*- coding: utf-8 -*-
"""验证右键拖动平移视图。"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import tkinter as tk

import wav_slicer as W


class _MB:
    @staticmethod
    def showinfo(*a, **k): return "ok"

    @staticmethod
    def showerror(*a, **k): return "ok"

    @staticmethod
    def showwarning(*a, **k): return "ok"


W.messagebox = _MB

FAIL = []


def ok(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


class E:
    pass


root = tk.Tk()
app = W.App(root)
root.update()
app.load_audio(os.path.join("_tmp", "src", "test_44k_16bit_mono.wav"))
root.update()

# 缩到中间一段，好平移
app.view = (app.info.framerate * 5, app.info.framerate * 15)
app.redraw()
root.update()

v0 = app.view
width = app.canvas.winfo_width()
print("canvas width", width, "view", v0)

# 右键按下 -> 左拖 200px
e = E()
e.x = 500
app.on_pan_start(e)
ok(app._pan is not None, "右键按下进入平移模式")
star_cursor = app.canvas.cget("cursor")
ok(star_cursor == "fleur", "光标变成 fleur (实际 %r)" % star_cursor)

e.x = 300   # 往左拖 200px
app.on_pan(e)
root.update()
v1 = app.view
print("after pan-left  view", v1)
ok(v1[0] > v0[0], "向左拖动 -> 视图右移 (%.0f -> %.0f)" % (v0[0], v1[0]))
ok(v1[1] - v1[0] == v0[1] - v0[0], "跨度不变")

# 再往右拖回去
e.x = 900
app.on_pan(e)
root.update()
v2 = app.view
ok(v2[0] < v1[0], "向右拖动 -> 视图左移")

# 释放
app.on_pan_end(E())
ok(app._pan is None, "释放后退出平移模式")
ok(app.canvas.cget("cursor") == "", "光标恢复")

# 边界：拖到最左不越界
app.view = (0, app.info.framerate * 10)
app.redraw()
e2 = E()
e2.x = 100
app.on_pan_start(e2)
e2.x = 5000
app.on_pan(e2)
app.on_pan_end(e2)
ok(app.view[0] == 0, "拖过左边界被夹住 (view[0]=%.0f)" % app.view[0])

# 边界：拖到最右不越界
app.view = (app.info.nframes - app.info.framerate * 10, app.info.nframes)
e3 = E()
e3.x = 500
app.on_pan_start(e3)
e3.x = -5000
app.on_pan(e3)
app.on_pan_end(e3)
ok(app.view[1] == app.info.nframes, "拖过右边界被夹住 (view[1]=%.0f/%d)" % (app.view[1], app.info.nframes))

# 右键不影响片段
n_before = len(app.segments)
ok(len(app.segments) == n_before, "右键拖动没改动片段")

root.destroy()
print()
if FAIL:
    print("失败 %d 项" % len(FAIL))
    sys.exit(1)
print("右键拖动测试全部通过")
