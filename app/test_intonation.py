# -*- coding: utf-8 -*-
"""语调链（prosody）的自测。跑法：python app/test_intonation.py

**这个文件盯三件事**

1. **句尾上扬不随句长变**——真人问句上扬 +4.42 半音，
   而且是固定 0.45 秒窗口里的事，不管句子多长。
   以前的下沉抵消算错了（减的是窗口**之前**的下沉，不是窗口**内**的），
   4 秒的句子会多抵消 4.19 半音——问句上扬从 +8.8 掉到 +4.4。
   听着就是"长句子尾不挑了"。

2. **重音平台不会被下沉抹掉**——见 test_emphasis.py，那边有更细的用例。

3. **平曲线不动波形**——零音高曲线直接返回，不跑变调。

**量音高用自相关，不用 humancrit.f0_track**：
f0_track 在短窗口上会给出八度跳变的错误值，
自相关在这类受控信号上稳定得多。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import prosody

SR = 22050


def tone(dur, f0=200.0):
    t = np.arange(int(SR * dur)) / SR
    return (0.4 * np.sin(2 * np.pi * f0 * t)).astype("float32")


def f0_at(x, t0, w=0.10):
    """自相关测基频（只用于受控信号）。"""
    i0, i1 = int(t0 * SR), int((t0 + w) * SR)
    seg = x[i0:i1]
    if len(seg) < int(0.04 * SR):
        return None
    seg = seg * np.hanning(len(seg))
    ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
    lo, hi = int(SR / 400), int(SR / 70)
    if hi >= len(ac):
        return None
    k = lo + int(np.argmax(ac[lo:hi]))
    if ac[k] < 0.5 * ac[0]:
        return None
    return SR / k


def main_():
    bad = 0

    def chk(name, cond, extra=""):
        nonlocal bad
        if not cond:
            bad += 1
        print("  %-4s %s %s" % ("OK" if cond else "FAIL", name, extra))

    print("=== 问句上扬（真人基线 +4.42 半音，固定 0.45 秒窗口）===")
    for dur in [1.2, 2.0, 3.0, 4.0]:
        a = tone(dur)
        o = prosody.shape_prosody(a, SR, "这是一句话。", "？", strength=1.0,
                                  accents=None, rng=np.random.default_rng(1))
        f0 = f0_at(o, dur - 0.50)
        f1 = f0_at(o, dur - 0.05)
        if not f0 or not f1:
            chk("dur=%.1f 测量" % dur, False)
            continue
        v = 12 * np.log2(f1 / f0)
        chk("dur=%.1f 上扬 %+.2f 半音（目标 +4.42，容差 1.5）" % (dur, v),
            abs(v - 4.42) < 1.5)

    print()
    print("=== 上扬不随句长漂（这是刚才修的那个 bug）===")
    vals = []
    for dur in [1.2, 4.0]:
        a = tone(dur)
        o = prosody.shape_prosody(a, SR, "这是一句话。", "？", strength=1.0,
                                  accents=None, rng=np.random.default_rng(1))
        f0 = f0_at(o, dur - 0.50)
        f1 = f0_at(o, dur - 0.05)
        vals.append(12 * np.log2(f1 / f0) if f0 and f1 else None)
    if all(v is not None for v in vals):
        drift = abs(vals[1] - vals[0])
        chk("1.2 秒 vs 4.0 秒 上扬差 %.2f 半音（要求 < 1.5）" % drift, drift < 1.5)

    print()
    print("=== 感叹号（先微降蓄势再扬起）===")
    for dur in [1.2, 4.0]:
        a = tone(dur)
        o = prosody.shape_prosody(a, SR, "这是一句话。", "！", strength=1.0,
                                  accents=None, rng=np.random.default_rng(1))
        f0 = f0_at(o, dur - 0.50)
        f1 = f0_at(o, dur - 0.05)
        v = 12 * np.log2(f1 / f0) if f0 and f1 else None
        chk("dur=%.1f 上扬 %s（要 > 2 半音）" % (dur, "%+.2f" % v if v else "失败"),
            v is not None and v > 2.0)

    print()
    print("=== 平曲线不动波形 ===")
    a = tone(2.0)
    o = prosody.apply_pitch_curve(a, SR, np.zeros(int(SR * 2.0)))
    chk("零曲线原样返回", float(np.abs(o - a).max()) < 1e-6,
        "最大差 %.6f" % np.abs(o - a).max())

    print()
    print("=== 均匀下沉（真人句内 −5.79 半音）===")
    for dur in [1.5, 3.0]:
        a = tone(dur)
        fall = -4.0 * np.linspace(0, 1, int(SR * dur))
        o = prosody.apply_pitch_curve(a, SR, fall)
        errs = []
        for t in np.arange(0.3, dur - 0.2, 0.3):
            f_orig = f0_at(a, t)
            f_new = f0_at(o, t)
            if f_orig and f_new:
                want = -4.0 * (t / dur)
                errs.append(abs((12 * np.log2(f_new / f_orig)) - want))
        if errs:
            chk("dur=%.1f 下沉误差 %.2f 半音（要求 < 0.6）" % (dur, max(errs)),
                max(errs) < 0.6)

    print()
    print("=== 情绪倾斜（急切整句往上冲）===")
    heads = []
    for st in [0.75, 1.35]:
        a = tone(3.0)
        o = prosody.shape_prosody(a, SR, "这是一句话。", "。", strength=st,
                                  accents=None, rng=np.random.default_rng(1))
        f0 = f0_at(o, 0.3)
        f1 = f0_at(o, 2.7)
        if f0 and f1:
            heads.append(12 * np.log2(f1 / f0))
    if len(heads) == 2:
        # heads[0] = 压低(st=0.75)，heads[1] = 急切(st=1.35)
        # 急切应该**少沉**，所以头尾差更接近 0（更大）
        chk("急比平少沉 %.2f 半音（要求 > 1.0）" % (heads[1] - heads[0]),
            heads[1] - heads[0] > 1.0)

    print()
    if bad:
        print("失败 %d 项" % bad)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main_())
