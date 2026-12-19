# -*- coding: utf-8 -*-
"""词级重音的自测。跑法：python app/test_emphasis.py

**这个文件防的是三件事**

1. **重音确实起作用**——老的单字高斯脉冲实测只抬 +0.34 半音，
   几乎听不出来（目标 +3.2）。这个用例盯着这个数字。
2. **长度守恒**——重音只改音高和能量，**绝对不能改时长**。
   画面是按时间轴对轨的，时长一变后面全错位。
3. **能量提升落在词内**——包络不能溢出到词外，
   否则整句的音量都会漂。

另外验证"平台"形状：真人实测突出音节是
"抬起来→保持→收尾"，不是"扎一下"。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import director
import emphasis
import humancrit
import prosody

SR = 22050
TEXT = "他根本不想去"
SPANS = [(1, 4)]          # "根本不"
TIMES = [0.183, 0.55, 0.917, 1.283, 1.65, 2.017]


def tone(dur=2.2, f0=200.0):
    """恒定音高的测试信号。

    **必须用恒定音高**：如果信号自己就有音高斜坡，
    下沉曲线会把重音的抬升淹掉，测出来的差值没有意义。
    """
    t = np.arange(int(SR * dur)) / SR
    return (0.4 * np.sin(2 * np.pi * f0 * t)).astype("float32")


def f0_at(x, t0, t1):
    tt, f0, v = humancrit.f0_track(x[int(t0 * SR):int(t1 * SR)], SR)
    if v.sum() < 3:
        return None
    return float(np.median(f0[v]))


def rms_peak(x, t0, t1):
    _, ee = prosody._rms_envelope(x, SR)
    tt = np.arange(len(ee)) * 0.01
    w = (tt >= t0) & (tt <= t1)
    if not w.any():
        return None
    return float(np.percentile(20 * np.log10(np.maximum(ee, 1e-9)), 95))


def main_():
    bad = 0

    def chk(name, cond, extra=""):
        nonlocal bad
        if not cond:
            bad += 1
        print("  %-4s %s %s" % ("OK" if cond else "FAIL", name, extra))

    a = tone()
    t0, t1 = TIMES[1], TIMES[3]

    none_ = prosody.shape_prosody(a, SR, TEXT, "。", strength=1.0, accents=None,
                                   rng=np.random.default_rng(1))
    old = prosody.shape_prosody(a, SR, TEXT, "。", strength=1.0, accents=[1],
                                rng=np.random.default_rng(1))
    new = prosody.shape_prosody(a, SR, TEXT, "。", strength=1.0, accents=[1],
                                rng=np.random.default_rng(1), accent_spans=SPANS)

    print("=== 音高提升 ===")
    b = f0_at(none_, t0, t1)
    lift_old = 12 * np.log2(f0_at(old, t0, t1) / b)
    lift_new = 12 * np.log2(f0_at(new, t0, t1) / b)
    chk("新实现抬升 %.2f 半音 >= 2.5" % lift_new, lift_new >= 2.5)
    chk("比老实现抬得多", lift_new > lift_old + 1.5,
        "老=%.2f 新=%.2f" % (lift_old, lift_new))
    chk("没抬过头 (< 6 半音)", lift_new < 6.0, "%.2f" % lift_new)

    print()
    print("=== 能量提升 ===")
    eb = rms_peak(none_, t0, t1)
    e_old = rms_peak(old, t0, t1) - eb
    e_new = rms_peak(new, t0, t1) - eb
    chk("新实现提升 %.1f dB >= 2.0" % e_new, e_new >= 2.0)
    chk("老实现几乎没有能量提升", abs(e_old) < 1.0, "%.1f dB" % e_old)

    print()
    print("=== 长度守恒 ===")
    chk("长度不变", len(new) == len(a) == len(old),
        "%d / %d / %d" % (len(a), len(old), len(new)))

    print()
    print("=== 包络不溢出词外 ===")
    g = emphasis.energy_gain(np.ones(SR * 3, dtype=np.float32), SR, TEXT, SPANS, TIMES)
    nz = np.nonzero(g > 1.001)[0]
    chk("提升区间在词附近", nz[0] / SR > t0 - 0.3 and nz[-1] / SR < t1 + 0.3,
        "%.2f~%.2f" % (nz[0] / SR, nz[-1] / SR))
    chk("区间外增益为 1.0", abs(g[0] - 1.0) < 1e-6 and abs(g[-1] - 1.0) < 1e-6)

    print()
    print("=== 平台形状（真人：抬起来→保持→收尾）===")
    grid = np.arange(0, 3.0, 0.01)
    plat = emphasis.pitch_platform(grid, TEXT, SPANS, TIMES)
    chk("峰值 = %.1f 半音" % plat.max(), abs(plat.max() - emphasis.PITCH_ST) < 0.05)
    nz2 = np.nonzero(plat > plat.max() * 0.5)[0]
    span = grid[nz2[-1]] - grid[nz2[0]]
    word_span = t1 - t0
    chk("平台覆盖整个词 (%.2f vs 词 %.2f)" % (span, word_span), span >= word_span * 0.9)
    # 平台上半段要平（不是一直往上冲）
    top = plat[plat > plat.max() * 0.9]
    chk("顶部是平的（不是尖峰）", top.size > 5, "%d 个采样点在 90%% 以上" % top.size)

    print()
    print("=== 词切分 ===")
    chk("汉字词", emphasis.word_text("他根本不想去", 1) == "根本",
        repr(emphasis.word_text("他根本不想去", 1)))
    chk("汉字词最多 2 字", emphasis.word_text("他不想去", 1) == "不想",
        repr(emphasis.word_text("他不想去", 1)))
    chk("数字+单位", emphasis.word_text("3000万", 0) == "3000万",
        repr(emphasis.word_text("3000万", 0)))
    chk("越界安全", emphasis.word_span("", 5) == (5, 5))
    chk("标点处不切", emphasis.word_span("，。", 1) == (1, 1))

    print()
    print("=== director 集成 ===")
    body, acc, br, emo, spans = director.parse_segment("他{{重}}根本不想去。")
    chk("返回 5 个值", isinstance(spans, list))
    chk("spans 正确", spans == [(1, 3)], spans)
    chk("正文正确", body == "他根本不想去。", repr(body))
    chk("重音下标正确", acc == [1], acc)
    body2, acc2, br2, emo2, spans2 = director.parse_segment("没有标记。")
    chk("无标记时 spans 为空", spans2 == [], spans2)

    print()
    print("=== 下沉 + 平台必须能共存（这是踩过的最大的坑）===")
    #
    # 坑：速率曲线定义在**源**时间轴上，但积分是按**输出**下标累加的。
    # 整句有下沉时 rho<1（输出比源长），
    # 如果按输出时间取样，局部重音平台会**提前**落下并被抹开——
    # 实测平台单独是 +3.09 半音，跟下沉一起就只剩 +0.13（等于没有）。
    #
    # 这个用例盯的是"平台跟下沉叠加后还在不在"。
    N = int(SR * 4.0)
    a2 = np.zeros(N, dtype="float32")
    freqs = []
    for i in range(10):
        st = int(i * 0.4 * SR)
        en = min(int((i * 0.4 + 0.3) * SR), N)
        f = 200 + 10 * i
        freqs.append(f)
        a2[st:en] = (0.4 * np.sin(2 * np.pi * f * np.arange(en - st) / SR)).astype("float32")
    plat = np.zeros(N)
    plat[int(1.2 * SR):int(1.6 * SR)] = 3.2
    fall = -5.4 * np.linspace(0, 1, N)

    def f0_seg(x, s, e):
        seg = x[int(s * SR):int(e * SR)]
        if len(seg) < int(0.05 * SR):
            return None
        seg = seg * np.hanning(len(seg))
        ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
        lo, hi = int(SR / 400), int(SR / 70)
        if hi >= len(ac):
            return None
        return SR / (lo + int(np.argmax(ac[lo:hi])))

    # 用**单一频率的连续音**，这样跟踪不会跳到别的音上
    t2 = np.arange(N) / SR
    a2 = (0.4 * np.sin(2 * np.pi * 200 * t2)).astype("float32")
    plat = np.zeros(N)
    plat[int(1.2 * SR):int(1.6 * SR)] = 3.2
    fall = -5.4 * np.linspace(0, 1, N)

    def f0_seg(x, s, e):
        seg = x[int(s * SR):int(e * SR)]
        if len(seg) < int(0.05 * SR):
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

    o_down = prosody.apply_pitch_curve(a2, SR, fall)
    o_both = prosody.apply_pitch_curve(a2, SR, fall + plat)
    # 平台应该正好落在 1.2~1.6 秒（源时间），抬升约 3.2 半音
    lifts = []
    for t in np.arange(1.22, 1.52, 0.05):
        fd = f0_seg(o_down, t, t + 0.06)
        fb = f0_seg(o_both, t, t + 0.06)
        if fd and fb:
            lifts.append(12 * np.log2(fb / fd))
    med = float(np.median(lifts)) if lifts else -99
    chk("下沉+平台的抬升 = %.2f 半音 >= 2.8" % med, med >= 2.8)
    # **位置**：平台必须落在源时间 1.2~1.6 秒，不能提前也不能滞后
    early = []
    for t in np.arange(0.8, 1.18, 0.05):
        fd = f0_seg(o_down, t, t + 0.06)
        fb = f0_seg(o_both, t, t + 0.06)
        if fd and fb:
            early.append(abs(12 * np.log2(fb / fd)))
    chk("平台没有提前落下 (最大 %.2f 半音)" % (max(early) if early else 0),
        (max(early) if early else 0) < 1.0)
    # 平台区之外（1.7 秒后）不该被影响
    late = []
    for t in np.arange(1.75, 2.6, 0.05):
        fd = f0_seg(o_down, t, t + 0.06)
        fb = f0_seg(o_both, t, t + 0.06)
        if fd and fb:
            late.append(abs(12 * np.log2(fb / fd)))
    chk("平台区外没被影响 (最大 %.2f 半音)" % (max(late) if late else 0),
        (max(late) if late else 0) < 0.6)
    chk("变调后长度守恒", len(o_both) == N, "%d vs %d" % (len(o_both), N))

    print()
    print("=== 平曲线不该动波形 ===")
    # 零音高曲线 = 不变调。跑一遍重采样+WSOLA 只会把波形改坏
    # （实测纯音最大差 0.49），那是纯粹的无谓损伤。
    z0 = prosody.apply_pitch_curve(tone(2.0), SR, np.zeros(int(SR * 2.0)))
    chk("零曲线原样返回", float(np.abs(z0 - tone(2.0)).max()) < 1e-6,
        "最大差 %.6f" % np.abs(z0 - tone(2.0)).max())

    print()
    print("=== 边界健壮性 ===")
    chk("空 text", emphasis.word_span("", 0) == (0, 0))
    chk("空 platform 不崩",
        emphasis.pitch_platform(np.arange(0, 1, 0.01), "", [], []) is not None)
    chk("空 energy 不崩",
        emphasis.energy_gain(np.ones(1000, dtype=np.float32), SR, "", [], []) is not None)
    chk("越界下标返回 None", emphasis.char_index_to_time("abc", 99, [0.1]) is None)
    chk("负下标返回 None", emphasis.char_index_to_time("abc", -1, [0.1]) is None)
    g2 = emphasis.energy_gain(np.ones(SR, dtype=np.float32), SR, "短", [(0, 50)], [0.1])
    chk("越界 span 不崩", bool(np.all(np.isfinite(g2))))
    c2 = emphasis.pitch_platform(np.arange(0, 2, 0.01), "短", [(0, 50)], [0.1])
    chk("越界 platform 不崩", bool(np.all(np.isfinite(c2))))
    chk("空音频不崩",
        prosody.shape_prosody(np.array([], dtype=np.float32), SR, "测试。", "。") is not None)
    chk("极短音频不崩",
        prosody.shape_prosody(np.zeros(10, dtype=np.float32), SR, "测试。", "。") is not None)

    print()
    print("=== 含空格 / 多重音 ===")
    b3, a3, _br3, _em3, sp3 = director.parse_segment("他 {{重}} 根本 不想去。")
    chk("含空格 spans 正确", len(sp3) == 1 and b3[sp3[0][0]:sp3[0][1]] == "根本", sp3)
    chk("含空格 accents 正确", a3 == [1], a3)
    b4, a4, _br4, _em4, sp4 = director.parse_segment("他{{重}}走了，{{重}}她也走了。")
    chk("两处 spans", sp4 == [(1, 3), (4, 6)], sp4)
    chk("spans 不重叠", sp4[0][1] <= sp4[1][0])
    chk("单字词也有平台",
        emphasis.pitch_platform(np.arange(0, 2, 0.01), "他", [(0, 1)], [0.5]).max() > 1.0)

    print()
    if bad:
        print("失败 %d 项" % bad)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main_())
