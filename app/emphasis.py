# -*- coding: utf-8 -*-
"""词级重音：让"该被听见的词"真的被听见。

**背景**

导演标注层会标出重音词（"他{{重}}根本不想去"）。
但以前重音只是**在那个位置把音高顶一下**（prosody.py 的第 ④ 步），
只有一个 75 毫秒宽的高斯脉冲。

问题有两个：

1. **幅度不对**。实测真人里，一个"突出"的音节和"不突出"的音节，
   音高差约 **5 半音**、能量差约 **4.5 dB**。
   我们只抬 1.6~2.6 半音，而且只抬音高不抬能量。
   耳朵先抓到的其实是**能量**，不是音高。

2. **形状不对**。真人突出音节的 F0 轮廓是
   "**抬起来 → 保持 → 收尾**"，不是"扎一下"。
   实测（用固定 100ms 窗口测，消掉时长混淆）：

       音节内相对位置   0.09  0.18  0.27  0.36  0.45  0.55  0.64  0.73  0.82  0.91  1.00
       高突出音节(半音) +2.4  +3.1  +3.9  +4.7  +4.2  +4.5  +4.2  +3.5  +3.6  +2.8  +2.4
       低突出音节(半音) -1.6  -2.9  -3.4  -3.9  -4.3  -4.8  -5.0  -5.3  -5.7  -6.3  -7.0
       差            +3.9  +6.0  +7.3  +8.6  +8.4  +9.3  +9.2  +8.9  +9.3  +9.1  +9.3

   注意高突出那一行：**先抬 4.7 半音，然后一路保持在 +2.4~+4.5 之间**——
   是个**平台**，不是尖峰。而我们的高斯脉冲 σ=0.075 秒，
   抬完 150 毫秒就掉回原位，跟真人的"平台"完全不像。

**关于"重音词该减速"**

网上流传的说法是"焦点词该减速 −22%，连接词该加速 +35%"
（出自一篇 CSDN 问答，搜索确认过**没有独立研究佐证**，
那些数字是文章作者举例用的）。

**我们自己的真人素材不支持这个说法**。用固定 100ms 窗口
（两个指标都不受音节长短影响）量 862 个音节：

    corr(音高范围, 相对时长) = +0.052   t=+1.54   ★不显著
    corr(能量峰值, 相对时长) = +0.284   t=+8.70   显著

也就是说：**突出度和音节时长基本无关**（音高那项根本不显著）。
真实关系是反过来的——**音节越长，能量峰值越高**
（因为能量是在固定窗口上量的，长音节能量更集中）。

去掉整句下沉的线性趋势之后（模拟我们 pipeline 已有的整句下沉），
纯突出度带来的差异是：

    残余 F0 差 = +1.34 半音
    能量差     = 4.1 dB
    时长比     = 1.342（突出音节长 34%）

时长比 1.34 看着挺大，但那是**能量突出**带来的**相关**，
不是"突出 → 拉长"的因果。真实的原因是：
**能量高的音节本来就是拖长的那个**（拖长的音节持续能量更强）。

所以本模块**不做词级变速**。理由：
- 没有可靠证据支持"重音要拉长"
- 词级变速需要把重音词单独切出来单独合成再拼，
  会引入拼接缝、音色跳变、时长对不上画面的问题，代价远大于收益
- 我们的重音本来就有**音高 + 能量**两个维度，补上能量那一维就够了

**能量提升怎么做**

不能简单地给那段音频乘一个增益——那会让词头词尾都突然变大，
听着像"打了个补丁"。

真人突出音节的能量轮廓是**缓升缓降**的（词头起、中间稳、词尾落）。
所以这里用一个**平滑的钟形包络**乘上去：
包络在词中最大（+3 dB），到词边缘回到 0 dB（不改变原音量）。

包络用 cos² 窗（升余弦平方），它在两端一阶导为 0，
乘上去听不出"接缝"。

**字数怎么定**

重音标记 `{{重}}` 标在词**前面**，但标记里没说这个词有几个字。
所以要自己判断：

- 优先：往后看连续的汉字，最多 N 个（默认 3）
- 数字和字母算一个单位（"{{重}}3000万" → "3000万" 整个算一个词）
- 遇到标点/记号/空格就停

`jieba` 在 GSV 那个 venv 里有，但**app 自己的 venv 里没有**，
而 app 不该为了分词多一个依赖（还要进 requirements、要在 setup.ps1 里装）。
所以这里用一个**不依赖词典**的启发式：汉字连续段 + 数字/字母段。

**参数**

    ENERGY_DB   突出音节能量提升的峰值（dB）
    PITCH_ST    突出音节的音高提升（半音）
    PLATEAU     平台占比：多少比例的词长处在"抬起来"的状态

这三个值是从真人实测反推的，见上面的轮廓表。
"""
import re

import numpy as np

# ---------------------------------------------------------------- 参数

# 突出音节的能量提升峰值。
# 实测：突出 vs 不突出，能量差 4.1 dB（去趋势后）。
# 但我们的目标是"听起来更被听见"，不是"完全复刻真人的统计差"——
# 真人那 4.1 dB 已经是全篇的极值对比，我们单点提升给 3 dB 就够。
ENERGY_DB = 3.0

# 突出音节的音高提升（半音）。
# 实测去趋势后的纯突出度音高差只有 1.34 半音，
# 但我们原来就只抬 1.6~2.6，抬得不够明显。
# 这里给 3.2 半音——比实测大，因为**实测的 1.34 是自然说话里的被动差异**，
# 而我们要的是"刻意强调"，听感上要能听出这是被标出来的重点。
PITCH_ST = 3.2

# 平台占比：词的多大比例处在"抬起来"的状态。
# 真人轮廓显示抬升在前 36% 就完成，之后一路保持在 +2.4~+4.5。
# 我们把"抬起来 + 保持"合起来算一个平台，取 0.62。
PLATEAU = 0.62

# 词的最大汉字数（启发式切分的上限）。
#
# **取 2**：中文里双音节词占绝大多数，导演标注层标的也是"词"不是"短语"。
# 取 3 会把"他{{重}}不想去"切成"不想去"（三个字的短语），
# 平台铺得太宽，重音就散掉了。取 2 是"宁可窄一点"的取舍——
# 窄了最多漏掉一个字，宽了整段的重音位置都不对。
#
# "他{{重}}根本不想去" → "根本" ✓
# "他{{重}}不想去"     → "不想" ✓
MAX_WORD_CHARS = 2

# 数字后面跟的中文单位，也算数字的一部分。
# "{{重}}3000万" → "3000万" 是一个整体，不能只切 "3000"。
NUM_UNIT_CHARS = "万亿千百十元块吨米厘公斤分秒年月日号"

# 词的时长上下限（秒）——太短的词不该被拉太长，
# 太长的（比如一整个数字串）也不该铺满。
#
# **WORD_MAX_DUR 不能小于词本身的跨度**，否则平台会被截短，
# 尾部就掉下去了（真人实测是"抬起来→保持到词尾"）。
# 一个 3 字词在正常语速下约 0.6~0.9 秒，所以给 1.2 秒。
WORD_MIN_DUR = 0.12
WORD_MAX_DUR = 1.20

CJK = re.compile(r"[一-鿿]")
ALNUM = re.compile(r"[0-9A-Za-z]")


# ---------------------------------------------------------------- 切词

def _is_word_char(ch):
    return bool(CJK.match(ch) or ALNUM.match(ch))


def word_span(text, start, max_chars=MAX_WORD_CHARS):
    """从 start 开始，判断重音词覆盖到哪。

    返回 (起点, 终点) —— 都是**字符下标**（不是"第几个非空白字"）。
    找不到字就返回 (start, start)。

    规则：
    - 连续的汉字算一个词，最多 max_chars 个
    - 数字/字母连续段算一个单位（不管多长）
    - 遇到标点、空白、记号就停
    """
    if not text or start < 0 or start >= len(text):
        return (start, start)
    i = start
    while i < len(text) and text[i].isspace():
        i += 1
    if i >= len(text) or not _is_word_char(text[i]):
        return (start, start)
    if ALNUM.match(text[i]):
        j = i
        while j < len(text) and ALNUM.match(text[j]):
            j += 1
        # 数字后面跟的中文单位（万/亿/元/块…）也算这个整体
        while j < len(text) and text[j] in NUM_UNIT_CHARS:
            j += 1
        return (i, j)
    j = i
    while j < len(text) and CJK.match(text[j]) and (j - i) < max_chars:
        j += 1
    return (i, j)


def word_text(text, start, max_chars=MAX_WORD_CHARS):
    """重音词的实际文字（去掉首尾空白）。"""
    a, b = word_span(text, start, max_chars)
    return (text[a:b] if text else "").strip()


# ---------------------------------------------------------------- 包络

def plateau_env(n, plateau=PLATEAU):
    """词内的"抬起来"包络（0~1）。

    形状：前 (1-plateau)/2 上升 → plateau 一段平台 → 后 (1-plateau)/2 下降。
    两端用 **cos² 窗**（升余弦平方），一阶导为 0——
    乘到音频上听不出接缝。

    真人实测的轮廓（相对音节起点，半音）：
        高突出音节在音节 36% 处到顶 +4.7，之后保持在 +2.4~+4.5。
    也就是说"抬起来"是音节的**前 36% + 中间一大段**，
    只有最后 10% 往下收。我们这里取 plateau=0.62，
    剩下 38% 分给上升和下降，各 19%。
    """
    if n <= 0:
        return np.zeros(0)
    if n == 1:
        return np.ones(1)
    up = max(1, int(round(n * (1.0 - plateau) / 2.0)))
    dn = max(1, int(round(n * (1.0 - plateau) / 2.0)))
    mid = max(1, n - up - dn)
    rise = np.sin(np.linspace(0.0, np.pi / 2.0, up, endpoint=False)) ** 2
    fall = np.sin(np.linspace(np.pi / 2.0, 0.0, dn, endpoint=False)) ** 2
    env = np.concatenate([rise, np.ones(mid), fall])
    if env.size < n:
        env = np.concatenate([env, np.ones(n - env.size)])
    elif env.size > n:
        env = env[:n]
    return env


# ---------------------------------------------------------------- 字→时间

def char_times(text, dur, energy=None):
    """算每个字在音频里的时间。

    跟 prosody._char_times 同一口径（按能量包络积分分配），
    这里重写一份是因为 prosody 那个是私有的（_ 前缀），
    跨模块引用私有函数以后改起来容易出事。
    """
    n = len([c for c in (text or "") if not c.isspace()])
    if n <= 0:
        return []
    if energy is None or len(energy[0]) < 8:
        return [dur * (i + 0.5) / n for i in range(n)]
    et, ee = energy
    thr = float(np.percentile(ee, 20)) * 1.6
    voiced = ee > thr
    if voiced.sum() < n:
        return [dur * (i + 0.5) / n for i in range(n)]
    edges = np.nonzero(voiced)[0]
    if edges.size < 2:
        return [dur * (i + 0.5) / n for i in range(n)]
    cum = np.cumsum(ee)
    tot = cum[-1] if cum[-1] > 0 else 1.0
    times = []
    for i in range(n):
        a = i / n
        b = (i + 1) / n
        ta = et[int(np.searchsorted(cum, a * tot))]
        tb = et[int(np.searchsorted(cum, b * tot))]
        times.append((float(ta) + float(tb)) / 2.0)
    return times


def char_index_to_time(text, char_idx, times):
    """字符下标 → 秒。

    times 是"每个非空白字的时间"，而 char_idx 是**字符**下标。
    要先把字符下标换算成"第几个非空白字"。
    """
    if not text or char_idx < 0 or char_idx >= len(text):
        return None
    k = 0
    for i, ch in enumerate(text):
        if i == char_idx:
            break
        if not ch.isspace():
            k += 1
    else:
        return None
    if not times or k >= len(times):
        return None
    return times[k]


# ---------------------------------------------------------------- 施加

def _span_window(text, span, times, sr):
    """算一个重音词在采样点上的区间 (i0, i1)。"""
    c0, c1 = span
    t0 = char_index_to_time(text, c0, times)
    if t0 is None:
        return None
    t1 = char_index_to_time(text, c1 - 1, times)
    if t1 is None:
        t1 = t0 + 0.15
    span_s = max(WORD_MIN_DUR, min(WORD_MAX_DUR, t1 - t0 + 0.10))
    i0 = int(max(0.0, t0 - 0.05) * sr)
    i1 = int((t0 - 0.05 + span_s) * sr)
    return i0, i1


def energy_gain(a, sr, text, spans, times, energy_db=ENERGY_DB):
    """算重音词的**能量提升包络**（乘在音频上的增益曲线，1.0 = 不变）。

    spans:  [(起点字符下标, 终点字符下标), ...]

    返回跟 a 等长的增益曲线（float32）。
    """
    a = np.asarray(a, dtype=np.float32)
    n = len(a)
    if n == 0 or not spans:
        return np.ones(n, dtype=np.float32)
    gain = np.ones(n, dtype=np.float32)
    peak = 10.0 ** (float(energy_db) / 20.0)
    for span in spans:
        w = _span_window(text, span, times, sr)
        if not w:
            continue
        i0, i1 = w
        i0 = max(0, min(n, i0))
        i1 = max(i0 + 1, min(n, i1))
        if i1 - i0 < 4:
            continue
        env = plateau_env(i1 - i0)
        gain[i0:i1] *= (1.0 + (peak - 1.0) * env)
    return gain


def pitch_platform(grid, text, spans, times, amount=PITCH_ST, plateau=PLATEAU):
    """重音词的**音高平台**曲线（加在音高曲线上，半音）。

    跟老的高斯脉冲的区别：
    - 老的是 σ=0.075 秒的窄脉冲，抬完就掉
    - 这里抬起来之后**保持**到词尾（真人实测就是这个形状）

    返回跟 grid 等长的数组。
    """
    out = np.zeros(len(grid))
    if not spans:
        return out
    for span in spans:
        c0, c1 = span
        t0 = char_index_to_time(text, c0, times)
        if t0 is None:
            continue
        t1 = char_index_to_time(text, c1 - 1, times)
        if t1 is None:
            t1 = t0 + 0.15
        span_s = max(WORD_MIN_DUR, min(WORD_MAX_DUR, t1 - t0 + 0.10))
        i0 = int(np.searchsorted(grid, t0 - 0.05))
        i1 = int(np.searchsorted(grid, t0 - 0.05 + span_s))
        if i1 - i0 < 2:
            continue
        out[i0:i1] += amount * plateau_env(i1 - i0, plateau)
    return out
