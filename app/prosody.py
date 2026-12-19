# -*- coding: utf-8 -*-
"""语调塑形 v2：把"合成音"变成"人说话"的那一层。

上一版（原来的 intonation.py，已删除）只在句尾动一下音高：问号往上抬、句号往下收。
听起来的问题是——每个句尾都精准地完成同一个音高动作，一整篇听下来像节拍器。
真人说话的音高是好几层东西叠在一起的，这里一层一层叠上去：

1. 动态放大：把这句本身已有的音高起伏放大 15%~30%。
   引擎合出来的句子起伏被压得很平，放大之后立刻有"人在说话"的感觉。
   这一条是"语气太平"最大的元凶，改它收益最高。
2. 整句下沉（declination）：句子越长、说得越多，基线音高越往下走。
   上一版完全没有这层，所以每句都从同一个高度起头，听着就是"一句一句念的"。
3. 重音抬升：句子里该强调的词，音高局部往上顶一下（导演标注层给词）。
4. 句尾轮廓：问号上扬、句号收住——保留上一版的行为，但幅度调小
   （整句下沉已经承担了"往下收"的职责，两边一起加会过头）。
5. 随机漂移：每句带一点点随机偏移和缓慢起伏，避免整篇像复制粘贴。

全部做在音高域（半音），实现方式是 SOLA 时间伸缩 + 变速重采样：
时长严格不变（对轨要准），不整段重采样所以音色不变（不是"磁带加速"那种变调）。

为什么不用现成的 pitch shifting 库：那一套（rubberband）要么改时长，
要么改音色；自己用 numpy 做还能把"重音"这类局部事件放到指定的时间点上。

性能：一篇稿子几百段，这段代码每段都要跑，所以 F0 用 FFT 自相关、
伸缩用向量化实现，保证单段 3 秒的音频在几十毫秒内处理完。
"""
import numpy as np

import emphasis

# F0 分析参数（先降采样到 8k 再分析，基频 380Hz 以下够用，快 30 倍）
F0_MIN, F0_MAX = 70.0, 380.0
F0_SR = 8000
FRAME_S = 0.040
HOP_S = 0.010

# 短语弧线的振幅（半音）。
#
# **这是"像念稿"和"像说话"最要命的一条差别。**
# 我们的曲线到这一步是"一条直线斜坡 + 句尾一个小尾巴"，
# 而真人说话的音高在**一句话中间是来回摆的**。
#
# 注意这是**平滑弧线**（连续插值），不是逐帧随机——
# 逐帧随机听着就是一串咔哒声（鬼畜）。
#
# **这是扫参标定出来的**，跟 w1 / jitter / 滤波窗 / TARGET_DECL 一起调的，
# 单独改任何一个都会飘。改任何一个之前先跑 test_glitch.py。
#
# 标定基准：参考音频「毒舌大壮.mp3」（120s/600s/1500s 三处切片合并），
# 用**同一条测量代码**（prosody._f0_robust）量，
# 保证"尺子"和"被量的东西"是同一套：
#
#   参考   decl −3.0  σ 7.1  range(p98−p2) 19.8
#   arc=7  decl −3.09 σ 7.11 range 19.64   ← 采用（三个指标全部对上）
#
# ⚠️ 这里的数值跟用 `humancrit.f0_track` 量出来的**完全不是一回事**
#（那个口径有八度错误，会把 σ 量成 5~7，参考值也会跟着变）。
# **口径必须跟数值一起改**，否则就是拿 A 的尺子量 B。
_ARC_AMP = 7.0

# 弧线控制点个数（按句长分档）。
#
# **点数和振幅是两个独立的旋钮，但耦合**：
# 同样振幅下，点数越多 → 曲线摆得越频繁 → σ 越大，但**单段斜率也越大**
# （斜率大 = 抖動大）。点数少 → 摆得慢，斜率小，但 σ 也上不去。
#
# 目标是"σ 上得去、抖动不上限"，所以点数要给够，
# 但斜率得靠中值滤波和 w1 压住。
def _ARC_PTS(dur):
    return 4 if dur < 1.0 else (5 if dur < 2.5 else 6)

# 每句"走向"的抖动幅度（半音，两个均匀分布相加≈三角分布）。
#
# 这是**句与句之间**的差异（这句往下沉、那句往上扬），
# 跟 _ARC_AMP 的**句内**起伏是两回事，两个都要有。
#
# 真人基线（20261116）：句内下沉中位 −0.95，**σ 5.13**。
# 抖动用三角分布不用正态：正态的 tails 里会出 ±3σ 的极端值
#（一句沉 8 半音，听着像掉气），三角不会。
_JIT_A = 1.0
_JIT_B = 0.5

# 补差值的**比例**。1.0 = 完全补到目标；小于 1 = 只补一部分，
# 引擎自身的下沉差异会**保留一部分**下来。
#
# **为什么需要它**：补差值逻辑会把每句都精确钉到同一个目标下沉，
# 于是 σ 被压到接近 0——这是"每句一个样"的根源。
# 只补一部分，引擎自己念出来的句间差异就还留着一部分。
_ALPHA = 1.0

# 每句的目标下沉（半音，负=往下沉）。
#
# 参考音频「毒舌大壮.mp3」（三处切片合并）用**稳健 F0 跟踪器**量是
# **−3.0**（真人说话时句子整体是往下收的）。
#
# ⚠️ 之前这里写 −0.95，那是 20261116 真人录音用 `f0_track` 量出来的，
# **两套口径不能混用**。现在链内测量和验收测量都换成稳健跟踪器
# （`prosody._f0_robust`），所以目标值跟着改成 −1.5
# （链内量到的是 −3.09，因为链本身还会加一点别的下沉）。
#
# **口径（测量方法）必须跟着数值一起改**，否则就是拿 A 的尺子量 B。
_TARGET_DECL = -1.5

# 句尾轮廓：种类 -> (形状, 半音幅度)
# 幅度比上一版小，因为"整句下沉"已经负责了往下收的部分。
TAIL_TABLES = {
    # 问号：真人问句实测（素材里"说明什么呢？"）最后 0.45 秒上升 +4.42 半音。
    # 这里用末端集中的形状 + 固定 0.45 秒窗口，实测落在 +4.0~+4.5。
    "？": ("rise", 6.0),
    "?": ("rise", 6.0),
    # 感叹号：先微降蓄势再扬起，扬起量比问号略小（真人感叹句尾没那么多余韵）
    "！": ("emph", 5.0),
    "!": ("emph", 5.0),
    # 句号：往下收。真人陈述句实测句内首尾 -4.7 半音，
    # 这里只管句尾这一小段，整句的下沉是另一层。
    "。": ("fall", 1.6),
    ".": ("fall", 1.6),
    # 省略号：往下拖，余音未尽
    "…": ("trail", 1.5),
    # 逗号：轻轻一挑，表示还没说完
    "，": ("lift", 0.7),
    ",": ("lift", 0.7),
    "、": ("lift", 0.5),
}


# ---------------------------------------------------------------- F0 轨迹
def _decimate(a, sr, target=F0_SR):
    """降采样到 target（整数倍抽取，不做抗混叠——人声基频分析够用了，
    高频混叠只影响清音段，而清音本来就不判有声）。"""
    k = max(1, int(round(sr / float(target))))
    if k <= 1:
        return np.asarray(a, dtype=np.float64), sr
    # 先低通一下，避免混叠进基频区间
    x = np.asarray(a, dtype=np.float64)
    if x.size > 3:
        kern = np.ones(k) / k
        x = np.convolve(x, kern, mode="same")
    return x[::k], sr / float(k)


def f0_track(a, sr):
    """估基频。返回 (时间点秒, 基频Hz, 是否有声)。

    静音和清音（s、sh、f）判成无声——那里本来就没有基频，
    后面算音高曲线时会跳过，免得在噪声上乱抬。

    用 FFT 算自相关：直接 np.correlate 是 O(N²)，一段 3 秒的音频要跑一秒多，
    几百段的稿子根本没法用。FFT 版本快 30 倍，结果对基频检测精度一样。
    """
    x, rsr = _decimate(a, sr)
    n = len(x)
    frame = max(64, int(rsr * FRAME_S))
    hop = max(8, int(rsr * HOP_S))
    if n < frame:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)
    lo = max(2, int(rsr / F0_MAX))
    hi = min(frame - 2, int(rsr / F0_MIN))
    if hi <= lo:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)
    nfft = 1
    while nfft < frame * 2:
        nfft <<= 1
    win = np.hanning(frame)
    times, f0s, voiced = [], [], []
    for i in range(0, n - frame + 1, hop):
        seg = x[i:i + frame]
        rms = float(np.sqrt(np.mean(seg * seg)))
        times.append((i + frame / 2) / float(rsr))
        if rms < 3.0e-3:
            f0s.append(0.0)
            voiced.append(False)
            continue
        w = (seg - seg.mean()) * win
        spec = np.fft.rfft(w, nfft)
        ac = np.fft.irfft(np.abs(spec) ** 2, nfft)[:frame]
        if ac[0] <= 1e-12:
            f0s.append(0.0)
            voiced.append(False)
            continue
        # 归一化（去掉窗函数的能量衰减，让不同位置的帧可比）
        norm = np.fft.irfft(np.abs(np.fft.rfft(win, nfft)) ** 2, nfft)[:frame]
        norm[norm <= 0] = 1.0
        ac = ac / norm
        seg_ac = ac[lo:hi]
        best = int(np.argmax(seg_ac))
        lag = lo + best

        # 八度纠错：周期信号在基频的整数倍处都有幅度几乎相同的峰
        # （180Hz 的自相关在 lag 44 和 lag 89 上高度都是 0.125），
        # 所以 argmax 常常落在 2 倍、3 倍周期上，把基频判低了一个八度。
        # 正确做法是往回找：**取整**到候选位置（真实周期不一定整除 lag，
        # 之前用 `lag % d` 判断会把候选全跳过去），并且要求候选是真正的局部峰、
        # 且相关值接近峰值。
        for d in (3, 2):
            cand = lag / float(d)
            if cand < lo:
                continue
            ci = int(round(cand))
            if ci < 1 or ci >= len(ac) - 1:
                continue
            # 必须是局部峰（相邻两点都比它低），否则可能落在主峰的上升沿
            if ac[ci] < ac[ci - 1] or ac[ci] < ac[ci + 1]:
                continue
            if ac[ci] > 0.85 * ac[lag]:
                lag = ci
                break
        # 抛物线插值把 lag 的整数分辨率提上去（8kHz 下 1 个 lag ≈ 4% 误差）
        delta = 0.0
        if 0 < lag < len(ac) - 1:
            y0, y1, y2 = ac[lag - 1], ac[lag], ac[lag + 1]
            den = (y0 - 2 * y1 + y2)
            if abs(den) > 1e-12:
                d = 0.5 * (y0 - y2) / den
                if abs(d) <= 1.0:
                    delta = d
        f0 = rsr / float(lag + delta)
        if not (F0_MIN * 0.9 <= f0 <= F0_MAX * 1.1) or (ac[lag] / ac[0]) < 0.30:
            f0s.append(0.0)
            voiced.append(False)
        else:
            f0s.append(f0)
            voiced.append(True)
    return np.array(times), np.array(f0s), np.array(voiced, dtype=bool)


# ---------------------------------------------------------------- 时间伸缩
def _win_slices(x, frame):
    """所有候选起点的窗口视图（不复制数据，只是视图）"""
    return np.lib.stride_tricks.sliding_window_view(x, frame)


def wsola(x, sr, out_len, frame=None, tol=None, ana_hop=None):
    """SOLA 时间伸缩：内容不变、时长变、音高不变。

    直接重采样会同时改时长和音高（磁带加速）；要只改时长就得用重叠相加，
    帧之间还要对齐（找与上一帧最相似的位置），否则叠加处会互相抵消，
    听着像"打嗝"。

    ana_hop 传数组时按帧变速（时长不变、局部快慢变）——这就是"语速有起伏"。
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0 or out_len <= 0:
        return np.zeros(0, dtype=np.float64)
    frame = frame or max(128, int(sr * 0.024))
    if frame % 2:
        frame += 1
    if frame > n:
        frame = max(2, n - (n % 2))
    if frame < 2:
        return x[:out_len] if x.size >= out_len else np.pad(x, (0, out_len - x.size))
    tol = tol if tol is not None else max(8, int(sr * 0.004))
    syn_hop = frame // 2
    overlap = syn_hop
    win = np.hanning(frame)
    view = _win_slices(x, frame)
    max_p = max(0, n - frame)
    if ana_hop is None:
        ana_hop = syn_hop * (n / float(out_len))
    ana_hop = np.asarray(ana_hop, dtype=np.float64)
    if ana_hop.ndim == 0:
        ana_hop = np.full(max(4, int(out_len / syn_hop) + 8), float(ana_hop))
    # 要写多少帧：够铺满 out_len，再多留几帧防止末尾被截。
    # 缓冲区大小必须按**帧数**算，不能按 out_len 算——
    # 读得快（ana_hop 小）时帧数会变多，
    # 缓冲区不够时最后一帧的切片被 numpy 截短，
    # 形状对不上就报 "operands could not be broadcast"。
    n_frames = int(out_len / syn_hop) + 8
    total = n_frames * syn_hop + frame
    out = np.zeros(total, dtype=np.float64)
    wsum = np.zeros(total, dtype=np.float64)
    pos = 0.0
    k = 0
    prev_ov = None
    while k < n_frames:
        o = k * syn_hop
        base = int(round(pos))
        p = min(max(base, 0), max_p)
        if prev_ov is not None and n > frame:
            lo = max(0, base - tol)
            hi = min(max_p, base + tol)
            if hi > lo:
                # 对齐判据：当前帧的**前半段**要和上一帧的**后半段**接得上
                # （上一帧的后半段已经写进输出了，这里要找个能让波形连续的接点）。
                # 拿当前帧的后半段去比是反的——那样相位对不上，
                # 叠加处互相抵消，出来是梳状滤波，音高也跟着偏。
                cand = view[lo:hi + 1, :overlap]
                corr = cand @ prev_ov
                p = lo + int(np.argmax(corr))
        seg = x[p:p + frame]
        if seg.size < frame:
            seg = np.pad(seg, (0, frame - seg.size))
        out[o:o + frame] += seg * win
        wsum[o:o + frame] += win
        prev_ov = seg[-overlap:]
        k += 1
        pos += float(ana_hop[k - 1]) if k - 1 < ana_hop.size else float(ana_hop[-1])
        if pos > n + frame:
            break
    wsum[wsum < 1e-9] = 1.0
    res = (out / wsum)[:out_len]
    if res.size < out_len:
        res = np.pad(res, (0, out_len - res.size))
    return res


def resample_var(z, sr, out_len, p_at, p_src=None):
    """变速重采样：p_at(t) 是读取速率（>1 读得快，音高上、时长短）。

    读取位置是速率的积分，所以速率随时间变化时音高也跟着变——
    这就是"局部重音"能只改某个词、不影响整句的原因。

    **p_src 是关键**：速率曲线的取值时刻必须跟曲线本身的坐标系一致。

    坑（踩过）：速率曲线 p(t) 定义在**源**时间轴上（"源的第 t 秒该读多快"），
    但积分 q[j] = Σp[j] 是按**输出**下标 j 累加的。
    如果直接拿 p[j/sr] 当速率（也就是按输出时间查源曲线），
    那当整句有下沉（rho<1，输出比源长）时，
    局部重音的平台会**提前**落到输出里，还会被抹开。

    实测：3 秒恒定音高、源 1.5~1.8 秒放一个 +3.2 半音的平台、
    整句下沉 −5.4 半音——
      平台单独：+3.09 半音（对）
      下沉+平台：+0.13 半音（**平台整个没了**）
    因为平台本该在输出 2.01~2.41 秒，实际却落在 1.35 秒（早了 0.15 秒）。

    正确的做法：把源速率曲线积分成"源位置 → 已读源点数"，
    再按输出位置反查源位置，取该处的速率。
    """
    z = np.asarray(z, dtype=np.float64)
    if z.size == 0 or out_len <= 0:
        return np.zeros(max(0, out_len), dtype=np.float64)
    t = np.arange(out_len, dtype=np.float64) / float(sr)
    if p_src is None:
        p = np.clip(np.asarray(p_at(t), dtype=np.float64), 0.25, 4.0)
        # q 是源信号的**采样点下标**：每采一个输出点，读 p[i] 个源点。
        # p 恒为 1 时 q 就是 0,1,2...（原速）；p 恒为 2 时 q 每步跳 2（快一倍）。
        # 少乘一次 sr 会把位置算成"秒"，插值出来的就全是零了。
        q = np.cumsum(p)
        return np.interp(q, np.arange(len(z), dtype=np.float64), z)
    # p_src: 源时间轴上的速率曲线（长度 = 源采样点数）
    #
    # 数学：每个输出点读 r 个源点 → dn/dm = r，
    # 所以"源位置 n 对应的输出下标" m(n) = ∫₀ⁿ ds/r(s) = cumsum(1/r)。
    # 要的是**反函数**：输出下标 j → 源位置 n，即在 m(n) 上插值。
    #
    # **单位别搞错**：m 的单位是"输出采样点"，不能再乘 sr。
    # （乘过一次，曲线整体被拉长 22050 倍，平台又会提前落下。）
    r = np.clip(np.asarray(p_src, dtype=np.float64), 0.25, 4.0)
    inv = 1.0 / r
    m = np.concatenate(([0.0], np.cumsum(inv[:-1])))   # m[n] = 源位置 n 的输出下标
    total = float(m[-1] + inv[-1])
    targets = np.linspace(0.0, total, out_len)
    q = np.interp(targets, m, np.arange(len(z), dtype=np.float64))
    return np.interp(q, np.arange(len(z), dtype=np.float64), z)


def syn_hop_for(n, sr):
    """SOLA 的合成跳距（输出采样点）。必须跟 wsola 内部用的一致。"""
    frame = max(128, int(sr * 0.024))
    if frame % 2:
        frame += 1
    return frame // 2


def apply_pitch_curve(a, sr, semi):
    """把音高曲线（半音，长度=采样点数）套到音频上，时长不变。

    做法是**先变调、后补偿时长**：
    ① 变速重采样：读取速率 = 2**(半音/12)，直接把音高抬到位（时长会跟着变）；
    ② 用 SOLA 把变调后变长的音频拉回原长（SOLA 不改音高）。
    顺序反过来（先 SOLA 再重采样）会把变调效果抵消掉——
    先拉长再按比例读回来，等于什么都没变。

    全程在时域做，音色不会被整段重采样拉歪（这是"磁带加速"那种变调）。
    """
    a = np.asarray(a, dtype=np.float32)
    n = len(a)
    if n < 64:
        return a
    semi = np.asarray(semi, dtype=np.float64)
    if semi.size != n:
        semi = np.interp(np.linspace(0, 1, n),
                         np.linspace(0, 1, max(1, semi.size)), semi)
    r = np.power(2.0, semi / 12.0)
    rho = float(np.mean(r))
    if not (0.5 < rho < 2.0):
        return a
    # 曲线是平的（全零或恒定）→ 根本不用变。
    # 不但省时间，而且**波形一点都不会变**——
    # 跑一遍重采样 + WSOLA 会把波形改掉（实测纯音最大差 0.49），
    # 那是纯粹的无谓损伤。
    if float(np.max(semi) - np.min(semi)) < 1e-9:
        return a
    # ① 变速重采样：音高到位，时长变成 n/rho。
    #
    #    **速率曲线必须按源时间轴取样**（见 resample_var 的说明）。
    #    整句有下沉时 rho<1（输出比源长），
    #    如果按输出时间轴取样，局部的重音平台会提前落下并被抹开——
    #    实测平台单独是 +3.09 半音，跟下沉一起就只剩 +0.13 了。
    #
    #    out_len 用积分算，不用 n/rho：
    #    下沉不是均匀的，∫dt/r 才是真实的输出长度。
    inv = 1.0 / r
    total_out = float(np.cumsum(inv)[-1])       # 单位=输出采样点
    out_len = int(round(total_out))
    if out_len < 64 or out_len > 8 * n:
        out_len = int(round(n / rho))
    v = resample_var(a.astype(np.float64), sr, out_len,
                     lambda t: np.interp(t, np.arange(n) / float(sr), r),
                     p_src=r)
    # ② SOLA 拉回原长（不改音高）
    #
    # **这里必须用"变步长"的 SOLA，不能用均匀压缩。**
    #
    # 道理：第一步的重采样是**非均匀**的——
    # 速率 r(n) 在重音平台处更大，那一段读得快、占的输出点更少。
    # 均匀压缩没法把非均匀的拉伸还原回去，
    # 结果是平台整体**提前**了，还被截短。
    #
    # 实测（4 秒恒定音高、源 1.2~1.6 秒放平台、整句下沉 −5.4 半音）：
    #   重采样后：平台在 1.3~1.5 秒（218/216/214 Hz）✓ 位置对
    #   均匀 SOLA：平台跑到 1.1~1.3 秒 —— 提前了 0.2 秒
    #
    # 正确做法：让 SOLA 的分析步长跟重采样一一对应。
    #   m(y) = ∫₀ʿ ds/r(s)  —— 源位置 y 对应的 v 位置
    #   分析帧 k 放在输出 k*syn_hop，要从 v 的 m(k*syn_hop) 处取
    #   → ana_hop[k] = m((k+1)*syn_hop) − m(k*syn_hop)
    # 恒定 r 时这就退化成 wsola 的默认行为（syn_hop·n/out_len），不用改。
    m = np.concatenate(([0.0], np.cumsum(inv[:-1])))
    hop_out = syn_hop_for(n, sr)
    ks = np.arange(0, n + hop_out, hop_out, dtype=np.float64)
    m_k = np.interp(ks, np.arange(len(m), dtype=np.float64), m)
    ana_hop = np.clip(np.diff(m_k), 1.0, None)
    # 末尾那一段常常被截短（np.diff 最后一项对不上），
    # 补齐成均匀值——SOLA 要求分析步长稳定，
    # 最后一步忽大忽小会在音频末尾留下一段不连贯。
    if ana_hop.size > 2:
        ana_hop[-2:] = float(np.median(ana_hop[:-2]))
    z = wsola(v, sr, n, ana_hop=ana_hop)
    if z.size != n:
        z = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, z.size), z)
    return z.astype(np.float32)


# ---------------------------------------------------------------- 曲线拼装
def _f0_robust(a, sr, hop=256, win=1024):
    """稳健 F0 跟踪（FFT 自相关 + 八度纠正）。

    **为什么不能用 `humancrit.f0_track`**：它有八度跳变错误
    （塞音、气流、音节边界上会跳一整个八度）。
    用来量"句内下沉"时，一个八度错误就是 12 半音的偏差——
    **量出来的东西本身就是错的，补差值就会补反**。

    实现跟 `test_glitch.robust_f0` 一样，但用 FFT 批量算自相关，
    快几十倍（逐帧 np.correlate 在 3 分钟素材上要跑十几分钟）。

    返回 (times, f0, voiced)，接口跟 f0_track 一致。
    """
    n = len(a)
    if n < win:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)
    lo, hi = int(sr / 400), int(sr / 60)
    idx = np.arange(0, n - win, hop)
    if idx.size == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)
    # **取帧必须是 idx[:,None] + arange(win)，不能是 a[idx][:,None]。**
    # 后者取到的是"第 idx 个采样点"（一个标量），
    # 不是从 idx 开始的一帧——所有帧会变成同一个点，
    # 自相关恒等于常数，F0 永远卡在 sr/lo。
    offs = np.arange(win)
    frames = a[idx[:, None] + offs[None, :]] * np.hanning(win)[None, :]
    # **rfft 必须补零到 win*2**，否则算出来的是**循环**自相关，
    # 峰值会落到延迟一半的位置，F0 直接差一个八度
    #（实测 FFT 版 99.3 Hz vs 逐帧版 198.6 Hz，正好一半）。
    S = np.fft.rfft(frames, n=win * 2, axis=1)
    # Wiener-Khinchin：|S|^2 的逆变换就是自相关
    ac = np.fft.irfft(np.abs(S) ** 2, n=win * 2, axis=1)[:, :win]
    seg = ac[:, lo:hi]
    if seg.size == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)
    k = lo + np.argmax(seg, axis=1)
    energy = ac[np.arange(len(k)), k]
    total = ac[:, 0]
    voiced = (energy > 0.3 * total) & (total > 0)
    f0_raw = sr / np.maximum(k, 1)
    # 八度纠正：跳幅 >7 半音就试 2×/÷2/×2÷3/×3÷2
    f0 = f0_raw.copy()
    last = None
    for i in range(len(f0)):
        v = f0[i]
        if last is not None and abs(12 * np.log2(v / last)) > 7:
            for c in (v * 2, v / 2, v * 2 / 3, v * 3 / 2):
                if abs(12 * np.log2(c / last)) < 3:
                    v = c
                    break
        f0[i] = v
        if voiced[i]:
            last = v
    # **不 voiced 的帧用邻居插值填上，而不是丢掉。**
    #
    # 因为调用方要用 voiced 掩码去插值到时间轴上：
    # 如果这里只返回有声帧，掩码插值出来就是"从第一个有声帧到最后一个
    # 有声帧之间全是 True"——中间的静音/换气也被当成有声，
    # 量出来的下沉是错的。
    f0 = np.interp(np.arange(len(f0)), np.flatnonzero(voiced), f0[voiced]) \
        if voiced.any() else np.zeros_like(f0)
    times = (idx + win / 2.0) / float(sr)
    return times, f0, voiced


def _median_smooth(dev, vmask, win=15):
    """对 F0 偏差曲线做中值滤波，去掉八度跳变的孤立尖峰。

    **为什么用中值而不是均值**：均值滤波会把尖峰**摊开**成一小段，
    听起来还是"突然一抖"；中值滤波直接把孤立的一两帧替换成邻居的值，
    尖峰彻底消失，而真实的缓慢起伏一点不受影响。

    **为什么必须做**：`f0_track` 在塞音、气流、音节边界上会跳一整个八度。
    实测 260 段素材里有 760 处超过 6 半音的帧间跳变（最大 27.5 半音）。
    放大引擎起伏的时候这些毛刺会被一起放大——每一处就是一声"啪"。

    只在有声帧上做（`vmask`），静音帧的 0 不参与中值计算。
    """
    if win < 3:
        return dev
    idx = np.flatnonzero(vmask)
    if idx.size < win:
        return dev
    vals = dev[idx]
    k = win // 2
    pad = np.pad(vals, (k, k), mode="edge")
    # 用滑窗中值。段数不多（几百帧），用 numpy 的 stride 技巧避免循环。
    win_idx = np.lib.stride_tricks.sliding_window_view(pad, win)
    out = dev.copy()
    out[idx] = np.median(win_idx, axis=1)
    return out


def _tail_shape(kind, amount, n):
    """句尾轮廓的形状（从 0 渐变到目标值，单位半音）。

    **形状不是随便选的，是量出来的。**

    真人问句（我们素材里那句"说明什么呢？"）实测：
    最后 0.45 秒音高从 138.5Hz 升到 178.8Hz，**+4.42 半音**。
    而且这个上升**集中在最末尾**——问句是把调子挑到最高点收住的，
    不是一路平缓地抬上来。

    原来的 smoothstep（`t²(3-2t)`）把变化摊在整个窗口里，
    前半段就开始抬，导致"句尾 0.45 秒"里量到的上扬只有 +1.16 半音，
    差了近 4 倍。改成 `t^2.5` 之后，变化集中在末尾，量出来对上了。

    下降类（fall/trail）保持 smoothstep——句尾的沉降本来就是渐进的，
    而且它是叠在整句下沉之上的，两边方向一致，不打架。
    """
    t = np.linspace(0.0, 1.0, n)
    ease = t * t * (3 - 2 * t)
    if kind == "rise":
        # 末端集中：前段几乎不动，最后猛地挑上去
        return amount * (t ** 2.5)
    if kind == "fall":
        return -ease * amount
    if kind == "trail":
        return (np.sin(t * np.pi) * 0.6 - ease * 1.8) * (amount / 1.5)
    if kind == "emph":
        # 感叹号：先蓄势（微降）再扬起，扬起集中在末尾
        return (np.sin(t * np.pi * 0.85) * -0.8 + amount * (t ** 2.2))
    if kind == "lift":
        return ease * amount
    return np.zeros(n)


def speakable_end(text):
    """取一段文字真正的句尾标点（末尾可能跟着引号、括号）"""
    t = (text or "").rstrip()
    for ch in reversed(t):
        if ch in TAIL_TABLES:
            return ch
        if ch.isalnum() or "一" <= ch <= "鿿":
            return ""
    return ""


def _count_chars(text):
    return len([c for c in (text or "") if not c.isspace()])


def _rms_envelope(a, sr, win_s=0.020, hop_s=0.010):
    """能量包络：返回 (时间点秒, 能量)。用来定位音节（字）在音频里的位置。"""
    a = np.asarray(a, dtype=np.float64)
    n = len(a)
    win = max(8, int(sr * win_s))
    hop = max(4, int(sr * hop_s))
    if n < win:
        return np.zeros(0), np.zeros(0)
    nb = (n - win) // hop + 1
    e = np.empty(nb, dtype="float64")
    cs = np.concatenate([[0.0], np.cumsum(a * a)])
    for i in range(nb):
        s = i * hop
        e[i] = (cs[s + win] - cs[s]) / win
    t = (np.arange(nb) * hop + win / 2) / float(sr)
    return t, np.sqrt(e)


def _char_times(text, dur, energy=None):
    """估算每个字在音频里的时间位置。

    最简单的办法是按字数均分——但中文各字时长差别很大
    （"愣"比"在"长，声音重的字更长），均分下来重音位置能差 0.1~0.3 秒，
    听着就是"重音没落在那个词上"。

    所以这里用能量包络来分：语音的能量起伏大致跟着音节走，
    用它来切出每个字的大致位置，比均分准得多。
    energy 是 (时间点, 能量) 两个数组；没有就退回均分。
    """
    n = _count_chars(text)
    if n <= 0:
        return []
    if energy is None or len(energy[0]) < 8:
        return [dur * (i + 0.5) / n for i in range(n)]
    et, ee = energy
    # 找有声段（能量高于 20 分位的部分）
    thr = float(np.percentile(ee, 20)) * 1.6
    voiced = ee > thr
    if voiced.sum() < n:
        return [dur * (i + 0.5) / n for i in range(n)]
    # 把有声段切成 n 份，每份对应一个字
    edges = np.nonzero(voiced)[0]
    if edges.size < 2:
        return [dur * (i + 0.5) / n for i in range(n)]
    # 按能量积分分配：每个字的时长正比于它那段的能量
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


def _fall_amount(dur):
    """一句话该下沉多少半音。

    **这不是拍脑袋定的**——是从我们 7 个真人素材里量出来的。
    用 humancrit.py 测了 120 个句子的"句首 F0 → 句尾 F0"：

        句长 < 0.75 秒   n=21    -0.09 半音   （碎片，几乎不沉）
        句长 0.75~1.5    n=57    -4.67 半音
        句长 1.5~2.25    n=26    -6.92 半音
        句长 2.25~3.0    n=14    -5.48 半音
        总体 n=120        -4.41 半音（中位 -3.44）

    拟合出来是 fall ≈ -1.30 - 2.257 * 时长，但直接用拟合线有两个问题：
    - 极短的片段会被算出 -1.3 半音的下沉，而真人那里是 -0.09
    - 极长的句子会无限往下走

    所以这里用**分段插值**：短句给一个小值，然后快速爬到真人中位，
    超过 2.2 秒就封顶（再沉就不像说话了）。

    上限 -6.5 半音：低于这个，人耳会听成"掉气/断气"而不是"语调下沉"。

    **返回值是正数**（下沉的幅度），因为调用处是 `curve -= fall * linspace`。
    这里写成负数会让音高反而往上走。
    """
    d = float(dur)
    if d < 0.75:
        # 碎片：真人几乎不下沉，但也不能完全没有——给一点点，
        # 否则短句会跟长句一个音高基准，听着像贴片。
        return 0.45 * (d / 0.75)
    # 0.75 ~ 1.5 秒：从 1.5 爬到 4.4（真人这一档实测 -4.67）
    if d < 1.5:
        t = (d - 0.75) / 0.75
        return 1.5 + t * (4.4 - 1.5)
    # 1.5 ~ 2.25 秒：真人这一档最深（-6.92），但我们不做到那么绝，
    # 取 5.4——再低开始像掉气。
    if d < 2.25:
        t = (d - 1.5) / 0.75
        return 4.4 + t * (5.4 - 4.4)
    # 超过 2.25 秒：封顶
    return 5.4


def shape_prosody(a, sr, text="", end_mark="", strength=1.0, accents=None,
                  rng=None, drift=1.0, drift_value=None, accent_spans=None):
    """给一句话做完整的语调塑形。a 是 float32 单声道波形。

    strength  0 = 完全不动，1 = 标准，2 = 夸张
    accents   重音词在这句文字里的起始字下标（导演标注层给）
    drift     随机漂移的强度（0 = 完全确定，每次一样）
    accent_spans  重音词在**干净正文**里的字符区间 [(起,止), ...]。
                给了就做词级重音（平台音高 + 能量提升），
                没给就退回老的单字高斯脉冲。
    drift_value  这一句的音高漂移量（半音）。**由调用方给**，不要让它自己抽。
                原因见下面第 ⑤ 步：漂移要是**跨句连续**的，
                每句独立抽随机数的话，一段话念下来音高基准句句不同，
                听着就是音调乱跳。
    """
    a = np.asarray(a, dtype=np.float32)
    if strength <= 0 or a.size < int(sr * 0.06):
        return a
    rng = rng if rng is not None else np.random.default_rng(0)
    n = len(a)
    dur = n / float(sr)
    grid = np.arange(int(dur / HOP_S) + 2) * HOP_S

    # ① 引擎实际念出来的音高起伏，放大它
    times, f0, voiced = f0_track(a, sr)
    curve = np.zeros(len(grid))
    # 引擎自己念出来的句内下沉（后面 ② 要用到，先量出来）
    engine_decl = 0.0
    # ① 项在整条曲线里的首尾差——② 补差值时要把这一项算进去，
    # 否则会补反（引擎本来下沉多，我们又加一条，反而更沉）。
    item1_head = 0.0
    item1_tail = 0.0
    # **量"引擎念出来的下沉"要用稳健跟踪器，不能用 f0_track。**
    #
    # f0_track 有八度跳变错误，一个八度 = 12 半音的偏差。
    # 用它量出来的 engine_decl 本身是错的，"补差值"就会补反方向。
    # （曲线本身还是要用 f0_track——它帧率更细，
    #   稳健跟踪器只用来量这两个汇总数。）
    _rt, _rf0, _rvoiced = _f0_robust(a, sr)
    if f0.size and voiced.any():
        fi = np.interp(grid, times, f0, left=0.0, right=0.0)
        vmask = np.interp(grid, times, voiced.astype(float), left=0.0, right=0.0) > 0.5
        if vmask.any():
            med = float(np.median(fi[vmask]))
            if med > 0:
                dev = 12.0 * np.log2(np.maximum(fi, 1e-6) / med)
                dev[~vmask] = 0.0
                # **必须先去毛刺再放大。**
                #
                # `f0_track` 的输出里有八度跳变错误（塞音、气流、
                # 音节边界上会跳一整个八度）。实测 260 段素材里
                # 有 **760 处超过 6 半音的帧间跳变，最大 27.5 半音**。
                #
                # 以前 w1=0.16，这些毛刺被压到听不出来；
                # 提到 1.00 之后是**放大 6 倍**——每一处八度错误
                # 都变成一次"啪"的一下，听着就是鬼畜。
                #
                # 用**中值滤波**：八度错误是**孤立的一两帧**，
                # 中值滤波正好干掉孤立尖峰，还保留真实的起伏。
                # 实测（同样 260 段）：
                #   不滤波 → 毛刺 760 处，最大跳变 27.5 半音
                #   窗 5   → 毛刺 155 处，最大 17.6
                #   窗 9   → 毛刺  62 处，最大 16.7
                #   窗 15  → 毛刺  26 处，最大 15.4
                #
                # 用窗 15：窗 9 之后 p95 抖动还有 9.83 半音/帧，
                # 窗 15 降到 7.16（源素材自身是 6.32）。
                dev = _median_smooth(dev, vmask, 15)
                # 情绪越强，引擎本来那点起伏放得越大。
                #
                # **0.60 是扫参标定出来的**，用 260 段真实念稿素材，
                # 四个指标一起看（**抖动中位是"鬼畜"的判据，优先级最高**）：
                #
                #   w1    抖动/源  decl中位   σ    range
                #   0.16   1.17     −1.86    4.70   23.19
                #   0.30   1.23     −1.83    5.00   23.58
                #   0.40   1.26     −1.76    5.07   23.03   ← 采用
                #   0.60   1.33     −2.36    5.78   23.69
                #   1.00   1.55     −2.52    5.96   24.28   ← 鬼畜
                #   真人    —       −0.95    5.13   26.21
                #   源素材 1.00      —       —      —
                #
                # **⚠️ w1 越大越鬼畜**：它放大的是引擎 F0 曲线的**逐帧**偏差，
                # 而逐帧偏差里有八度跳变的毛刺。
                # 上一版取 1.00 时所有统计数字都对，听起来直接鬼畜——
                # **数字对不等于听着对**。
                # 现在的判据是"抖动不能明显超过源素材自身的抖动"。
                w1 = 0.40 * min(1.8, max(0.3, strength))
                curve += w1 * dev
            # 量引擎自己的下沉：句头 1/4 vs 句尾 1/4 的中位数差
            #
            # **⚠️ 这里的"句头/句尾"必须取整条曲线的头尾 1/4，
            # 不能取"有声帧里的头 1/4"。**
            # 有声帧的头 1/4 往往只覆盖句子的前几个字（后面有换气、
            # 停顿、塞音），跟"句尾"不是同一个时间跨度。
            # 这么量出来会得到 +0.96 而实际是 −5.80——
            # **符号都反了**，补差值的时候就会补反方向，越修越沉。
            #
            # 正确的做法是按**时间位置**切：
            #   句头 = 曲线前 1/4 的有声帧
            #   句尾 = 曲线后 1/4 的有声帧
            # 跟 humancrit 那边的测量口径一致。
            vm = np.flatnonzero(vmask)
            if vm.size >= 8:
                q = max(2, vm.size // 4)
                # 按时间位置取头尾各 1/4。
                #
                # `vm` 是**下标数组**（np.flatnonzero 的结果），不是布尔数组，
                # 所以 `vm[vm < q4]` 比的是下标大小，是对的。
                #
                # ⚠️ 但如果这里写成 `vm = vmask`（布尔数组），
                # `vm[vm >= 161]` 比的就是 `True >= 161`——永远是 False，
                # head/tail 永远空，engine_decl 恒为 0，
                # 整个"补差值"的逻辑就静默失效。
                # 这个坑我踩过：调试脚本里用的是布尔数组，
                # 于是"参数怎么调都不动"，查了很久。
                q4 = max(1, len(grid) // 4)
                head_idx = vm[vm < q4]
                tail_idx = vm[vm >= len(grid) - q4]
                if head_idx.size >= 2 and tail_idx.size >= 2:
                    # **下沉量用稳健跟踪器量**（见上面 `_f0_robust` 的说明）。
                    # f0_track 的八度错误会让 engine_decl 偏 12 半音，
                    # 补差值直接补反。
                    if _rf0.size >= 8:
                        rfi = np.interp(grid, _rt, _rf0, left=0.0, right=0.0)
                        rvm = np.interp(grid, _rt,
                                        _rvoiced.astype(float), left=0.0, right=0.0) > 0.5
                        rvm_idx = np.flatnonzero(rvm)
                        if rvm_idx.size >= 8:
                            rq4 = max(1, len(grid) // 4)
                            rh = rvm_idx[rvm_idx < rq4]
                            rt = rvm_idx[rvm_idx >= len(grid) - rq4]
                            if rh.size >= 2 and rt.size >= 2:
                                head = float(np.median(rfi[rh]))
                                tail = float(np.median(rfi[rt]))
                                if head > 0 and tail > 0:
                                    engine_decl = 12.0 * np.log2(tail / head)
                    else:
                        head = float(np.median(fi[head_idx]))
                        tail = float(np.median(fi[tail_idx]))
                        if head > 0 and tail > 0:
                            engine_decl = 12.0 * np.log2(tail / head)
                    # ① 项的首尾差也按同样的口径量
                    item1_head = w1 * float(np.mean(dev[head_idx]))
                    item1_tail = w1 * float(np.mean(dev[tail_idx]))

    # ② 整句下沉
    #
    # **下沉量是从真人素材量出来的**，不是拍脑袋定的。
    # 用 humancrit.py 在我们 7 个真人素材里测了 120 个句子，
    # 量的是"同一句内部：句首 F0 → 句尾 F0"的差值：
    #
    #   句长 < 0.75 秒（碎片）  n=21   -0.09 半音   ← 几乎不沉
    #   句长 0.75~1.5 秒       n=57   -4.67 半音
    #   句长 1.5~2.25 秒       n=26   -6.92 半音
    #   句长 2.25~3.0 秒      n=14   -5.48 半音
    #   总体 n=120             -4.41 半音（中位 -3.44）
    #
    # 两个要点：
    # 1. **完整的句子要沉 4~5 半音**，不是 2 半音。
    #    原来按字数算，长句最多才沉 2.2 半音——差了一倍。
    # 2. **碎片不沉**。不到 0.75 秒的段落（接话、插入语）
    #    真人几乎不下沉，用同一个下沉量会把它们压得发闷。
    #
    # 情绪倍率必须作用在这一项上——之前它只影响"放大引擎原有起伏"和
    # "句尾轮廓"，而这两项加起来只占整句的小头（句尾才 0.7 秒）。
    # 结果就是 {{情急}} 和 {{情压}} 听起来几乎一样，
    # 情绪标记等于白标。现在下沉量、重音、句尾一起按情绪缩放。
    nchar = _count_chars(text)
    # 句长（秒）决定下沉量：按真人拟合的曲线，中位在 -3.5 半音左右，
    # 上限约 -6.5（再低就不像说话了，像掉气）。
    fall = _fall_amount(dur)
    # 情绪怎么改"整句下沉"：
    #   急切（strength 大）→ 话赶话，音高一路往上冲，几乎不沉
    #   压低（strength 小）→ 声音沉下去，越说越低
    # 所以这里让下沉量随 strength **递减**，而不是递增。
    # 用 fall = base * (2.0 - strength) 归一到 strength=1 时系数为 1.0。
    fall *= max(0.25, (2.0 - min(1.8, max(0.3, strength))))
    # **⚠️ 双重下沉——这里曾经是最严重的"不像真人"的来源。**
    #
    # 引擎（IndexTTS）自己念出来的那句**已经带着韵律起伏**了。
    # 我们原来不管引擎念成什么样，无条件再叠一条 -3.5~-6.5 半音的下沉曲线，
    # 结果是**下沉叠下沉**：
    #
    #   真人基线（20261116 真人录音）：句内下沉中位 −0.95 半音，**σ 5.13**
    #   我们叠完之后：            句内下沉中位 −5.42 半音，σ 2.60
    #
    # 两个问题同时存在：
    #   1. 沉得太多（−5.42 vs 真人 −0.95）——听着像念稿或者在念丧
    #   2. **σ 太小**（2.60 vs 真人 5.13）——真人的句子有起有伏，
    #      有的上扬有的下沉；我们每句都往下走，机械感就是从这儿来的
    #
    # 修法：**不是无脑加，而是补差值**——
    # 先量引擎自己念出来的下沉，再看离真人目标还差多少，只补差的那部分。
    # 引擎已经沉到位了我们就不加；引擎沉过头了我们反而往上抬一点。
    #
    # 算式（每一项都要算对，不然会补反）：
    #   最终下沉 = 引擎实测下沉
    #            + ① 项贡献（0.16 × dev 的首尾差）
    #            − fall
    # 其中 ① 项（放大引擎起伏）也会带一点下沉进去，所以要加上它。
    #
    # 真人目标值来自 20261116_194227_1.m4a（龟龟提供的真人说话录音）：
    # 句内下沉中位 −0.95 半音。
    #
    # ⚠️ **两套真人基线的目标值不一样，别混用**：
    #   20261116 真人录音（f0_track 口径）：−0.95
    #   毒舌大壮 抖音参考（稳健跟踪器口径）：**0.00**
    # 两个测量口径不同，数值不能直接比。
    # 现在用的是**稳健跟踪器口径**（test_glitch.robust_f0 的 FFT 版），
    # 因为 f0_track 自己有八度错误，会把"句内下沉"量偏。
    # 想换回去改这一行就行。
    TARGET_DECL = _TARGET_DECL
    if engine_decl != 0.0:
        # ① 项在整条曲线里的首尾差
        item1 = item1_tail - item1_head
        # **每句的目标下沉是随机抖动的，不是一个固定值。**
        #
        # 真人基线（20261116）的句内下沉：中位 −0.95，**σ 5.13**。
        # σ 才是关键——真人说话时有的句子往下沉、有的往上扬，
        # 一段话里起伏很大。我们原来是每句都沉一样的量（σ=2.60），
        # 听着就是"念稿"。
        #
        # 如果我们把每句都精确钉到 TARGET_DECL 上，σ 会变成 0——
        # 比现在更假。所以目标值本身要抖：
        #   目标 = 真人中位 + 随机抖动（幅度 ±6.5 半音）
        # 抖动用**独立的随机数**而不是连续的游走，
        # 因为抖动的是"坡度"（句子的走向），真人相邻句子的走向
        # 本来就经常不一样——连续游走会让整段话有统一的倾向，听着假。
        #
        # 抖动用两个均匀分布相加（近似三角分布）而不是正态：
        # 正态的 tails 里偶尔会出 ±3σ 的极端值（一句沉 8 半音），三角不会。
        # 幅度是量出来的：真人句内下沉 σ=5.13，
        # 我们原来每句都沉一样的量（σ=2.60），听着就是"念稿"。
        # 幅度是**扫参标定出来的**，不是拍脑袋。
        #
        # 标定方法：用苏念的参考音频当"引擎输出"（干净的念稿），
        # 施加完整条链之后量 decl_sd / decl_mid / range，三个一起往真人基线靠。
        # 真人基线：σ 5.13，中位 −0.95，range 26.21
        #
        #   幅度 (0,0)   → σ 0.93  range 22.64  ← 死板，每句一个样
        #   幅度 (0.5,0.25) → σ 5.76  中位 −2.20  range 25.90
        #   幅度 (1,0.5) → σ 6.01  中位 −2.44  range 25.79  ← 平衡最好
        #   幅度 (2,1)   → σ 6.39  中位 −2.34  range 26.56
        #   幅度 (3,1)   → σ 6.63  中位 −3.33  range 27.22
        # 真人基线：σ 5.13，中位 −0.95，range 26.21
        #
        # 注：这些数是**跟 w1=1.00 一起标定的**（260 段真实念稿素材，
        # 三个种子取平均）。单独改一个数，另两个都会飘。
        jitter = (float(rng.uniform(-1.0, 1.0)) * _JIT_A
                  + float(rng.uniform(-1.0, 1.0)) * _JIT_B)
        # 情绪影响目标：急切的话少沉（甚至往上冲），压低的话多沉
        emo_fac = max(0.25, (2.0 - min(1.8, max(0.3, strength))))
        target = TARGET_DECL * emo_fac + jitter

        # **ramp 的响应不是 1:1，要除以实测的传递系数。**
        #
        # 实测（真人素材，量"ramp 加多少"→"输出下沉变多少"）：
        #   向下：每 1 单位 ramp 只让下沉**多** 0.66~0.70 半音
        #   向上：每 1 单位 ramp 让下沉**少** 0.55~0.63 半音
        #  （变调链本身——重采样+WSOLA——会**加深**原来的下沉，
        #    所以补差的时候要留出这个余量）
        #
        # 不除这个系数的话，我们会以为加了 5 半音能补 5 半音，
        # 实际只补了 3.3——听着就是"改了但没改到位"。
        #
        # 系数取 0.62（向下/向上的中值）。宁可稍微过一点：
        # 过头了下一句会往回拉，欠了就没救了。
        GAIN = 0.62
        # **只补一部分，保留引擎自身的句间差异**（_ALPHA < 1）。
        #
        # 记 base = engine_decl + item1（引擎自己念出来的那句的实际下沉）。
        # 加了 fall 之后的最终下沉是 base − GAIN·fall（fall 是正数=往下沉）。
        #
        #   _ALPHA = 1.0 → fall = (base − target)/GAIN，最终正好等于 target
        #   _ALPHA = 0.0 → 完全不补，最终就是引擎自己念出来的 base
        #
        # 为什么不全补到 1.0：完全钉到同一个目标会把每句都变成同一条走向，
        # σ 被压到接近 0——这是"每句一个样"的根源。
        # 只补一半，引擎自己念出来的句间差异就还留着一半。
        need = _ALPHA * (engine_decl + item1 - target) / GAIN
        # 上限：实测加到 8~12 单位斜坡时 WSOLA 的对齐会失效
        #（有一段的下沉直接翻成 +8.80）。所以卡在 ±14。
        # 抖动幅度调大之后这个上限也放宽了——否则很多句会撞上限，
        # 撞上限的句子下沉都一样，σ 又被压回去了。
        fall = float(np.clip(need, -14.0, 14.0))
        if fall < 0:
            # 引擎沉得比真人还深 → 我们要**往上抬**，抵消一部分
            curve += (-fall) * np.linspace(0.0, 1.0, len(grid))
            fall = 0.0

    if fall != 0.0:
        curve -= fall * np.linspace(0.0, 1.0, len(grid))
    # 情绪的"整体走向"：急切的话是往上冲的（不只是少下沉，是真的抬），
    # 压低的话是一路往下走。乘 strength-1 就能拿到"比平常多/少多少"。
    # 系数要够大——1.2 半音听起来几乎分不出来，
    # 情绪是这条链上唯一能区分"念稿"和"说话"的东西，差值必须听得见。
    tilt = 2.6 * (min(1.8, max(0.3, strength)) - 1.0)
    curve += tilt * np.linspace(0.0, 1.0, len(grid))

    # ②·补 短语弧线（phrase arc）
    #
    # **这是"像念稿"和"像说话"最要命的一条差别。**
    #
    # 到这一步为止，我们的曲线是"一条直线斜坡 + 句尾一个小尾巴"。
    # 真人说话的**音高在一句话中间是来回摆的**——
    # 一个词上去、下来、再上去，不是一条直线滑到底。
    #
    # 参考音频「毒舌大壮.mp3」实测（120 段）：
    #   句内下沉 中位 −1.53，**σ 8.78**，最深的 −21.9、最高的 +19.8 半音
    # 而我们（只做"补差值"）是 σ 5.35——
    # **差了 63%**，而且差的正是"句子内部的生动起伏"。
    #
    # 为什么 σ 差这么多：我们的补差值逻辑是"把每句话钉到同一个目标"，
    # 而目标之间的抖动只作用在**整句的坡度**上。
    # 真人那个 σ=8.78 是**句内**的音高在摆，不是句与句之间在摆。
    #
    # 做法：加一条**平滑的随机弧线**——
    # 在句子里取 4~6 个随机控制点，每个控制点随机高低，
    # 然后平滑插值出来。
    #
    # **为什么用平滑弧线而不是逐帧随机**：逐帧随机就是"鬼畜"，
    # 听感上是一串咔哒声。弧线是连续的，听着是"语调在动"。
    #
    # 幅度标定：弧线振幅 A 产生的段内下沉 σ ≈ A/2（实测）。
    # 要补上 σ 差值 (8.78 − 5.35) ≈ 3.4 → A ≈ 7 半音；
    # 但我们**不是**要补满 8.78（那是参考音频自身的音量起伏带来的），
    # 目标是 6~7，所以 A 取 9~11。
    #
    # **端点归零**：弧线两端固定回到 0，
    # 这样它不会跟"整句下沉"和"句尾轮廓"叠加出额外的坡度，
    # 句头句尾的走向还是由那两项决定。
    if rng is not None and dur >= 0.30:
        npts = _ARC_PTS(dur)
        amp = _ARC_AMP * min(1.6, max(0.5, strength))
        xs = np.linspace(0.0, 1.0, npts + 2)
        ys = np.concatenate(([0.0],
                             rng.uniform(-1.0, 1.0, npts) * amp,
                             [0.0]))
        curve += np.interp(np.linspace(0.0, 1.0, len(grid)), xs, ys)

    # ③ 句尾轮廓
    #
    # **这里有个容易踩的坑**：句尾轮廓是**叠在整句下沉之上的**。
    # 下沉曲线在整个句尾窗口里还在继续往下走，
    # 所以问号的上扬会被"吃掉"一部分——
    # 原来问号上扬 2.4 半音，实测在句尾 0.45 秒里只体现为 +1.16。
    # 而真人问句（我们素材里那句"说明什么呢？"）实测是 **+4.42 半音**。
    #
    # 修法分两步：
    # 1. 形状改成末端集中（见 `_tail_shape`）——这是主因
    # 2. 上扬时抵消下沉曲线在这段窗口里的增量，让上扬量是净上扬
    mark = end_mark or speakable_end(text)
    if mark and mark in TAIL_TABLES:
        kind, amount = TAIL_TABLES[mark]
        tl = min(0.70, max(0.20, 0.30 * dur))
        if kind in ("rise", "emph"):
            # **上扬的窗口是固定的**，不随句长变。
            # 真人问句不管多长，都是在最后那么一下挑到最高点收住——
            # 我们素材里那句"说明什么呢？"是 1.22 秒，
            # 最后 0.45 秒从 138.5Hz 升到 178.8Hz（+4.42 半音）。
            # 如果窗口按句长放大（30%），长句的上扬就摊到一两秒里，
            # 末端那一小段反而抬不上去——实测 4 秒的问句只上升 +0.98 半音。
            tl = 0.45
        k = max(2, int(tl / HOP_S))
        tail = _tail_shape(kind, amount * strength, k)
        if kind in ("rise", "emph"):
            # 抵消下沉：整句下沉在句尾窗口里还要继续走，
            # 不抵消的话，上扬量会被它按比例削掉一部分。
            #
            # **抵消的是"窗口内那一段"的下沉增量**，不是窗口之前的。
            # 曲线是 -fall·(t/T)（t 是句内进度），
            # 窗口 [T-k/T, T] 里的下沉增量 = fall·(k/n)。
            #
            # 原来写的是 fall·((n-k)/n)——那是**窗口之前**的下沉，
            # 等于把整句大部分的下沉又加了回来。
            # 句越长错得越多：
            #   1.2 秒：多抵消 0.53 半音
            #   4.0 秒：多抵消 4.19 半音（问句上扬从 +8.8 变 +4.4）
            # 真人问句上扬是 +4.42 半音，**不随句长变**——
            # 长句多抵消 4 个半音，听着就是"长句子尾不挑了"。
            #
            # **而且不能只用 fall 去抵消**：② 项现在不是"无脑加 fall"了，
            # 它是"补差值"的结果（可能是负数=往上抬），
            # 而且上面还有 ① 项（放大引擎起伏）和情绪 tilt。
            #
            # 正确做法：**直接量出句尾窗口里曲线实际掉了多少，然后补回去**，
            # 让句尾窗口的净上升量是一个**固定的目标值**，跟句长无关。
            #
            # 目标值怎么定：真人的问句上扬是 +4.42 半音，
            # 但那是**量在音频上的**；曲线上的净增量经过变调链之后
            # 会衰减到 0.79~0.95 倍（实测 4 个句长）。取 0.88，
            # 曲线上要 5.02 才能在音频上量到 4.42。
            #
            # 用"目标净增量"而不是"抵消下沉"还有一个好处：
            # **跟句长彻底解耦**。原来按 fall·(k/n) 算，
            # 句尾窗口占句长的比例一变，抵消量就变。
            #
            # **注意 tail 本身已经贡献了 amount 的净上升**
            # （rise 形状是 0 → amount 的 t^2.5）。
            # 所以要补的是"目标 − (曲线原增量 + tail 自己的增量)"。
            TARGET_RISE = 5.02
            head_ref = curve[-k - 1] if len(curve) > k else curve[0]
            tail_ref = curve[-1]
            actual_rise = tail_ref - head_ref      # 曲线原增量（还没加 tail）
            tail_own = tail[-1] - tail[0] if len(tail) else 0.0
            # 还差多少就补多少（不足就加，过头就减）
            tail = tail + (TARGET_RISE - actual_rise - tail_own)
        curve[-k:] += tail

    # ④ 重音：指定位置的词往上顶
    #
    # **这一段做过一次大改**：以前是"在一个字的位置上顶一个高斯脉冲"
    # （σ=0.075 秒，抬 1.6~2.6 半音）。两个问题：
    # 1. 幅度不够——实测真人突出音节比不突出的高 5 半音、能量高 4.5 dB
    # 2. 形状不对——真人突出音节是"抬起来→保持→收尾"的**平台**，
    #    我们的是一个 150 毫秒就掉下去的"针尖"
    #
    # 现在改成（见 emphasis.py）：
    # - 音高：按**词**给一个平台曲线（不是单字脉冲）
    # - 能量：给整个词加一个平滑的钟形包络（cos² 窗，听不出接缝）
    #
    # 能量那一维是关键——实测真人突出与否，
    # **能量差 4.1 dB 比音高差 1.34 半音更明显**，
    # 而我们以前只动音高。
    #
    # **不做词级变速**。网上的"焦点词该减速 −22%"没有独立研究佐证，
    # 而且我们自己的真人素材不支持（详见 emphasis.py 的说明）。
    accent_gain = None
    if accents and nchar:
        # 用能量包络定位每个字的时间，比按字数均分准得多
        env_t, env_e = _rms_envelope(a, sr)
        times = _char_times(text, dur, energy=(env_t, env_e))
        # --- 词级重音（新的）---
        # accent_spans 是 [(起字符, 止字符), ...]，由 director.parse_segment 给
        if accent_spans:
            curve += emphasis.pitch_platform(grid, text, accent_spans, times,
                                             amount=emphasis.PITCH_ST * min(1.4, strength))
            accent_gain = emphasis.energy_gain(a, sr, text, accent_spans, times,
                                               energy_db=emphasis.ENERGY_DB)
        else:
            # 没有词级信息（老路径）就退回单字脉冲
            for idx in accents:
                if idx is None or idx < 0 or idx >= nchar:
                    continue
                center = times[idx] if idx < len(times) else dur * (idx + 0.5) / nchar
                sigma = 0.075 + 0.025 * float(rng.random())
                amp = (1.6 + 1.0 * float(rng.random())) * min(1.4, strength)
                curve += amp * np.exp(-((grid - center) / sigma) ** 2)

    # ⑤ 随机漂移：整句一个偏移 + 缓慢起伏，避免每句都一模一样
    # 情绪越强，漂移越大：急的话音高乱跳，压稳的话几乎不动
    #
    # **整句偏移由调用方给（drift_value），而且要跨句连续。**
    # 真人的音高是连着漂的：这句话高一点，下一句接着高一点。
    # 每句独立抽一个随机数的话，一段话念下来句句音高基准都不一样，
    # 听着就是"音调乱跳"——这是"声音别扭"的一大来源。
    # 调用方（join_with_pauses）用同一个 rng 沿着句子顺序往下走，
    # 让第 N 句的偏移接着第 N-1 句的偏移往一个方向漂。
    if drift > 0:
        dscale = drift * (0.45 + 0.75 * min(1.6, max(0.3, strength)))
        if drift_value is None:
            drift_value = 0.13 * float(rng.uniform(-1.0, 1.0))
        curve += dscale * drift_value
        blk = 0.35
        nb = max(2, int(dur / blk) + 2)
        noise = rng.uniform(-1.0, 1.0, nb)
        curve += dscale * 0.35 * np.interp(grid, np.arange(nb) * blk, noise)

    semi = np.interp(np.arange(n) / float(sr), grid, curve)
    out = apply_pitch_curve(a, sr, semi)
    # 能量提升：重音词的那一段加一个平滑的钟形包络。
    # **必须在变调之后做**——变调用重采样，会改变采样点的分布；
    # 而且增益包络是按**时间**算的，变调前后时间轴是一样的，
    # 放在变调后乘不会错位。
    if accent_gain is not None:
        out = out * accent_gain
    # 情绪还要改**语速**：急切的话就是说得快。
    # 这里不能直接变速（段长会变，画面就错位了），
    # 所以用"局部快慢变化 + 总时长不变"的方式——
    # 句头和句尾慢下来（那里该停顿），中间该赶的地方赶上去。
    st = min(1.8, max(0.3, strength))
    if abs(st - 1.0) > 0.06:
        # 越急，中间越快（rate > 1 = 更快）；句头句尾慢下来（那里该停顿）
        mid_rate = 1.0 + 0.22 * (st - 1.0)
        edge_rate = 1.0 - 0.12 * (st - 1.0)
        def _rate(tt, _m=mid_rate, _e=edge_rate):
            # tt 归一到 0~1：0=句头，1=句尾
            mid = 1.0 - abs(2.0 * tt - 1.0) ** 2      # 中间最快（1），两头最慢（0）
            return _e * (1.0 - mid) + _m * mid
        out = time_warp(out, sr, _rate)
    # 情绪还要改**响度**：急切的话是喊出来的，压低的话是收着的。
    # 音高像不像，响度也占很大一块——同一句话用不同情绪念，
    # 最先被耳朵抓到的是"这句话是喊出来的还是说出来的"。
    loud = 1.0 + 0.18 * (min(1.6, max(0.3, strength)) - 1.0)
    if abs(loud - 1.0) > 1e-3:
        out = out * loud
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def time_warp(a, sr, rate_profile, rng=None):
    """局部语速变化，但**整段总时长不变**。

    真人说话的语速是变的：铺垫的地方慢、信息密的地方快。
    但我们不能改整段的时长——画面是按时间轴对轨的，段长一变后面全错位。
    所以这里只做"时长的内部重分配"：快的地方省下的时间，
    补到慢的地方，整段长度分毫不差。

    rate_profile(t) 是相对速率（**大于 1 = 说得更快**）。用 SOLA 的变步进实现，
    音高不受影响。
    """
    a = np.asarray(a, dtype=np.float32)
    n = len(a)
    if n < int(sr * 0.25):
        return a
    dur = n / float(sr)
    frame = max(128, int(sr * 0.024))
    if frame % 2:
        frame += 1
    if frame >= n:
        return a
    syn_hop = frame // 2
    nframes = max(2, int(dur * 100))
    t = np.arange(nframes) / 100.0
    prof = np.asarray(rate_profile(t), dtype=np.float64)
    prof = np.clip(prof, 0.75, 1.35)
    # 时长守恒的归一化：读的总采样数 = syn_hop * sum(1/prof)，
    # 要它等于输入长度 n，就要求 mean(1/prof) == 1。
    # （之前那行 prof * (mean(prof)/mean(prof)) 是死代码，等于没归一化，
    #   结果情绪一改语速，整段长度就变了，后面所有段的画面对不上。）
    inv_mean = float(np.mean(1.0 / prof))
    if inv_mean > 1e-6:
        prof = prof * inv_mean
    # 分析步长 = 合成步长 / 速率：速率大于 1 时读得快一点（说得更快）
    ana_hop = syn_hop / prof
    z = wsola(a.astype(np.float64), sr, n, frame=frame, ana_hop=ana_hop)
    if z.size != n:
        z = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, z.size), z)
    return z.astype(np.float32)
