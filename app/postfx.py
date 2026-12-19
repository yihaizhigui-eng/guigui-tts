# -*- coding: utf-8 -*-
"""后期链：把拼好的音频做成"录下来的"，而不是"算出来的"。

配音的每个字都是单独合成的，再拼起来——这一步之后声音是"干的"：
没有房间、没有动态、段与段之间是硬接的。真人的录音没有一条是这样的。

这一层做四件事：

1. 房间感（混响）：一点很短的小房间混响，湿声比干声低 20dB 上下。
   干声听上去像在真空里念词，加一点点空间立刻就不一样了。
   混响是自己用衰减噪声冲激响应做的（不需要额外装库），而且冲激响应
   从**这个声音自己的素材**里采——用真人房间的混响才搭得上。

2. 动态：真人说话时音量有起伏（重点响、气口轻），
   合成音被压得太平。用慢速压缩把过响的地方压下去、安静的地方提上来，
   但保留一点自然起伏（不要压成一条直线，那更假）。

3. 段间交叉淡化：每段末尾留 15~25 毫秒的自然衰减，段与段用 10~20 毫秒
   交叠过渡，不要硬拼（硬拼会有咔哒声，也像一段段拼起来的）。

4. 结尾：留一点自然的收尾，不要戛然而止。
"""
import numpy as np


# ---------------------------------------------------------------- 混响
def make_ir(sr, room_s=0.18, decay=3.0, seed=None, damp=0.55):
    """生成一个小房间的脉冲响应（指数衰减噪声）。

    room_s  混响尾巴长度（秒）。0.15~0.25 是"小房间/closet"的感觉，
            再长就像教堂了。
    decay   衰减速度，越大尾巴越短。
    damp    高频衰减量（0=不吸收高频，像瓷砖房；1=全吸收，像卧室/地毯）
    """
    rng = np.random.default_rng(seed)
    n = max(8, int(sr * room_s))
    t = np.arange(n) / float(sr)
    ir = rng.standard_normal(n) * np.exp(-t * decay)
    # 直接到达声（不经过反射的那一下）要最强
    ir[0] += 1.0
    # 高频吸收：简单的单极点低通
    if damp > 0:
        a = float(np.clip(damp, 0.0, 0.95))
        for i in range(1, n):
            ir[i] = ir[i] * (1 - a) + ir[i - 1] * a
    ir /= (np.sqrt(np.sum(ir * ir)) + 1e-9)
    return ir.astype("float32")


def convolve_room(a, sr, ir, wet_db=-22.0):
    """给音频加房间感。湿声比干声低 wet_db 分贝。

    用频域乘法（FFT 卷积）而不是逐点卷积：冲激响应有 0.2 秒长，
    逐点卷积对一段 10 分钟的稿子慢到不能用。
    """
    a = np.asarray(a, dtype="float32")
    if a.size == 0 or ir is None or not len(ir):
        return a
    n = len(a) + len(ir) - 1
    nfft = 1
    while nfft < n:
        nfft <<= 1
    A = np.fft.rfft(a, nfft)
    I = np.fft.rfft(ir, nfft)
    w = np.fft.irfft(A * I, nfft)[:len(a)]
    wet = float(np.sqrt(np.mean(w * w))) or 1e-9
    dry = float(np.sqrt(np.mean(a * a))) or 1e-9
    g = (10 ** (wet_db / 20.0)) * (dry / wet)
    return (a + w * g).astype("float32")


# ---------------------------------------------------------------- 动态
def _rms_envelope(a, sr, win_s=0.040, hop_s=0.020):
    win = max(1, int(sr * win_s))
    hop = max(1, int(sr * hop_s))
    n = len(a)
    if n < win:
        return np.array([float(np.sqrt(np.mean(a ** 2)))]), hop
    nb = max(1, (n - win) // hop + 1)
    env = np.empty(nb, dtype="float32")
    for i in range(nb):
        s = i * hop
        env[i] = float(np.sqrt(np.mean(a[s:s + win] ** 2)))
    return env, hop


def compress(a, sr, threshold_db=-18.0, ratio=2.2, attack_ms=25.0, release_ms=180.0,
             makeup_db=None, floor_db=None):
    """软压缩（可选噪声门）。

    真人说话的音量本来就有起伏，但引擎合出来的每段都被拉到了差不多大，
    听起来很"平"。压缩不是要把动态压死，而是把过响的地方收一收、
    安静的地方提一提，保留自然的起伏。

    floor_db 是噪声门（None = 不开门）：
    开门时会把低于门限的段落抬到门限上，用来去掉底噪和杂音。
    **默认不开门**——门限抬升会让纯静音段反而变响（原来 -180dB 的数字静音
    被抬到 -55dB），整段的均方根被这些"抬起来的静音"拉低，
    听感上是"人声变闷了"，而不是"变干净了"。
    """
    a = np.asarray(a, dtype="float32")
    if a.size == 0:
        return a
    env, hop = _rms_envelope(a, sr)
    if env.size == 0:
        return a
    thr = 10 ** (threshold_db / 20.0)
    ratio = max(1.0, float(ratio))
    atk = max(1.0, (attack_ms / 1000.0) * sr / hop)
    rel = max(1.0, (release_ms / 1000.0) * sr / hop)
    env_db = 20 * np.log10(np.maximum(env, 1e-9))
    # 目标增益：超过阈值的部分按比例压低
    over = np.maximum(env_db - threshold_db, 0.0)
    target_db = env_db - over * (1.0 - 1.0 / ratio)
    target_db = np.where(env_db > threshold_db, target_db, env_db)
    if floor_db is not None:
        target_db = np.where(env_db < floor_db, floor_db, target_db)
    gain_db = target_db - env_db
    # 平滑：先快后慢的包络跟随
    g = np.empty_like(gain_db)
    cur = gain_db[0]
    for i, v in enumerate(gain_db):
        c = atk if v < cur else rel
        cur = cur + (v - cur) / c
        g[i] = cur
    # 把增益曲线插值回采样点
    n = len(a)
    pos = np.arange(n) / float(hop)
    g_full = np.interp(pos, np.arange(env.size), g)
    g_full = np.concatenate([g_full, np.full(max(0, n - g_full.size), g_full[-1] if g_full.size else 0.0)])
    g_full = g_full[:n]
    out = a * np.power(10.0, g_full / 20.0)
    if makeup_db:
        out = out * (10 ** (makeup_db / 20.0))
    return np.clip(out, -1.0, 1.0).astype("float32")


def segment_dynamics(a, sr, segments, floor_db=-40.0, spread_db=2.0):
    """段落级动态：让每段的音量略有不同（真人每句话的响度都不一样）。

    spread_db 是段落之间最多差多少分贝。
    """
    a = np.asarray(a, dtype="float32")
    if not segments or not len(a):
        return a
    levels = []
    for start, end in segments:
        s = a[max(0, int(start * sr)):max(0, int(end * sr))]
        if s.size:
            levels.append((int(start * sr), int(end * sr), float(np.sqrt(np.mean(s ** 2))) or 1e-9))
    if len(levels) < 2:
        return a
    target = float(np.median([l for _, _, l in levels]))
    if target <= 0:
        return a
    out = a.copy()
    for s, e, lv in levels:
        db = 20 * np.log10(lv / target)
        db = float(np.clip(db, -spread_db, spread_db))
        out[s:e] = out[s:e] * (10 ** (db / 20.0))
    return np.clip(out, -1.0, 1.0).astype("float32")


# ---------------------------------------------------------------- 拼接
def crossfade(a, b, fade_ms=15.0):
    """把 b 接到 a 后面，交叠 fade_ms 毫秒（不改变总时长的那种接法）。

    用的是"尾部交叠"：b 的开头淡入、a 的尾巴淡出，两者相加。
    硬拼会有咔哒声，交叠之后像同一口气说下去的。
    """
    a = np.asarray(a, dtype="float32")
    b = np.asarray(b, dtype="float32")
    if a.size == 0:
        return b
    if b.size == 0:
        return a
    n = min(len(a), len(b), int(len(a) * 0.05) or 1)
    # 交叠长度不能超过 a 的 5%，否则短段会被吃掉
    w = np.linspace(0.0, 1.0, n).astype("float32")
    head = a[:-n] if n > 0 else a
    tail = a[-n:] if n > 0 else a
    mix = tail * (1 - w) + b[:n] * w
    return np.concatenate([head, mix, b[n:]]).astype("float32")


def fade_edges(a, sr, in_ms=8.0, out_ms=18.0):
    """首尾各做一次极短的淡入淡出，去掉数字静音造成的"咔"和戛然而止。"""
    a = np.asarray(a, dtype="float32")
    if a.size == 0:
        return a
    ni = min(int(sr * in_ms / 1000), len(a))
    no = min(int(sr * out_ms / 1000), len(a))
    if ni > 1:
        a[:ni] *= np.linspace(0.0, 1.0, ni).astype("float32")
    if no > 1:
        a[-no:] *= np.linspace(1.0, 0.0, no).astype("float32")
    return a


def peak_normalize(a, target=0.89):
    """峰值归一化：防止压缩后削顶，也防止整体太轻。

    只用峰值不做响度标准化——那会把段落之间的起伏也抹平，
    正好是我们要保留的东西。
    """
    a = np.asarray(a, dtype="float32")
    if a.size == 0:
        return a
    pk = float(np.max(np.abs(a)))
    if pk < 1e-6:
        return a
    return np.clip(a * (target / pk), -1.0, 1.0).astype("float32")
