# -*- coding: utf-8 -*-
"""语速模型：让每一段念得有快有慢，而不是一个调速器拉到底。

**问题**

现在每段的语速都一样：IndexTTS 的 `duration_factor` 恒为 1.0，
GPT-SoVITS 的 `speed_factor` 恒为用户设的那个值。
一段话念下来，每句的长度和快慢完全一样——这就是"念稿感"。

**这个模型是怎么定的**

用我们自己 7 个真人素材量的（`humancrit.py`）：

    真人「音节/词块」时长：n=78
      中位 0.765s  均值 0.731s  σ 0.298  **CV 0.407**
      分位 10/25/50/75/90: 0.308 / 0.542 / 0.765 / 0.970 / 1.096

    真人 log(时长) 的**相邻自相关 r = −0.036 ≈ 0**
      → 语速变化**没有惯性**：这一块快，下一块该慢就慢，不需要"延续"。

这跟音高不一样。音高是连着漂的（要连续），
但语速是每块各自为政的——**所以语速要独立抽样，不要用随机游走**。
（用游走的话会造出一种"越念越快/越念越慢"的整体趋势，
听着像赶时间或者像拖稿，真人没有这个。）

**做法**

每段的时长倍率独立地从真人分布里抽：

    factor = exp(N(0, σ)) ，σ 取自真人 log 时长的 σ

其中 σ 会按段的**字数**做微调：
- 短的段（1~3 字）本身抖动就大（真人短促的"嗯""对"时长差很多）
- 长的段抖动相对小（长句里每个字的时长趋于稳定）

**为什么用引擎的原生旋钮而不是后期变速**

- IndexTTS 的 `duration_factor` 走 `length_regulator`
  （`infer_v2_5.py:829`），是**音素级**拉伸，不改音高，也不改音色
- GPT-SoVITS 的 `speed_factor` 是它自己的原生参数

后期做变速（resample / WSOLA）会连带改变音高或音质，
引擎原生的做法是重排时长，音高不动——这正是我们要的。

**重要**：倍率必须**按段**给，不能整篇给一个值。
"""
import math
import re

# 真人 log(时长) 的标准差 → 语速比的标准差约 90%
# 但那是「音节块」的抖动，整段平均之后会小很多。
# 段级的倍率抖动用这个值（实测校准，见 fit_rate_sigma）
LOG_SIGMA = 0.16

# 每个引擎的倍率范围和灵敏度。
# IndexTTS 的 duration_factor 直接乘在 length_regulator 的目标帧数上，
# 所以是线性的：0.5 = 一半长，2.0 = 两倍长。
# GSV 的 speed_factor 差不多也是这个意思，但实测在 0.6~1.4 之间才自然。
ENGINE_RANGE = {
    "index": (0.75, 1.35),
    "gsv": (0.80, 1.30),
    "seed": (0.85, 1.25),
}

# --- 段级抖动的标定 ---
#
# **先说清楚一件事**：真人素材里「有声块」的 log 时长 σ ≈ 0.569（6 个素材实测），
# 换算成语速比 CV 约 90%。但这个数字**不能直接拿来当目标**——
# 因为它的大部分不是"随机抖动"，而是**内容差异**：
# 一个元音可以 0.2 秒，一串辅音可以 0.8 秒。
#
# 而引擎自己的时长模型**已经产生了这部分变化**——
# 它按音素内容预测每个字该念多久。我们要补的是另一层：
#
#     **表演层的语速变化**——同一个人，同一段内容，
#     这一句赶一点，下一句拖一点。
#
# 这是内容驱动的变化之外的**额外**抖动，所以幅度必须比 0.569 小得多，
# 否则会变成"念错字/卡壳"。
#
# 取值：σ = 0.55 / sqrt(n)，封顶 0.15。
#   封顶 0.15 → 语速比 CV 16%。听感上是"语速有起伏"，
#   还不至于到"这句是不是重念了一遍"的程度。
LOG_SIGMA_BASE = 0.55
LOG_SIGMA_MAX = 0.15

CJK = re.compile(r"[一-鿿]")


def _count(text):
    return len(CJK.findall(text or "")) + len(re.findall(r"[A-Za-z0-9]", text or ""))


def sigma_for(nchar):
    """这一段的语速抖动该多大。

    真人：短促的音节时长差别很大（"嗯"可以 0.1 秒也可以 0.4 秒），
    长句里每个字趋于稳定。

    **标定过程**：
    - 真人素材里「有声块」的 log 时长 σ ≈ 0.569（6 个素材实测）
    - 一个 n 字的段里大约含 n/2.5 个这样的块
    - 段是这些块的平均 → 按平均律 σ 除以 sqrt(块数)
    - 所以 sigma_seg(n) = 0.569 / sqrt(n/2.5) = 0.90 / sqrt(n)

    封顶 0.25：一个字的段抖到 ±28% 以上就不像"自然的快慢变化"，
    而像"卡了一下"或者"重念了一遍"。
    """
    n = max(1, int(nchar))
    s = LOG_SIGMA_BASE / math.sqrt(n)
    if s > LOG_SIGMA_MAX:
        s = LOG_SIGMA_MAX
    return s


def rate_for(nchar, rng=None, base=1.0, engine="index"):
    """给这一段算一个时长倍率。

    nchar  这一段多少字
    rng    numpy Generator（None 就用固定的默认，不随机）
    base   基准倍率（用户在界面上设的那个）
    engine 引擎名，用来定范围

    返回倍率。
    """
    lo, hi = ENGINE_RANGE.get(engine, (0.78, 1.30))
    sigma = sigma_for(nchar)
    if rng is None:
        return float(base)
    # log 域抽样：时长比是乘性的，正态在 log 域上正好
    z = float(rng.normal(0.0, sigma))
    f = base * math.exp(z)
    # 硬边界：太快的段会听成"抢话"，太慢的会听成"拖"
    if f < lo:
        f = lo
    elif f > hi:
        f = hi
    return float(f)


def rate_plan(texts, rng=None, base=1.0, engine="index"):
    """给整篇稿子规划每段的时长倍率。

    返回 [倍率, ...]，跟 texts 一一对应。
    """
    out = []
    for t in texts:
        out.append(rate_for(_count(t), rng=rng, base=base, engine=engine))
    return out


def fit_rate_sigma(texts, durations):
    """从已有数据反推合适的 sigma（用于校准）。

    texts     每段文字
    durations 每段的实际时长（秒）

    返回推出来的 log 抖动 sigma。
    """
    if not texts or len(texts) != len(durations) or len(texts) < 3:
        return LOG_SIGMA
    # 用字数/时长当粗略的语速比
    logs = []
    for t, d in zip(texts, durations):
        n = _count(t)
        if n <= 0 or d <= 0.05:
            continue
        logs.append(math.log(max(n / d, 1e-6)))
    if len(logs) < 3:
        return LOG_SIGMA
    m = sum(logs) / len(logs)
    var = sum((x - m) ** 2 for x in logs) / len(logs)
    return math.sqrt(var)
