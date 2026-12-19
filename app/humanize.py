# -*- coding: utf-8 -*-
"""人体层：给合成的声音补上"这是个活人"的身体痕迹。

真人录音和 TTS 合成音最容易被耳朵分辨出来的地方，不是音准也不是音色，
是三样**物理痕迹**：

1. 呼吸：真人说话之前会吸气，说到长句中间会换气。TTS 是干声，
   一路念下来中间连一点气都没有——这一条是"机器感"最大的来源。
2. 房间底噪：真人在房间里录音，麦克风永远会收到底噪（空调、风、房间的本底）。
   合成音是绝对的干净，那种"干净"本身就是破绽。
3. 动态：真人说话的音量会起伏（重点会响一点，气口会轻一点），
   TTS 每一段的音量都差不多，像被压平了。

这里做的是：从**这个声音自己的素材**里把这些痕迹采出来，混回合成结果。
用自己的素材采是关键——别人的呼吸声和自己的音色对不上，一听就假。

呼吸库从哪来：训练素材切片时，真正的呼吸落在两段话之间的静音里。
把那些静音切出来，挑出能量分布像呼吸的（短、缓升缓降、有低频共振），
就得到一批可以复用的气口。
"""
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf


# ---------------------------------------------------------------- 呼吸库
def _rng_int(rng, n):
    """从 rng 取一个 [0, n) 的整数。

    rng 可能是 random.Random、numpy 的 Generator、或者 numpy 的 RandomState，
    三者的接口不一样（Generator 没有 randrange，RandomState 没有 randint 之外的
    统一入口）。这里统一处理，不然真人感那条路一跑就崩。
    """
    if n <= 0:
        return 0
    if hasattr(rng, "randrange"):
        return int(rng.randrange(n))
    if hasattr(rng, "integers"):
        return int(rng.integers(0, n))
    if hasattr(rng, "randint"):
        return int(rng.randint(0, n))
    return int(np.random.default_rng().integers(0, n))


def _rng_float(rng):
    """取一个 [0, 1) 的随机数，兼容各种 rng。"""
    if hasattr(rng, "random"):
        return float(rng.random())
    if hasattr(rng, "random_sample"):
        return float(rng.random_sample())
    return float(np.random.default_rng().random())


class BreathBank:
    """从素材里采出来的气口/底噪库。

    采出来之后缓存在 voices/<id>/breaths.json 和 breath.wav 里，
    换了素材可以重新采。
    """

    def __init__(self, clips, noise=None, sr=32000):
        self.clips = clips          # [(float32 波形, 采样率), ...]
        self.noise = noise          # 房间底噪（float32 波形）
        self.sr = sr

    def __len__(self):
        return len(self.clips)

    def ensure_synth(self, n=8, seed=None):
        """库里没有真呼吸时，用合成的补上。

        素材里采不到呼吸是常事：清洗链会把气声削掉、训练目录也可能被清过。
        这时候宁可要一个"像呼吸的合成气口"，也不要一段数字静音——
        数字静音的机器感比合成呼吸明显得多。
        """
        if len(self.clips) >= n:
            return self
        rng = np.random.default_rng(seed)
        for i in range(n - len(self.clips)):
            dur = 0.16 + rng.random() * 0.14
            kind = "inhale" if rng.random() < 0.7 else "exhale"
            self.clips.append((synth_breath(self.sr, dur, kind, seed=int(rng.integers(1 << 30))), self.sr))
        return self

    def ensure_noise(self, seed=None, sr_out=None):
        """没有房间底噪时合成一层。

        **为什么必须有这一步**：真人录音的静音处从来不是数字零，
        而是 −58 dB 左右的房间本底（空调、风、电路）。
        我们的合成音如果没有这一层，静音处就是 −180 dB 的绝对零——
        耳朵对"绝对干净"非常敏感，这就是"一听就是合成的"的一大来源。

        **什么时候会缺底噪**：素材本身念得很满（几乎没有静音）的时候，
        `harvest_breaths` 采不到任何可用的静音块。
        实测苏念的参考音频有声占比 94.2%，最长静音只有 0.40 秒，
        正好卡在阈值边缘——采到 13 个呼吸，但**底噪一块都没有**，
        于是成品静音处是纯数字零。

        合成的底噪是**低频为主**的粉红噪声（真实房间底噪的能量
        集中在 100 Hz 以下，不是白噪声），再叠一点极低频的隆隆声。
        """
        if self.noise is not None and len(self.noise):
            return self
        sr = sr_out or self.sr
        rng = np.random.default_rng(seed)
        dur = 5.0
        n = int(sr * dur)
        # 粉红噪声（1/f）：用白噪声跑一阶低通近似
        w = rng.standard_normal(n).astype("float64")
        # 递推低通 y[i] = a*x[i] + (1-a)*y[i-1]，a 越小越暗
        a = 0.06
        y = np.zeros(n, dtype="float64")
        y1 = 0.0
        for i in range(n):
            y1 = a * w[i] + (1.0 - a) * y1
            y[i] = y1
        # 极低频的隆隆声（空调/风）——两个正弦叠加，带缓慢起伏
        t = np.arange(n) / float(sr)
        rumble = (0.35 * np.sin(2 * np.pi * 48.0 * t + rng.random() * 6.28)
                  + 0.20 * np.sin(2 * np.pi * 73.0 * t + rng.random() * 6.28))
        rumble *= (1.0 + 0.25 * np.sin(2 * np.pi * 0.11 * t))
        out = y * 3.0 + rumble * 0.25
        # 归一到 -60 dBFS 的 RMS（room_noise() 会再按目标电平缩放，
        # 这里先给个合理的相对量级就行）
        r = float(np.sqrt(np.mean(out * out))) or 1e-9
        out = out / r * 10 ** (-60.0 / 20.0)
        self.noise = out.astype("float32")
        return self

    def pick(self, rng=None):
        """随机取一个气口"""
        if not self.clips:
            return None
        rng = rng or random
        return self.clips[_rng_int(rng, len(self.clips))][0]

    def save(self, path: Path):
        if not self.clips:
            return False
        try:
            data = np.concatenate([c for c, _ in self.clips])
            sf.write(str(path), data, self.sr)
            meta = {"n": len(self.clips), "sr": self.sr,
                    "lens": [int(len(c)) for c, _ in self.clips]}
            path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
            if self.noise is not None and len(self.noise):
                sf.write(str(path.with_name("roomnoise.wav")), self.noise, self.sr)
            return True
        except Exception:
            return False

    @staticmethod
    def load(d: Path):
        """从磁盘读回呼吸库"""
        wav = d / "breath.wav"
        meta = d / "breath.json"
        if not wav.exists() or not meta.exists():
            return None
        try:
            m = json.loads(meta.read_text("utf-8"))
            data, sr = sf.read(str(wav), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            clips, pos = [], 0
            for L in m.get("lens", []):
                clips.append((data[pos:pos + L], sr))
                pos += L
            noise = None
            nf = d / "roomnoise.wav"
            if nf.exists():
                noise, _ = sf.read(str(nf), dtype="float32", always_2d=False)
                if noise.ndim > 1:
                    noise = noise.mean(axis=1)
            return BreathBank(clips, noise, sr)
        except Exception:
            return None


def synth_breath(sr, dur=0.22, kind="inhale", seed=None):
    """合成一次呼吸（素材里采不到真呼吸时的兜底）。

    原理：呼吸是**气流通过声道**的声音——宽带噪声被声道共振峰调制，
    带着一个缓慢起伏的包络。所以做法是：
    ① 造白噪声（气流的摩擦）
    ② 用几个共振峰（人声的大致共振频率）做带通滤波
    ③ 套一个缓升或缓降的包络（吸 / 呼）

    比直接插白噪声真实得多——白噪声听着像"擦纸声"，
    加上共振峰之后才像"有人在吸气"。
    """
    rng = np.random.default_rng(seed)
    n = max(64, int(sr * dur))
    noise = rng.standard_normal(n).astype("float64")
    # 呼吸的能量集中在 200~1200Hz（声道的共振区）
    out = np.zeros(n, dtype="float64")
    # 三个共振峰的频率和带宽（粗略模拟声道）
    for f0, bw, gain in ((320.0, 180.0, 1.0), (780.0, 260.0, 0.75), (1250.0, 400.0, 0.45)):
        w = 2.0 * np.pi * f0 / sr
        # 极点半径 r 必须 < 1，否则滤波器发散。
        # 传递函数 H(z) = g(1-r²) / (1 - 2r·cosθ·z⁻¹ + r²·z⁻²)
        # 递推写成 y[n] = g·x[n] + a1·y[n-1] + a2·y[n-2] 时，
        # a1 = +2r·cosθ、a2 = -r²（a2 是负号！写成 +r² 极点会跑到单位圆外，
        # 滤波器直接发散成 inf）
        zeta = 0.35                     # 阻尼比：越小共振峰越尖
        r = 1.0 - zeta * (bw / sr) * 2.0
        r = float(np.clip(r, 0.80, 0.995))
        a1 = 2.0 * r * np.cos(w)
        a2 = -r * r
        gainv = (1.0 - r) * np.sqrt(max(1 - 2 * r * np.cos(2 * w) + r * r, 1e-9))
        # 用 float64 累加：float32 在这个二阶递归滤波器里会溢出成 inf，
        # 后面归一化就变成 nan
        y = np.zeros(n, dtype="float64")
        y1 = y2 = 0.0
        for i in range(n):
            yv = gainv * noise[i] + a1 * y1 + a2 * y2
            y1, y2 = yv, y1
            y[i] = yv
        out += y * gain
    # 包络：吸气缓升，呼气缓降
    t = np.linspace(0.0, 1.0, n)
    if kind == "inhale":
        env = np.sin(t * np.pi * 0.5) ** 1.4
    else:
        env = np.sin((1 - t) * np.pi * 0.5) ** 1.4
    env = env * (0.85 + 0.15 * float(rng.random()))
    out *= env
    pk = float(np.max(np.abs(out)))
    if pk > 0 and np.isfinite(pk):
        out = out / pk * 0.5
    return out.astype("float32")


def _is_breathlike(x, sr):
    """这一段静音是不是一次呼吸。

    呼吸和普通静音不一样：它有气流的摩擦和声道的共振，能量不是平的，
    而且集中在某个频段。真人录音里这三种形态都有：
    · 吸气：能量先低后高（缓升）
    · 呼气：能量先高后低（缓降）
    · 停顿：能量平、或者干脆是数字静音（rms≈0）

    所以这里用打分制而不是"必须同时满足"——之前要求"中间有能量"和
    "低频占比高"同时成立，结果两个条件几乎互斥，一段呼吸都采不到
    （实测 100 多段静音只采到 4 段）。改成各有各的分数，取最高的那个。

    数字静音（rms 接近 0）直接排除：那是录音软件切出来的，不是呼吸。
    """
    if x.size < int(sr * 0.08):
        return False
    dur = len(x) / float(sr)
    if not (0.08 <= dur <= 1.2):
        return False
    rms = float(np.sqrt(np.mean(x * x)))
    # 数字静音（切出来的）不算呼吸
    if rms < 1.0e-4 or rms > 0.12:
        return False
    # 能量包络：分 8 段
    k = 8
    env = np.array([np.sqrt(np.mean(x[i * len(x) // k:(i + 1) * len(x) // k] ** 2))
                    for i in range(k)])
    mx = float(env.max())
    if mx <= 0:
        return False
    env = env / mx
    # 频谱：低频（气流+声道共振）和中频（摩擦噪声）
    sp = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    if sp.size < 8:
        return False
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    total = float(sp.sum()) or 1e-9
    low = float(sp[(freqs > 80) & (freqs < 900)].sum()) / total
    mid = float(env[2:6].mean())
    spread = float(env.std())
    # 三种形态各给分，取最高
    score_rise = env[5] - env[1]          # 后半段比前半段响 → 吸气
    score_fall = env[1] - env[5]          # 前半段比后半段响 → 呼气
    score_burst = mid                     # 中间鼓起来 → 各种都有
    best = max(score_rise, score_fall, score_burst * 0.8)
    # 包络太平 = 恒定噪声，不是呼吸
    if spread < 0.12:
        return False
    return best > 0.30 or (low > 0.60 and spread > 0.20)


def harvest_breaths(sources, sr=32000, max_n=40, rng=None):
    """从若干音频里采呼吸和房间底噪。

    sources 是 [(Path 或 波形数组, 采样率), ...]（训练素材的切片、或原始录音）。
    返回 BreathBank。
    """
    rng = rng or random
    clips, noise_parts = [], []
    for src in sources:
        try:
            if isinstance(src, (str, Path)):
                a, s = sf.read(str(src), dtype="float32", always_2d=False)
            else:
                a, s = src
            if a.ndim > 1:
                a = a.mean(axis=1)
            if s != sr:
                x = np.linspace(0, len(a) - 1, int(len(a) * sr / s))
                a = np.interp(x, np.arange(len(a)), a).astype("float32")
                s = sr
            # 找静音段
            win = max(1, int(sr * 0.02))
            nb = len(a) // win
            if nb < 10:
                continue
            energy = np.array([np.sqrt(np.mean(a[i * win:(i + 1) * win] ** 2)) for i in range(nb)])
            thr = max(1e-4, float(np.percentile(energy, 12)) * 3.0)
            quiet = energy < thr
            # 连续静音段
            i = 0
            while i < nb and len(clips) < max_n:
                if not quiet[i]:
                    i += 1
                    continue
                j = i
                while j < nb and quiet[j]:
                    j += 1
                seg = a[i * win:j * win]
                if len(seg) > 0:
                    if _is_breathlike(seg, sr):
                        clips.append((seg.astype("float32"), sr))
                    else:
                        # 太短或太长的静音段里，取能量最低的一块当房间底噪
                        if len(seg) > int(sr * 0.25):
                            noise_parts.append(seg.astype("float32"))
                i = j
        except Exception:
            continue
    # 底噪：把所有候选静音块拼起来，取最低能量的那一段
    noise = None
    if noise_parts:
        big = np.concatenate(noise_parts)
        if len(big) > int(sr * 0.5):
            noise = big[:int(sr * 5.0)].astype("float32")
    return BreathBank(clips, noise, sr)


# ---------------------------------------------------------------- 插入
def breath_into_pause(pause_sec, sr, bank, rng=None, prob=0.45, gain_db=-20.0):
    """生成一段"停顿时长"的波形，里面含一次呼吸。

    真人不是话说到一半突然吸气，是**停下来的时候**吸一口。
    所以呼吸只能放在停顿里，不能盖在话音上。
    停顿里放不下这么长的呼吸时（比如只停 0.15 秒），就返回纯静音。

    返回 float32 波形，长度正好是 pause_sec 秒。
    """
    pause_sec = float(pause_sec or 0)
    if pause_sec <= 0:
        return np.zeros(0, dtype="float32")
    total = int(pause_sec * sr)
    out = np.zeros(total, dtype="float32")
    if bank is None or not len(bank) or prob <= 0 or total < int(sr * 0.10):
        return out
    rng = rng or random
    if _rng_float(rng) >= prob:
        return out
    br = bank.pick(rng)
    if br is None or not len(br):
        return out
    b = np.asarray(br, dtype="float32")
    if len(b) < int(sr * 0.06):
        return out
    # 每次呼吸的长度和音量都不一样，不然听几段就听出是同一个音效
    sp = 0.85 + _rng_float(rng) * 0.35
    nb = max(8, int(len(b) * sp))
    if nb != len(b):
        b = np.interp(np.linspace(0, len(b) - 1, nb), np.arange(len(b)), b).astype("float32")
    if len(b) > total:
        b = b[:total]
    # 音量：比语音低 20dB 左右，听着是气口不是音效
    g = (10 ** (gain_db / 20.0)) * (0.8 + _rng_float(rng) * 0.5)
    b = b * g
    # 位置：停顿的中间偏前（人先吸气，再开口）
    at = int((total - len(b)) * (0.35 + _rng_float(rng) * 0.3))
    at = max(0, min(at, total - len(b)))
    out[at:at + len(b)] += b
    return out


def room_noise(a, sr, noise, level_db=-60.0):
    """给成品铺一层房间底噪。

    -60dB 是"刚好听不见但确实在"的量级：戴上耳机能感觉到空气，
    音箱放出来几乎察觉不到，但它消除了"绝对干净"这个破绽。
    """
    if noise is None or not len(noise):
        return a
    a = np.asarray(a, dtype="float32")
    n = len(a)
    noise = np.asarray(noise, dtype="float32")
    if len(noise) < n:
        noise = np.tile(noise, int(np.ceil(n / len(noise))))
    noise = noise[:n]
    # 底噪也要随机化，不然循环感会被听出来
    off = random.randrange(max(1, len(noise) - n)) if len(noise) > n else 0
    noise = np.concatenate([noise, noise[:off]])[off:off + n]
    # 按目标电平缩放
    cur = float(np.sqrt(np.mean(noise ** 2))) or 1e-9
    target = 10 ** (level_db / 20.0)
    noise = noise * (target / cur)
    return (a + noise).astype("float32")
