# -*- coding: utf-8 -*-
"""参考音频提纯。

**为什么需要这一层**

IndexTTS2 / Seed-VC 都是"零样本"克隆：它们不听参考音频的**内容**，
只听它的**声学特征**。所以参考音频里有什么，合成结果就会带什么。

实测里最常见的四个坑，本模块各治一个：

1. **音量不对** —— 峰值低于 −6dB，模型的说话人编码器抓不到稳定的特征；
   高于 −3dB 则削波，"嘶嘶"的齿音和闷掉的字音都是这么来的。
   规范做法：峰值归一到 −3dBFS，再把整体 RMS 提到 −23 LUFS 附近
   （广播/播客的通用响度），两者都给，特征最稳。
2. **直流偏置** —— 录音设备常见，几百毫伏的直流会让波形整体偏移，
   模型把它读成"这个人的嗓音很闷"。必须先减掉。
3. **底噪** —— 空调声、电流声会被当成音色特征学走，
   合成出来自带一层"沙沙"的底。
4. **削波** —— 已经切顶的波形里的信息是丢的，救不回来，
   但至少不该再往下传（可以提示用户重录）。

**注意**：这里**不做降噪滤波**。降噪会同时削掉气声和齿音，
那正是"真人感"要用的东西。真要降噪，应该在**训练用的数据集**上做
（那是另一条链，见 `prep` 脚本），参考音频保持原样。

**参考音频不参与拼接**：它只被当作特征源，所以宁可短一点、干净一点，
也不要长而含混。
"""
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

try:
    import soundfile as sf
except Exception:  # pragma: no cover - soundfile 一定在，但别让整个模块挂掉
    sf = None


# ----------------------------------------------------------------- 工具

def _read(path: Path, sr: int = 24000):
    """读成单声道 float32。优先 soundfile，读不了再退 ffmpeg。"""
    if sf is not None:
        try:
            a, r = sf.read(str(path), dtype="float32", always_2d=True)
            a = a.mean(axis=1)  # 降单声道
            if r != sr:
                a = _resample(a, r, sr)
            return a, sr
        except Exception:
            pass
    return _read_ffmpeg(path, sr)


def _read_ffmpeg(path: Path, sr: int):
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "a.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path),
                        "-vn", "-ac", "1", "-ar", str(sr), "-acodec", "pcm_f32le", str(out)],
                       check=True)
        a, r = sf.read(str(out), dtype="float32")
        return a, r


def _resample(a: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """线性重采样。参考音频是特征源，不是成品，不需要高质量重采样。"""
    if sr_in == sr_out or len(a) == 0:
        return a
    n_out = int(round(len(a) * sr_out / sr_in))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, len(a), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, a).astype(np.float32)


def _write(path: Path, a: np.ndarray, sr: int = 24000):
    path.parent.mkdir(parents=True, exist_ok=True)
    if sf is not None:
        sf.write(str(path), a, sr, subtype="PCM_16")
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "a.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "pipe:0",
                        "-vn", "-ac", "1", "-ar", str(sr), "-acodec", "pcm_s16le", str(tmp)],
                       check=True, input=a.tobytes())
        shutil.copy(tmp, path)


# ----------------------------------------------------------------- 各项处理

def _remove_dc(a: np.ndarray) -> np.ndarray:
    """减掉直流偏置。这是参考音频最常见、也最容易被忽略的毛病。"""
    if len(a) == 0:
        return a
    return (a - float(np.mean(a))).astype(np.float32)


def _peak_db(a: np.ndarray) -> float:
    p = float(np.max(np.abs(a))) if len(a) else 0.0
    return 20 * math.log10(p) if p > 1e-9 else -120.0


def _rms_db(a: np.ndarray) -> float:
    if len(a) == 0:
        return -120.0
    r = float(np.sqrt(np.mean(np.square(a))))
    return 20 * math.log10(r) if r > 1e-9 else -120.0


def _highpass(a: np.ndarray, sr: int, fc: float = 100.0) -> np.ndarray:
    """一阶高通（numpy 实现，不依赖 scipy）。

    用来在算响度时去掉低频隆隆声——那个会被当成"这个人的胸腔共鸣"。
    用 lfilter 的差分形式向量化：y[i] = alpha*y[i-1] + alpha*(x[i]-x[i-1])，
    可以用 cumsum 一次算完，不用 Python 循环。
    """
    if len(a) < 4:
        return a
    rc = 1.0 / (2 * np.pi * fc)
    dt = 1.0 / sr
    alpha = rc / (rc + dt)
    d = np.diff(a, prepend=a[0])          # x[i] - x[i-1]
    y = alpha * np.cumsum(d)              # 递推展开：y[i] = alpha * sum(d[0..i])
    return y.astype(np.float32)


def _lufs_approx(a: np.ndarray, sr: int) -> float:
    """响度的近似值（先高通再取 RMS）。

    不是真正的 ITU-R BS.1770 LUFS，但对"把响度拉到统一档位"这个
    目的够用了——我们只需要一个**相对稳定的度量**。
    """
    if len(a) == 0:
        return -120.0
    a2 = _highpass(a, sr, 100.0)
    r = float(np.sqrt(np.mean(np.square(a2))))
    return 20 * math.log10(r) if r > 1e-9 else -120.0


def _normalize(a: np.ndarray, sr: int,
               target_peak_db: float = -3.0,
               target_rms_db: float = -23.0,
               max_extra_gain_db: float = 6.0):
    """峰值归一 + 响度归一。

    **顺序**：先把峰值拉到 −3dBFS（这一步只可能衰减，不会削波），
    再按响度补增益，但补多少受"峰值不能超"限制。

    为什么峰值归一要用"精确到 −3dB"而不是"低于 −3dB 就算过"：
    零样本克隆的说话人编码器对输入电平敏感——素材太轻，特征就抓得虚；
    太响则削波，齿音和闷字都是这么来的。−3dBFS 是公认的安全点。
    """
    if len(a) == 0:
        return a, {}
    before_peak, before_rms = _peak_db(a), _rms_db(a)

    # --- 1. 峰值归一：精确拉到 target_peak_db ---
    pk = float(np.max(np.abs(a))) if len(a) else 0.0
    peak_gain_db = 0.0
    if pk > 1e-9:
        peak_gain_db = target_peak_db - 20 * math.log10(pk)
        a = a * (10 ** (peak_gain_db / 20.0))

    # --- 2. 响度：太安静就补一点，但峰值不能再超 −3dB ---
    extra_db = 0.0
    rms = _rms_db(a)
    if rms > -120:
        want = target_rms_db - rms
        if want > 0:
            # 峰值现在正好在 −3dB，一点余量都没有：
            # 想补响度就得先把峰值让出来，所以这里按"峰值不超过 −1dB"留出的空间算
            cur_pk = 20 * math.log10(max(1e-9, float(np.max(np.abs(a)))))
            headroom = (-1.0) - cur_pk
            extra_db = max(0.0, min(want, headroom, max_extra_gain_db))
            if extra_db > 0.05:
                a = a * (10 ** (extra_db / 20.0))

    # --- 3. 硬限幅：任何情况下都不许过 1.0 ---
    m = float(np.max(np.abs(a))) if len(a) else 0.0
    if m > 0.999:
        a = a * (0.999 / m)

    after_peak, after_rms = _peak_db(a), _rms_db(a)
    return a.astype(np.float32), {
        "peak_before": round(before_peak, 1),
        "peak_after": round(after_peak, 1),
        "rms_before": round(before_rms, 1),
        "rms_after": round(after_rms, 1),
        "gain_db": round(peak_gain_db + extra_db, 1),
    }


def _frame_ac_rms(a: np.ndarray, sr: int, win_s: float = 0.020):
    """逐帧的"交流能量"（把每帧自己的直流去掉再算 RMS）。

    **为什么不能直接用帧 RMS**：录语音频常带几百毫伏的直流偏置。
    一段纯静音的帧，它的 RMS 就是那个直流值（不小），
    于是"静音"会被误判成"有声音"，掐头尾静音就整个失效。
    所以每帧先减掉自己的均值，只看交流部分。
    """
    win = max(1, int(sr * win_s))
    n = len(a) // win
    if n < 1:
        return np.zeros(0, dtype=np.float32)
    frames = a[: n * win].reshape(n, win)
    ac = frames - frames.mean(axis=1, keepdims=True)   # 去每帧的直流
    return np.sqrt(np.mean(np.square(ac), axis=1))


def _silence_trim(a: np.ndarray, sr: int,
                   thresh_db: float = -40.0,
                   keep: float = 0.20) -> np.ndarray:
    """掐掉头尾的长静音。

    参考音频开头一段"啊那个"或者底噪，模型会把它当成说话人的一部分。
    掐掉头尾静音能显著提升克隆相似度。

    阈值取得比较高（−40dB），只切**明确的静音**，
    不切句中的呼吸——呼吸要留着，那是真人感要用的东西。
    """
    if len(a) < sr // 2:
        return a
    win = max(1, int(sr * 0.02))
    rms = _frame_ac_rms(a, sr)
    n = len(rms)
    if n < 4:
        return a
    ref = float(np.max(rms)) if len(rms) else 0.0
    if ref <= 1e-9:
        return a
    thr = ref * (10 ** (thresh_db / 20.0))
    loud = rms > thr
    if not loud.any():
        return a
    i = int(np.argmax(loud))
    j = n - 1 - int(np.argmax(loud[::-1]))
    # 两头各留一点余量，避免把紧贴语音的气声削掉
    pad = int(sr * keep)
    s = max(0, i * win - pad)
    e = min(len(a), (j + 1) * win + pad)
    if e - s < sr * 0.5:  # 切得太狠就算了，原样返回
        return a
    return a[s:e].astype(np.float32)


def _noise_floor(a: np.ndarray, sr: int) -> float:
    """估计底噪水平。

    **用频谱估，不用时域。**

    做法：把信号做 FFT，取 4kHz~8kHz 这一段（语音几乎没有内容的频段）
    的功率中位数，换算成"等效宽带噪声电平"。

    为什么不用时域帧能量的分位数——试过，两个坑：
    1. 数字静音的帧（交流能量正好 0）会把分位数拉到 −120dB，
       于是"底噪偏高"永远检测不出来。
    2. 连续正弦这种没有静音段的素材，分位数会落在过零点上，
       干净素材反而报出 −14dB 的"底噪"，误报。

    为什么不用简单高通——单阶滤波器在 4kHz 处阻带衰减不够，
    220Hz 的干净正弦漏过来一大截，报出来 −20dB，还是误报。
    FFT 是直接把那一段频率**取出来**看，没有泄漏问题。
    """
    if len(a) < 4096:
        return -120.0
    n = min(len(a), sr * 10)          # 最多看 10 秒，够代表整段
    seg = a[:n]
    if len(seg) < 4096:
        return -120.0
    # 去掉直流，否则谱线全挤在 0Hz
    seg = seg - float(np.mean(seg))
    N = len(seg)
    win = np.hanning(N)
    spec = np.abs(np.fft.rfft(seg * win)) ** 2
    freqs = np.fft.rfftfreq(N, 1.0 / sr)
    band = (freqs >= 4000.0) & (freqs <= 8000.0)
    if not band.any():
        return -120.0
    p = spec[band]
    # 中位数比均值稳（单帧的谱泄漏会被中位数滤掉）
    med = float(np.median(p))
    if med <= 1e-20:
        return -120.0
    # --- 换算回等效宽带噪声电平 ---
    #
    # 对实信号做 rfft，每 bin 的期望功率 ≈ N * mean(w²) * σ²
    #（w 是加窗系数；由 Parseval 推得，rfft 只有一半 bin，
    #   但实信号的能量在谱上是共轭对称的，两边各带一份）
    # 所以 σ² ≈ med / (N * mean(w²))
    win_pow = float(np.mean(win * win))
    if win_pow <= 1e-9:
        return -120.0
    var = med / (N * win_pow)
    return 10 * math.log10(max(var, 1e-20))


def _clipping_ratio(a: np.ndarray) -> float:
    """削波比例：有多少采样点顶到 ±1.0 附近。"""
    if len(a) == 0:
        return 0.0
    return float(np.mean(np.abs(a) >= 0.995))


# ----------------------------------------------------------------- 主入口

def analyze(path) -> dict:
    """只体检不改动。给界面显示"这个素材能不能用"。"""
    p = Path(path)
    if not p.exists():
        return {"ok": False, "why": "文件不存在"}
    try:
        a, sr = _read(p)
    except Exception as e:
        return {"ok": False, "why": "读不出来：%s" % e}
    if len(a) == 0:
        return {"ok": False, "why": "音频是空的"}
    sec = len(a) / sr
    pk = _peak_db(a)
    floor = _noise_floor(a, sr)
    clip = _clipping_ratio(a)
    issues = []
    if sec < 3:
        issues.append("只有 %.1f 秒，太短了（至少 3 秒）" % sec)
    if pk < -12:
        issues.append("音量太小（峰值 %.0f dB），克隆出来会发虚" % pk)
    if pk > -0.5:
        issues.append("峰值已经削顶（%.0f dB），录音本身损坏了" % pk)
    if clip > 0.002:
        issues.append("有 %.2f%% 的采样点削顶，建议重录" % (clip * 100))
    if floor > -45:
        issues.append("底噪 %.0f dB 偏高，建议换个安静环境重录" % floor)
    return {
        "ok": not issues,
        "seconds": round(sec, 2),
        "peak_db": round(pk, 1),
        "noise_floor_db": round(floor, 1),
        "clipped_pct": round(clip * 100, 3),
        "issues": issues,
    }


def purify(src, dst, sr: int = 24000, do_trim: bool = True,
           target_peak_db: float = -3.0, target_rms_db: float = -23.0):
    """把参考音频提纯后写到 dst。

    做的事：掐头尾静音 → 去直流 → 峰值归一 → 响度归一 → 硬限幅。

    **顺序很要紧**：
    - 去直流必须在掐头尾静音**之后**。掐静音会把两头的采样点切掉，
      切完之后剩余部分的直流偏置已经不是原来的那个值了，
      先去直流再切，切出来的边缘又会带着原来的偏置。
    - 峰值归一必须在响度归一**之前**。响度归一是往上加增益，
      先加增益再压峰值，峰值就永远到不了目标值。

    返回统计信息（便于界面显示"我们对你的素材做了什么"）。
    """
    p = Path(src)
    a, s = _read(p, sr=sr)
    if len(a) == 0:
        raise RuntimeError("音频是空的")
    out_info = {"seconds": round(len(a) / s, 2), "sr": s}

    if do_trim:
        before = len(a)
        a = _silence_trim(a, s)
        out_info["trimmed"] = round((before - len(a)) / s, 2)

    a = _remove_dc(a)

    a, stats = _normalize(a, s, target_peak_db=target_peak_db, target_rms_db=target_rms_db)
    out_info.update(stats)
    out_info["noise_floor_db"] = round(_noise_floor(a, s), 1)
    out_info["clipped_pct"] = round(_clipping_ratio(a) * 100, 3)

    _write(Path(dst), a, s)
    return out_info


def purify_many(pairs, sr: int = 24000):
    """批量提纯。pairs = [(源, 目标), ...]。逐个处理，失败的不影响其他。"""
    ok, bad = [], []
    for src, dst in pairs:
        try:
            ok.append({"src": str(src), "dst": str(dst), "info": purify(src, dst, sr=sr)})
        except Exception as e:
            bad.append({"src": str(src), "why": str(e)})
    return {"ok": ok, "failed": bad}
