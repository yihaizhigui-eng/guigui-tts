# -*- coding: utf-8 -*-
"""真人感客观测量。

**为什么要这个**：耳朵说"别扭"是主观的，改完有没有变好也是主观的。
主观判断会被当次心情影响，而且说不清"哪儿变了"。

这里做的是**可复现的量化测量**——同一段稿子、同一个声音，
换一条链路合成出来，用同一套指标打分，跟原片比。

测的四个维度，对应"机器感"的四个来源：

1. **音高稳定性**（F0 变异）
   真人说话的基频有起伏，但**句与句之间不会乱跳**。
   机器常见问题：每句独立采样 → 句句音高基准不同 → 听着像播报机器。
   指标：逐句 F0 中位数的标准差（半音）。越小越稳。

2. **语速稳定性**（语速变异系数）
   真人语速有起伏；机器常常**每句等长**，或者**忽快忽慢**。
   指标：逐句字数/时长的变异系数 CV。真人大概 0.10~0.25。
   CV 太小 = 节拍器；太大 = 神经质。

3. **停顿分布**
   真人的停顿长度是**连续分布**的——有短促的犹豫，也有长的换气。
   机器的停顿往往集中在几个固定值上（因为是查表算出来的）。
   指标：停顿时长的变异系数 + 不同取值的集中度。

4. **响度起伏**（动态范围）
   真人说话的音量是有起伏的。
   指标：逐句 RMS 的标准差（dB）。太小 = 太平。

**参考基准**是原片（真人在念同一段稿子录下来的）。
"""
import json
import math
import re
import sys

import numpy as np

try:
    import soundfile as sf
except Exception:
    sf = None


# ----------------------------------------------------------------- 基础测量

def read_wav(path):
    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return a.mean(axis=1), sr


def _frame_rms(a, sr, win_s=0.020, hop_s=0.010):
    win = max(1, int(sr * win_s))
    hop = max(1, int(sr * hop_s))
    if len(a) < win:
        return np.zeros(0), hop / sr
    n = 1 + (len(a) - win) // hop
    frames = np.lib.stride_tricks.as_strided(
        a, shape=(n, win), strides=(a.strides[0] * hop, a.strides[0]))
    return np.sqrt(np.mean(np.square(frames), axis=1)), hop / sr


def f0_track(a, sr, fmin=60.0, fmax=400.0):
    """基频轨迹（自相关法）。返回 (时间数组, F0数组, 有声掩码)。

    跟 prosody.py 里的实现思路一致，但这里要的是**段级统计**，
    不是曲线形状，所以用更省的自相关。
    """
    win = int(sr * 0.040)
    hop = int(sr * 0.010)
    if len(a) < win * 2:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)
    n = 1 + (len(a) - win) // hop
    frames = np.lib.stride_tricks.as_strided(
        a, shape=(n, win), strides=(a.strides[0] * hop, a.strides[0]))
    frames = frames - frames.mean(axis=1, keepdims=True)
    energy = np.sqrt(np.mean(np.square(frames), axis=1))
    # 太轻的帧不算（有声判定）
    if energy.max() > 1e-8:
        voiced_gate = energy.max() * 0.06
    else:
        voiced_gate = 0.0

    lo = max(2, int(sr / fmax))
    hi = min(win - 1, int(sr / fmin))
    f0 = np.zeros(n)
    voiced = np.zeros(n, dtype=bool)
    for i in range(n):
        if energy[i] < voiced_gate:
            continue
        f = frames[i]
        # 自相关
        c = np.correlate(f, f, mode="full")[win - 1:]
        c = c / (c[0] + 1e-12)
        seg = c[lo:hi]
        if len(seg) == 0:
            continue
        # 找第一个足够高的峰（避免倍频误判）
        thr = 0.35
        idx = -1
        for j in range(len(seg)):
            if seg[j] > thr and (j == 0 or seg[j] >= seg[j - 1]) and (j + 1 >= len(seg) or seg[j] >= seg[j + 1]):
                idx = j
                break
        if idx < 0:
            idx = int(np.argmax(seg))
        if seg[idx] < 0.25:
            continue
        f0[i] = sr / (lo + idx)
        voiced[i] = True
    times = np.arange(n) * (hop / sr)
    return times, f0, voiced


def _seg_bounds(total_sec, seg_times):
    """把段落文本的时间点映射到音频的时间边界。"""
    return seg_times


def measure(a, sr, seg_bounds=None):
    """测一段音频。seg_bounds = [(起秒, 止秒), ...]，不给就当整段。"""
    out = {}
    rms, hop = _frame_rms(a, sr)
    if len(rms) == 0:
        return {"error": "音频太短"}
    rms_db = 20 * np.log10(np.maximum(rms, 1e-9))

    # ---- 整段统计 ----
    loud = rms_db > (rms_db.max() - 35.0)
    out["duration"] = round(len(a) / sr, 2)
    out["overall_rms_db"] = round(float(rms_db[loud].mean()) if loud.any() else float(rms_db.mean()), 1)
    out["peak_db"] = round(float(20 * np.log10(max(1e-9, np.max(np.abs(a))))), 1)

    # ---- 停顿分布 ----
    # 静音判定：能量比全段中位数低 30dB 以上
    if loud.any():
        thr = rms_db[loud].mean() - 30.0
    else:
        thr = -60.0
    silent = rms_db < thr
    pauses = []
    i = 0
    while i < len(silent):
        if silent[i]:
            j = i
            while j < len(silent) and silent[j]:
                j += 1
            dur = (j - i) * hop
            if dur >= 0.12:      # 短于 120ms 的算呼吸/字间隙，不算停顿
                pauses.append(dur)
            i = j
        else:
            i += 1
    out["pause_count"] = len(pauses)
    if len(pauses) >= 2:
        p = np.array(pauses)
        out["pause_mean"] = round(float(p.mean()), 3)
        out["pause_cv"] = round(float(p.std() / max(p.mean(), 1e-9)), 3)
        # 集中度：有多少不同的取值（0.05 秒精度）——越少说明越机械
        out["pause_distinct"] = int(len(set(np.round(p / 0.05).astype(int))))
    else:
        out["pause_mean"] = 0.0
        out["pause_cv"] = 0.0
        out["pause_distinct"] = 0

    # ---- 段级统计（音高、语速、响度）----
    if seg_bounds and len(seg_bounds) >= 2:
        times, f0, voiced = f0_track(a, sr)
        f0_med, dur_list, rms_list, char_list = [], [], [], []
        for k, (s, e) in enumerate(seg_bounds):
            if e <= s:
                continue
            m = (times >= s) & (times < e) & voiced
            if m.any():
                f0_med.append(float(np.median(f0[m])))
            dur_list.append(e - s)
            i0, i1 = int(s / hop), min(len(rms_db), int(e / hop))
            if i1 > i0:
                seg_rms = rms_db[i0:i1]
                sl = seg_rms[seg_rms > (seg_rms.max() - 35.0)]
                rms_list.append(float(sl.mean()) if len(sl) else float(seg_rms.mean()))
            else:
                rms_list.append(float(rms_db.mean()))
            char_list.append(seg_chars[k] if k < len(seg_chars) else 0)

        if len(f0_med) >= 2:
            semis = [12 * math.log2(max(v, 1e-6) / np.median(f0_med)) for v in f0_med]
            out["f0_seg_std_semitone"] = round(float(np.std(semis)), 3)
            out["f0_seg_range_semitone"] = round(float(np.max(semis) - np.min(semis)), 3)
        else:
            out["f0_seg_std_semitone"] = 0.0
            out["f0_seg_range_semitone"] = 0.0

        if len(dur_list) >= 2:
            d = np.array(dur_list)
            out["seg_dur_cv"] = round(float(d.std() / max(d.mean(), 1e-9)), 3)
        else:
            out["seg_dur_cv"] = 0.0

        if len(rms_list) >= 2:
            out["seg_rms_std_db"] = round(float(np.std(rms_list)), 2)
        else:
            out["seg_rms_std_db"] = 0.0

        # 语速（字/秒）：需要每段的字数
        if seg_chars and all(c > 0 for c in seg_chars[:len(dur_list)]) and len(dur_list) >= 2:
            rates = np.array([seg_chars[k] / max(dur_list[k], 1e-6) for k in range(len(dur_list))])
            out["rate_mean"] = round(float(rates.mean()), 2)
            out["rate_cv"] = round(float(rates.std() / max(rates.mean(), 1e-9)), 3)
    return out


seg_chars = []      # 由调用方填：每段对应的字数


# ----------------------------------------------------------------- 分布检验

def ks_test(a, b, alpha=0.05):
    """两样本 Kolmogorov–Smirnov 检验。

    返回 (D, 临界值, 是否通过)。

    **临界值公式**（α=0.05）：
        D_crit = c(α) * sqrt((n + m) / (n * m))，c(0.05) = 1.36

    **坑**：分子分母写反就成了 sqrt(n*m/(n+m))，
    样本一大这个值反而变小，临界值跟着变小，
    于是**什么都"通过"**——检验就废了。
    写反的那一版让我误以为停顿分布已经和真人一致。
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n, m = len(a), len(b)
    if n < 2 or m < 2:
        return 0.0, float("inf"), False
    a = np.sort(a)
    b = np.sort(b)
    d = 0.0
    for v in np.concatenate([a, b]):
        fa = float((a <= v).mean())
        fb = float((b <= v).mean())
        if abs(fa - fb) > d:
            d = abs(fa - fb)
    crit = 1.36 * math.sqrt((n + m) / float(n * m))
    return float(d), float(crit), bool(d < crit)


def raw_pauses(a, sr, thr_off=30.0, min_len=0.12, win_s=0.020, hop_s=0.010):
    """把一段音频里的静音间隙抠出来（原始值，不做统计）。

    `measure()` 只返回汇总数字，要做分布检验就得用这个拿原始样本。
    """
    rms, hop = _frame_rms(a, sr, win_s, hop_s)
    if len(rms) == 0:
        return []
    rms_db = 20 * np.log10(np.maximum(rms, 1e-9))
    loud = rms_db > (rms_db.max() - 35.0)
    thr = rms_db[loud].mean() - thr_off if loud.any() else -60.0
    silent = rms_db < thr
    out = []
    i = 0
    while i < len(silent):
        if silent[i]:
            j = i
            while j < len(silent) and silent[j]:
                j += 1
            dur = (j - i) * hop
            if dur >= min_len:
                out.append(float(dur))
            i = j
        else:
            i += 1
    return out


# ----------------------------------------------------------------- 对比

def compare(base, test, labels=("基准", "测试")):
    """两个测量结果对比，逐项列出差异。"""
    keys = sorted(set(base) | set(test))
    rows = []
    for k in keys:
        if k == "error":
            continue
        b, t = base.get(k), test.get(k)
        if isinstance(b, (int, float)) and isinstance(t, (int, float)):
            diff = t - b
            rows.append({"指标": k, labels[0]: b, labels[1]: t, "差": round(diff, 3)})
        else:
            rows.append({"指标": k, labels[0]: b, labels[1]: t, "差": ""})
    return rows


def fmt_rows(rows):
    if not rows:
        return "(没数据)"
    w = max(len(str(r["指标"])) for r in rows)
    out = ["指标".ljust(w) + "   基准      测试       差"]
    for r in rows:
        out.append("%-*s  %-9s %-9s %s" % (w, r["指标"], str(r["基准"]), str(r["测试"]), str(r["差"])))
    return "\n".join(out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    for f in a.files:
        arr, sr = read_wav(f)
        r = measure(arr, sr)
        print(f, json.dumps(r, ensure_ascii=False))
