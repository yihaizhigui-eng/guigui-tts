# -*- coding: utf-8 -*-
"""MossFormer2 语音增强（48k）—— 从 ClearerVoice-Studio (modelscope, Apache-2.0) 里抽出来的最小实现。
只做一件事：把带背景音乐、音效、混响的说话声，还原成干净的人声。
用法：python mossformer_clean.py --inputs a.wav [b.wav ...] --out-dir DIR
"""
import argparse
import json
import os
import sys
import types
import numpy as np
import torch
import torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # app 目录，方便 import cleanvoice
sys.path.insert(0, HERE)

from cleanvoice.models.mossformer2_se.mossformer2_se_wrapper import TestNet  # noqa: E402
from cleanvoice.utils.decode import decode_one_audio_mossformer2_se_48k  # noqa: E402

SR = 48000


def load_model(ckpt_path, device):
    model = TestNet()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model" in state and not any(k.startswith("mossformer.") for k in state):
        state = state["model"]
    model.load_state_dict(state, strict=False)
    model.eval().to(device)
    return model


def make_args():
    a = types.SimpleNamespace()
    a.sampling_rate = SR
    a.win_len = 1920
    a.win_inc = 384
    a.fft_len = 1920
    a.num_mels = 60
    a.win_type = "hamming"
    a.one_time_decode_length = 20
    a.decode_window = 4
    return a


def clean_one(model, device, args, wav_path, out_path):
    wav, sr = torchaudio.load(wav_path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    scale = float(wav.abs().max()) + 1e-9
    wav = wav / scale * 0.9
    with torch.no_grad():
        # decode 函数内部用 torch.from_numpy，需要 numpy 形状 (B, T)
        out = decode_one_audio_mossformer2_se_48k(model, device, wav.numpy(), args)
    out = np.asarray(out) * scale
    peak = float(np.abs(out).max())
    if peak > 0:
        out = out / peak * 0.95
    torchaudio.save(out_path, torch.from_numpy(np.asarray(out)).unsqueeze(0), SR)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device(a.device)
    # 这个模型不大，但短音频走整段解码更快
    model = load_model(a.ckpt, device)
    args = make_args()
    outs = []
    for i, f in enumerate(a.inputs):
        print("@@PROGRESS %d %s" % (int(100 * i / max(1, len(a.inputs))), "增强人声 %d/%d" % (i + 1, len(a.inputs))), flush=True)
        name = os.path.splitext(os.path.basename(f))[0] + "_clean.wav"
        p = os.path.join(a.out_dir, "%02d_%s" % (i, name))
        try:
            clean_one(model, device, args, f, p)
            outs.append(p)
        except Exception as e:
            print("!! 处理失败：%s -> %s" % (f, e), flush=True)
            import traceback
            traceback.print_exc()
    if not outs:
        raise SystemExit("全部处理失败")
    print("@@RESULT " + json.dumps({"files": outs}), flush=True)


if __name__ == "__main__":
    main()
