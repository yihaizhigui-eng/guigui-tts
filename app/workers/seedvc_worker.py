# -*- coding: utf-8 -*-
"""Seed-VC 引擎进程：真人变声（你自己念，换成目标音色）。

由主程序用 engines/seed-vc/.venv 里的 python 启动，工作目录 = engines/seed-vc
v1 = 只换音色，保留你自己的语气停顿（最自然）
v2 = 音色 + 口音/说话风格也一起往目标靠
"""
import argparse
import gc
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.getcwd()
sys.path.insert(0, REPO)

os.environ.setdefault("HF_HUB_CACHE", os.path.join(REPO, "checkpoints"))

from worker_base import serve  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=9883)
args = ap.parse_args()

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

# Seed-VC 是按旧版 torch 写的，新版 torch.load 默认只读权重会报错；本地模型文件可信，恢复旧行为
_orig_load = torch.load


def _load_compat(*a, **k):
    k.setdefault("weights_only", False)
    return _orig_load(*a, **k)


torch.load = _load_compat

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(">> Seed-VC 使用设备:", device, flush=True)

_models = {"v1": None, "v2": None}


def _free(key):
    if _models.get(key) is not None:
        _models[key] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def get_v1():
    if _models["v1"] is None:
        _free("v2")
        print(">> 加载 Seed-VC v1（第一次约 1 分钟）...", flush=True)
        from seed_vc_wrapper import SeedVCWrapper
        _models["v1"] = SeedVCWrapper(device=device)
        print(">> Seed-VC v1 就绪", flush=True)
    return _models["v1"]


def get_v2():
    if _models["v2"] is None:
        _free("v1")
        print(">> 加载 Seed-VC v2（第一次约 1~2 分钟）...", flush=True)
        import yaml
        from hydra.utils import instantiate
        from omegaconf import DictConfig
        cfg = DictConfig(yaml.safe_load(open(os.path.join(REPO, "configs", "v2", "vc_wrapper.yaml"), "r", encoding="utf-8")))
        w = instantiate(cfg)
        w.load_checkpoints()
        w.to(device)
        w.eval()
        w.setup_ar_caches(max_batch_size=1, max_seq_len=4096, dtype=torch.float16, device=device)
        _models["v2"] = w
        print(">> Seed-VC v2 就绪", flush=True)
    return _models["v2"]


def _collect(gen):
    full = None
    for item in gen:
        if isinstance(item, tuple) and len(item) == 2 and item[1] is not None:
            full = item[1]
    if full is None:
        raise RuntimeError("转换没有产生音频，源音频可能太短或没有人声")
    return full


def convert(req):
    src, tgt, out = req["source"], req["target"], req["out"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    mode = req.get("mode", "v1")
    steps = int(req.get("diffusion_steps", 30))
    length_adjust = float(req.get("length_adjust", 1.0))
    t = time.time()
    with torch.no_grad():
        if mode == "v2":
            w = get_v2()
            gen = w.convert_voice_with_streaming(
                source_audio_path=src,
                target_audio_path=tgt,
                diffusion_steps=steps,
                length_adjust=length_adjust,
                intelligebility_cfg_rate=float(req.get("intel_cfg", 0.7)),
                similarity_cfg_rate=float(req.get("sim_cfg", 0.7)),
                top_p=float(req.get("top_p", 0.9)),
                temperature=float(req.get("temperature", 1.0)),
                repetition_penalty=float(req.get("repetition_penalty", 1.0)),
                convert_style=bool(req.get("convert_style", True)),
                anonymization_only=False,
                device=device,
                dtype=torch.float16,
                stream_output=True,
            )
        else:
            w = get_v1()
            gen = w.convert_voice(
                source=src,
                target=tgt,
                diffusion_steps=steps,
                length_adjust=length_adjust,
                inference_cfg_rate=float(req.get("cfg_rate", 0.7)),
                f0_condition=bool(req.get("f0", False)),
                auto_f0_adjust=bool(req.get("auto_f0", True)),
                pitch_shift=int(req.get("pitch", 0)),
                stream_output=True,
            )
        sr, wav = _collect(gen)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    sf.write(out, wav, int(sr))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"out": out, "seconds": round(time.time() - t, 1)}


serve(args.port, {"/convert": convert})
