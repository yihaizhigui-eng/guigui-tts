# -*- coding: utf-8 -*-
"""IndexTTS-2.5 引擎进程：情绪 / 语气克隆配音。

由主程序用 engines/index-tts/.venv 里的 python 启动，工作目录 = engines/index-tts
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.getcwd()
sys.path.insert(0, REPO)


from worker_base import serve  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=9882)
ap.add_argument("--model_dir", default=os.path.join(REPO, "checkpoints"))
ap.add_argument("--fp32", action="store_true")
args = ap.parse_args()

print(">> 正在加载 IndexTTS-2.5 模型（第一次大约需要 1~3 分钟）...", flush=True)
t0 = time.time()
import torch  # noqa: E402

_orig_load = torch.load


def _load_compat(*a, **k):  # 本地模型文件可信，兼容旧格式的权重
    k.setdefault("weights_only", False)
    return _orig_load(*a, **k)


torch.load = _load_compat
from indextts.infer_v2_5 import IndexTTS2, QwenEmotion  # noqa: E402

tts = IndexTTS2(
    cfg_path=os.path.join(args.model_dir, "config.yaml"),
    model_dir=args.model_dir,
    use_bf16=not args.fp32,
    use_cuda_kernel=False,
    use_qwen_emo=False,
)
print(">> IndexTTS-2.5 加载完成，用时 %.1f 秒" % (time.time() - t0), flush=True)


def _ensure_qwen():
    if getattr(tts, "qwen_emo", None) is None:
        print(">> 首次使用“按文字描述情绪”，加载情绪理解模型...", flush=True)
        tts.qwen_emo = QwenEmotion(os.path.join(args.model_dir, tts.cfg.qwen_emo_path))


def infer(req):
    text = (req.get("text") or "").strip()
    if not text:
        raise ValueError("文本为空")
    out = req["out"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    mode = req.get("emo_mode", "none")
    kw = dict(
        spk_audio_prompt=req["spk"],
        text=text,
        output_path=out,
        lang=req.get("lang", "ZH"),
        use_random=bool(req.get("use_random", False)),
        interval_silence=int(req.get("interval_silence", 200)),
        duration_factor=float(req.get("duration_factor", 1.0)),
        max_text_tokens_per_segment=int(req.get("max_tokens", 120)),
        verbose=True,
    )
    alpha = float(req.get("emo_alpha", 1.0))
    if mode == "audio" and req.get("emo_audio"):
        kw.update(emo_audio_prompt=req["emo_audio"], emo_alpha=alpha)
    elif mode == "vector":
        vec = [float(x) for x in req.get("emo_vector", [0] * 8)][:8]
        if sum(vec) > 0:
            kw.update(emo_vector=vec, emo_alpha=alpha)
    elif mode in ("text", "auto"):
        _ensure_qwen()
        kw.update(use_emo_text=True, emo_alpha=alpha)
        if mode == "text" and (req.get("emo_text") or "").strip():
            kw.update(emo_text=req["emo_text"].strip())
    # 采样参数：这几个会被 infer 透传给 transformers 的 generate，
    # 没传就用模型自己的默认值（跟界面加这些参数之前的效果完全一样）
    for key in ("temperature", "top_p", "top_k", "repetition_penalty"):
        if req.get(key) is not None:
            kw[key] = float(req[key]) if key != "top_k" else int(req[key])
    if req.get("max_tokens") is not None:
        kw["max_text_tokens_per_segment"] = int(req["max_tokens"])
    t = time.time()
    tts.infer(**kw)
    if not os.path.exists(out):
        raise RuntimeError("模型没有生成音频，请换一段参考音频或缩短文本再试")
    return {"out": out, "seconds": round(time.time() - t, 1)}


serve(args.port, {"/infer": infer})
