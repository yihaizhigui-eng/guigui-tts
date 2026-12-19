# -*- coding: utf-8 -*-
"""检查并补全模型文件（安装程序调用；用 index-tts 的 python 运行）。
已经预先下载好的文件会跳过，只补缺的。使用 huggingface_hub 配置的模型源。
用法: python fetch_models.py <龟龟TTS根目录> [--check]
"""
import os
import sys

ROOT = os.path.abspath(sys.argv[1])
CHECK_ONLY = "--check" in sys.argv
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

IDX = os.path.join(ROOT, "engines", "index-tts", "checkpoints")
SVC = os.path.join(ROOT, "engines", "seed-vc", "checkpoints")

jobs = []
for f in ["config.yaml", "codec.pth", "feat1.pt", "feat2.pt", "gpt.pth", "multilingual_zh_ja_yue_char_del.tiktoken",
          "s2mel.pth", "wav2vec2bert_stats.pt", "qwen0.6bemo4-merge/added_tokens.json",
          "qwen0.6bemo4-merge/chat_template.jinja", "qwen0.6bemo4-merge/config.json",
          "qwen0.6bemo4-merge/generation_config.json", "qwen0.6bemo4-merge/merges.txt",
          "qwen0.6bemo4-merge/model.safetensors", "qwen0.6bemo4-merge/special_tokens_map.json",
          "qwen0.6bemo4-merge/tokenizer.json", "qwen0.6bemo4-merge/tokenizer_config.json",
          "qwen0.6bemo4-merge/vocab.json"]:
    jobs.append(("local", "IndexTeam/IndexTTS-2.5", f, IDX, None))
for f in ["config.json", "preprocessor_config.json", "model.safetensors"]:
    jobs.append(("local", "facebook/w2v-bert-2.0", f, IDX + "/hf_cache/w2v-bert-2.0", None))
jobs.append(("flat", "funasr/campplus", "campplus_cn_common.bin", IDX + "/hf_cache", "campplus_cn_common.bin"))
jobs.append(("flat", "amphion/MaskGCT", "semantic_codec/model.safetensors", IDX + "/hf_cache", "semantic_codec_model.safetensors"))
for f in ["config.json", "bigvgan_generator.pt"]:
    jobs.append(("local", "nvidia/bigvgan_v2_22khz_80band_256x", f, IDX + "/hf_cache/bigvgan", None))
for f in ["DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth", "config_dit_mel_seed_uvit_whisper_small_wavenet.yml",
          "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth", "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
          "v2/cfm_small.pth", "v2/ar_base.pth"]:
    jobs.append(("cache", "Plachta/Seed-VC", f, SVC, None))
for f in ["bsq32/bsq32_light.pth", "bsq2048/bsq2048_light.pth"]:
    jobs.append(("cache", "Plachta/ASTRAL-quantization", f, SVC, None))
jobs.append(("cache", "funasr/campplus", "campplus_cn_common.bin", SVC, None))
jobs.append(("cache", "lj1995/VoiceConversionWebUI", "rmvpe.pt", SVC, None))
for r in ["nvidia/bigvgan_v2_22khz_80band_256x", "nvidia/bigvgan_v2_44khz_128band_512x"]:
    for f in ["config.json", "bigvgan_generator.pt"]:
        jobs.append(("cache", r, f, SVC, None))
for f in ["config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json", "added_tokens.json",
          "merges.txt", "normalizer.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"]:
    jobs.append(("cache", "openai/whisper-small", f, SVC, None))
for f in ["config.json", "preprocessor_config.json", "pytorch_model.bin"]:
    jobs.append(("cache", "facebook/hubert-large-ll60k", f, SVC, None))


def cache_has(d, repo, f):
    rd = os.path.join(d, "models--" + repo.replace("/", "--"), "snapshots")
    if not os.path.isdir(rd):
        return False
    return any(os.path.exists(os.path.join(rd, s, f)) for s in os.listdir(rd))


missing = []
for kind, repo, f, d, name in jobs:
    if kind == "local":
        ok = os.path.exists(os.path.join(d, f))
    elif kind == "flat":
        ok = os.path.exists(os.path.join(d, name))
    else:
        ok = cache_has(d, repo, f)
    if not ok:
        missing.append((kind, repo, f, d, name))

print("模型文件：共 %d 个，缺少 %d 个" % (len(jobs), len(missing)), flush=True)
if CHECK_ONLY or not missing:
    sys.exit(1 if missing and CHECK_ONLY else 0)

import shutil  # noqa: E402

from huggingface_hub import hf_hub_download  # noqa: E402

for kind, repo, f, d, name in missing:
    print("  下载 %s / %s ..." % (repo, f), flush=True)
    for attempt in range(3):
        try:
            if kind == "local":
                hf_hub_download(repo, f, local_dir=d)
            elif kind == "flat":
                p = hf_hub_download(repo, f, local_dir=os.path.join(d, "_tmp"))
                shutil.move(p, os.path.join(d, name))
            else:
                hf_hub_download(repo, f, cache_dir=d)
            break
        except Exception as e:
            print("    失败(%d/3): %s" % (attempt + 1, e), flush=True)
    else:
        print("!! 下载失败：%s/%s，请检查网络后重新运行安装" % (repo, f), flush=True)
        sys.exit(2)
print("模型文件已补全", flush=True)
