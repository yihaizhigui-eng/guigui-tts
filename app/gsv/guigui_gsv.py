# -*- coding: utf-8 -*-
"""龟龟TTS × GPT-SoVITS 工具脚本（用 GPT-SoVITS 自带 runtime\\python.exe 运行，工作目录 = GPT-SoVITS 根目录）

子命令:
  asr   <wav>                         识别一段音频的文字，输出 @@RESULT {"text": ...}
  prep  --inputs ... --work DIR        素材处理：人声分离(可选) → 去混响(可选) → 自动切片 → 自动识别文字
  train --work DIR --exp NAME          训练：格式化(1a/1b/1c) → SoVITS → GPT
所有进度以 "@@PROGRESS 百分比 说明" 打印，结果以 "@@RESULT json" 打印，供主程序解析。
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

# 用 -I 启动时 Python 会忽略 PYTHONIOENCODING，输出会变成系统的 GBK 编码，主程序按 UTF-8 读就成了乱码
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = os.getcwd()


def ensure_g2pw_cpu():
    """整合包里一个小的多音字模型默认抢用 CUDA，在很多 Windows 机器上会报
    "CUDA_PATH is set but CUDA wasnt able to be loaded"，结果每个字的注音都失败，
    训练第一步的标注文件是空的。这里改成用 CPU 跑（模型很小，速度几乎没差别）。"""
    f = os.path.join(ROOT, "GPT_SoVITS", "text", "g2pw", "onnx_api.py")
    if not os.path.exists(f):
        return
    src = open(f, encoding="utf-8").read()
    if "GUIGUI_FORCE_CPU" in src:
        return
    OLD = '        if "CUDAExecutionProvider" in onnxruntime.get_available_providers():\n            self.session_g2pw = onnxruntime.InferenceSession(\n                onnx_path,\n                sess_options=sess_options,\n                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],\n            )\n        else:\n            self.session_g2pw = onnxruntime.InferenceSession(\n                onnx_path,\n                sess_options=sess_options,\n                providers=["CPUExecutionProvider"],\n            )'
    NEW = '        # GUIGUI_FORCE_CPU: 用 CPU 跑多音字模型，避免 CUDA 加载失败导致注音全部出错\n        self.session_g2pw = onnxruntime.InferenceSession(\n            onnx_path,\n            sess_options=sess_options,\n            providers=["CPUExecutionProvider"],\n        )'
    if OLD not in src:
        print("!! 多音字模型的代码和预期不一样，跳过自动修正", flush=True)
        return
    shutil.copy2(f, f + ".bak")
    open(f, "w", encoding="utf-8").write(src.replace(OLD, NEW))
    print(">> 已把多音字模型改成用 CPU 运行", flush=True)


def fix_search_path():
    """把整合包里指向打包者电脑的旧路径改成本机的（逻辑见 gsvpaths.py）。"""
    try:
        import importlib.util
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gsvpaths.py")
        spec = importlib.util.spec_from_file_location("gsvpaths", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        n = mod.fix_search_path(ROOT)
        if n:
            print(">> 已把整合包里指向别人电脑的路径改成本机的：%s" % ROOT, flush=True)
    except Exception as e:
        print("!! 改写软件目录里的搜索路径失败：%s" % e, flush=True)


def _ensure_distutils():
    """Python 3.12 去掉了 distutils，语音识别(funasr)还在用它。
    整合包的 python 不会自动加载 setuptools 提供的替身，这里手动补上，否则识别模型加载失败
    （报错 model 'CTTransformer' is not registered / No module named 'distutils'）"""
    try:
        import distutils  # noqa: F401
        return
    except ImportError:
        pass
    try:
        import setuptools  # noqa: F401  导入时会把 distutils 替身注册好
        import distutils  # noqa: F401
        return
    except ImportError:
        pass
    try:
        import setuptools._distutils as _d
        sys.modules["distutils"] = _d
    except Exception:
        pass


_ensure_distutils()
for p in [ROOT, os.path.join(ROOT, "GPT_SoVITS"), os.path.join(ROOT, "tools"),
          os.path.join(ROOT, "tools", "asr"), os.path.join(ROOT, "tools", "uvr5"),
          os.path.join(ROOT, "GPT_SoVITS", "BigVGAN")]:
    if p not in sys.path:
        sys.path.insert(0, p)
RUNTIME = os.path.join(ROOT, "runtime")
os.environ["PATH"] = RUNTIME + os.pathsep + os.environ.get("PATH", "")
TEMP = os.path.join(ROOT, "TEMP")
os.makedirs(TEMP, exist_ok=True)
os.environ["TEMP"] = TEMP
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["no_proxy"] = "localhost, 127.0.0.1, ::1"

PY = sys.executable
FFMPEG = os.path.join(RUNTIME, "ffmpeg.exe") if os.path.exists(os.path.join(RUNTIME, "ffmpeg.exe")) else "ffmpeg"

PRETRAINED = {
    "v2ProPlus": {
        "s2G": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth",
        "s2D": "GPT_SoVITS/pretrained_models/v2Pro/s2Dv2ProPlus.pth",
        "s1": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "s2config": "GPT_SoVITS/configs/s2v2ProPlus.json",
    },
    "v2Pro": {
        "s2G": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth",
        "s2D": "GPT_SoVITS/pretrained_models/v2Pro/s2Dv2Pro.pth",
        "s1": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "s2config": "GPT_SoVITS/configs/s2v2Pro.json",
    },
}
BERT = "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
HUBERT = "GPT_SoVITS/pretrained_models/chinese-hubert-base"
SV = "GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt"


def progress(pct, msg):
    print("@@PROGRESS %d %s" % (int(pct), msg), flush=True)


def result(obj):
    print("@@RESULT " + json.dumps(obj, ensure_ascii=False), flush=True)


def is_half():
    import torch
    if not torch.cuda.is_available():
        return False
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    if major + minor / 10 <= 6.1 or ("16" in name and major == 7 and minor == 5):
        return False
    return True


def gpu_mem_gb():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 1024 ** 3 + 0.4
    except Exception:
        pass
    return 0


def run(cmd, env_extra=None, label="", capture=False, on_line=None):
    env = os.environ.copy()
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})
    print(">> 运行:", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         bufsize=1, universal_newlines=True, encoding="utf-8", errors="replace")
    lines = []
    for line in p.stdout:
        line = line.rstrip()
        if line:
            print("   " + line, flush=True)
            lines.append(line)
            if on_line:
                try:
                    on_line(line)
                except Exception:
                    pass
    p.wait()
    if p.returncode != 0:
        raise RuntimeError("%s 失败（退出码 %s），详细原因见上面的日志" % (label or cmd[-1], p.returncode))
    return "\n".join(lines) if capture else ""


# ------------------------------------------------------------------ ASR
_asr_model = None


def get_asr():
    global _asr_model
    if _asr_model is None:
        from funasr import AutoModel
        base = os.path.join(ROOT, "tools", "asr", "models")
        _asr_model = AutoModel(
            model=os.path.join(base, "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"),
            vad_model=os.path.join(base, "speech_fsmn_vad_zh-cn-16k-common-pytorch"),
            punc_model=os.path.join(base, "punc_ct-transformer_zh-cn-common-vocab272727-pytorch"),
            disable_update=True,
        )
    return _asr_model


def parse_hotwords(hw):
    """把用户填的名词表拆成列表：支持逗号、顿号、空格、换行分隔"""
    if not hw:
        return []
    import re as _re
    if isinstance(hw, (list, tuple)):
        parts = list(hw)
    else:
        parts = _re.split(r"[,，、;；\s]+", str(hw))
    return [x.strip() for x in parts if x.strip()]


def asr_text(path, hotwords=None, strict=False):
    """识别一段音频的文字。hotwords 是这部电影里的人名、片名等专有名词，
    识别完会自动把音近的错字纠正回正确的写法。

    识别模型有个容易踩的坑：它先用 VAD 把音频切成若干段，再逐段识别；
    只要其中任意一段没吐出结果，整段音频的文字就会被清空（返回空字符串），
    看起来就像"识别不全"。所以这里加了几次退让重试：
      1) 正常识别
      2) 把 VAD 的碎片合并成整段（3~10 秒的短音频基本就只剩一段，坑就没了）
      3) 再去掉首尾静音后重试一次
    strict=True 时，全部失败会抛错让主程序显示出来，而不是返回空字符串糊弄过去。"""
    hw = parse_hotwords(hotwords)
    hot = {}
    if hw:
        hot["postprocess_hotwords"] = hw
        hot["postprocess_hotword_threshold"] = 0.8

    attempts = [
        ("正常", dict(hot)),
        ("合并碎片", dict(hot, merge_vad=True, merge_length_s=60)),
        ("去掉静音", dict(hot, merge_vad=True, merge_length_s=60, trim_silence=True)),
    ]
    last_err = None
    for i, (label, kw) in enumerate(attempts):
        src = path
        tmp = None
        try:
            if kw.pop("trim_silence", False):
                tmp = os.path.join(TEMP, "asr_trim_%d.wav" % os.getpid())
                if os.path.exists(tmp):
                    os.remove(tmp)
                subprocess.run([FFMPEG, "-nostdin", "-y", "-i", path, "-af",
                                "silenceremove=start_periods=1:start_threshold=-45dB,"
                                "areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse",
                                "-ar", "16000", "-ac", "1", tmp],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if os.path.exists(tmp) and os.path.getsize(tmp) > 2000:
                    src = tmp
            res = get_asr().generate(input=src, **kw)
            text = (res[0].get("text") or "").strip() if res else ""
            if text:
                if i:
                    print(">> 第 %d 次尝试（%s）识别成功" % (i + 1, label), flush=True)
                return text
            print(">> 第 %d 次尝试（%s）没识别出文字" % (i + 1, label), flush=True)
        except Exception as e:
            last_err = e
            print(">> 第 %d 次尝试（%s）出错：%s" % (i + 1, label, e), flush=True)
            traceback.print_exc()
        finally:
            if tmp and os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    if strict:
        if last_err:
            raise RuntimeError("识别这段音频时出错：%s" % last_err)
        raise RuntimeError("这段音频里没听出说话声。如果人声很清楚，换一段更干净的音频试试；"
                           "也可以先手填文字。")
    return ""


def cmd_asr(a):
    import soundfile as sf
    progress(10, "加载语音识别模型")
    dur = round(sf.info(a.wav).duration, 2)
    text = asr_text(a.wav, strict=True)
    result({"text": text, "dur": dur, "chars": len(text)})


# ------------------------------------------------------------------ 标点
_punc_model = None


def get_punc():
    global _punc_model
    if _punc_model is None:
        from funasr import AutoModel
        base = os.path.join(ROOT, "tools", "asr", "models")
        _punc_model = AutoModel(
            model=os.path.join(base, "punc_ct-transformer_zh-cn-common-vocab272727-pytorch"),
            disable_update=True,
        )
    return _punc_model


PUNC_PAUSE = re.compile(r"#[!！]\s*\d+(?:\.\d+)?\s*(?:ms|毫秒|s|秒)?\s*#", re.I)


def _punc_map():
    """复用主程序那套"只搬标点、不动字"的逻辑（这个脚本跑在引擎环境里，
    不导入 punc_map 就无法和界面端保持同一套规则）"""
    app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    import punc_map
    return punc_map


def _punc_one(block):
    """给一小段文字补标点（只加标点，不改字）。
    成功返回补好的文字，失败返回 None——不能悄悄把原文还回去，
    否则界面会说"加好了"，用户却看不出任何变化。"""
    try:
        res = get_punc().generate(input=block, split_size=20)
        got = (res[0].get("text") or "").strip() if res else ""
        if not got:
            return None
        # 标点模型偶尔会吃掉/重复字：字必须原样，标点才采纳
        fixed = _punc_map().merge(block, got)
        if fixed is not None:
            return fixed
        print("!! 这一句标点模型的结果对不上原文，保持原样：%r -> %r" % (block[:20], got[:20]), flush=True)
    except Exception as e:
        print("!! 标点模型出错：%s" % e, flush=True)
        traceback.print_exc()
    return None


def add_punc(text):
    """本地标点模型给稿子补标点（没配大模型时的退路）。

    这不是主路：本地模型是"书面语"标点器，只会在字缝里撒逗号句号，
    它不知道每个标点在这里会变成多少毫秒停顿、句尾升还是降。
    所以只补标点、绝不改动用户的分段：
      · 用户写的换行、空行、#!4000ms# 一个都不动（换行是镜头切点）
      · 不硬把段尾的句号改逗号（以前那样做会让整篇全是逗号、每句停得一样长）
      · 模型多给的标点只取落点，字原样保留"""
    text = (text or "").strip()
    if not text:
        return text
    m = _punc_map()
    # 按「停顿标记 + 换行」切块，标记本身原样留着重拼
    pieces = re.split(r"(" + PUNC_PAUSE.pattern + r"|\n)", text)
    blocks = [(i, x) for i, x in enumerate(pieces) if x.strip() and not PUNC_PAUSE.fullmatch(x) and x != "\n"]
    done, failed = 0, 0
    for idx, raw in blocks:
        bare = re.sub(r"\s+", "", raw)
        if len(bare) < 3 or re.search(r"[。！？!?…，,、；：]$", bare):
            continue
        got = _punc_one(bare)
        if got is None:
            failed += 1
            continue
        done += 1
        pieces[idx] = got
    out = "".join(pieces)
    if done:
        print(">> 本地标点模型补了 %d 段（没能补 %d 段）" % (done, failed), flush=True)
    # 结尾的停顿后面没有内容了，去掉，免得留一段静音
    out = re.sub(r"(" + PUNC_PAUSE.pattern + r")+\s*$", "", out, flags=re.I)
    return out.strip()


def cmd_punc(a):
    progress(20, "分析文字、补标点")
    src = open(a.text, encoding="utf-8").read()
    text = add_punc(src)
    if re.sub(r"\s+", "", text) == re.sub(r"\s+", "", src):
        raise RuntimeError("本地标点模型没能给这段文字加上标点。"
                           "想要按语气断气口，请到“设置”页填上大模型（推荐）；"
                           "也可以手动在句子之间打上逗号和句号。")
    result({"text": text})


# ------------------------------------------------------------------ PREP
def to_wav(src, dst):
    subprocess.run([FFMPEG, "-nostdin", "-y", "-i", src, "-vn", "-ac", "2", "-ar", "44100", "-acodec", "pcm_s16le", dst],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def uvr_roformer(files, out_dir, half):
    import torch
    from bsroformer import Roformer_Loader
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = "model_bs_roformer_ep_317_sdr_12.9755"
    w = os.path.join(ROOT, "tools", "uvr5", "uvr5_weights")
    model = Roformer_Loader(model_path=os.path.join(w, name + ".ckpt"), config_path=os.path.join(w, name + ".yaml"),
                            device=device, is_half=half)
    vocal_dir, other_dir = os.path.join(out_dir, "vocal"), os.path.join(out_dir, "_other")
    # 重新处理时先清掉上次的结果，否则同名文件被覆盖后会被当成“没有新文件”
    shutil.rmtree(vocal_dir, ignore_errors=True)
    shutil.rmtree(other_dir, ignore_errors=True)
    os.makedirs(vocal_dir, exist_ok=True)
    os.makedirs(other_dir, exist_ok=True)
    outs = []
    for i, f in enumerate(files):
        progress(8 + 22 * i / max(1, len(files)), "去背景音乐 %d/%d" % (i + 1, len(files)))
        before = set(os.listdir(vocal_dir))
        model._path_audio_(f, other_dir, vocal_dir, "wav")
        new = [x for x in os.listdir(vocal_dir) if x not in before]
        outs += [os.path.join(vocal_dir, x) for x in new]
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    shutil.rmtree(other_dir, ignore_errors=True)
    return outs


def main_vocal(files, out_dir, half):
    """第二道：只保留最突出的那个人声（去掉背后原片的对白、和声、残留音效）"""
    import torch
    from vr import AudioPre
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w = os.path.join(ROOT, "tools", "uvr5", "uvr5_weights", "HP5_only_main_vocal.pth")
    pre = AudioPre(agg=10, model_path=w, device=device, is_half=half)
    main, junk = os.path.join(out_dir, "main"), os.path.join(out_dir, "_junk2")
    for d in (main, junk):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)
    for i, f in enumerate(files):
        progress(30 + 12 * i / max(1, len(files)), "去掉背景里的其他人声 %d/%d" % (i + 1, len(files)))
        pre._path_audio_(f, ins_root=junk, vocal_root=main, format="wav")
    del pre
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    shutil.rmtree(junk, ignore_errors=True)
    outs = sorted(os.path.join(main, x) for x in os.listdir(main) if x.startswith("vocal_"))
    return outs or files


def dereverb(files, out_dir, half):
    import torch
    from vr import AudioPreDeEcho
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w = os.path.join(ROOT, "tools", "uvr5", "uvr5_weights", "VR-DeEchoDeReverb.pth")
    pre = AudioPreDeEcho(agg=10, model_path=w, device=device, is_half=half)
    dry, junk = os.path.join(out_dir, "dry"), os.path.join(out_dir, "_junk")
    shutil.rmtree(dry, ignore_errors=True)
    shutil.rmtree(junk, ignore_errors=True)
    os.makedirs(dry, exist_ok=True)
    os.makedirs(junk, exist_ok=True)
    for i, f in enumerate(files):
        progress(42 + 12 * i / max(1, len(files)), "去混响和回声 %d/%d" % (i + 1, len(files)))
        # 注意：这个模型的 vocal/ins 目录是反着的，干声文件名以 vocal_ 开头
        pre._path_audio_(f, vocal_root=junk, ins_root=dry, format="wav")
    del pre
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    shutil.rmtree(junk, ignore_errors=True)
    outs = sorted(os.path.join(dry, x) for x in os.listdir(dry) if x.startswith("vocal_"))
    return outs or sorted(os.path.join(dry, x) for x in os.listdir(dry))


def mossformer_clean(files, out_dir, device):
    """第四道：MossFormer2 语音增强（阿里 ClearerVoice-Studio 的模型）。
    专门干一件事：把人声从残留的音乐、音效、混响里“抠”出来。前面的模型去不掉的东西它能去掉。"""
    import numpy as np
    import torch
    import torchaudio
    app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    from cleanvoice.mossformer_clean import load_model, make_args, clean_one
    ckpt = os.path.join(os.path.dirname(app_dir), "engines", "cleanvoice", "MossFormer2_SE_48K.pt")
    if not os.path.exists(ckpt):
        raise RuntimeError("语音增强模型文件不在，请重新运行安装")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    model = load_model(ckpt, device)
    args = make_args()
    outs = []
    for i, f in enumerate(files):
        progress(50 + 6 * i / max(1, len(files)), "最后一遍人声提纯 %d/%d" % (i + 1, len(files)))
        dst = os.path.join(out_dir, "%02d_clean.wav" % i)
        try:
            clean_one(model, device, args, f, dst)
            outs.append(dst)
        except Exception:
            traceback.print_exc()
            outs.append(f)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outs


def slice_files(files, out_dir):
    import numpy as np
    from scipy.io import wavfile
    from slicer2 import Slicer
    from tools.my_utils import load_audio
    os.makedirs(out_dir, exist_ok=True)
    slicer = Slicer(sr=32000, threshold=-34, min_length=4000, min_interval=300, hop_size=10, max_sil_kept=500)
    _max, alpha = 0.9, 0.25
    n = 0
    for i, f in enumerate(files):
        progress(54 + 6 * i / max(1, len(files)), "自动切片 %d/%d" % (i + 1, len(files)))
        audio = load_audio(f, 32000)
        base = "s%02d" % i
        for chunk, start, end in slicer.slice(audio):
            tmp_max = np.abs(chunk).max()
            if tmp_max == 0:
                continue
            if tmp_max > 1:
                chunk /= tmp_max
            chunk = (chunk / tmp_max * (_max * alpha)) + (1 - alpha) * chunk
            dur = len(chunk) / 32000
            if dur < 1.2:
                continue
            wavfile.write(os.path.join(out_dir, "%s_%010d_%010d.wav" % (base, start, end)), 32000,
                          (chunk * 32767).astype(np.int16))
            n += 1
    return n


def _frame_db(a, sr=32000, w=0.03):
    import numpy as np
    fr = int(sr * w)
    n = len(a) // fr
    if n < 4:
        return None
    return 20 * np.log10(np.sqrt((a[: n * fr].reshape(n, fr) ** 2).mean(1) + 1e-10))


def score_slices(slices_dir, raw_files, sep_files):
    """给每段打“背景杂音”分：
    gap = 说话时有声、停顿时安静的程度（差值），太小说明停顿时也一直有声音，背景没去干净
    bg  = 原始素材里背景有多重（原始 - 去背景后），太重的段落残留风险大"""
    import numpy as np
    from tools.my_utils import load_audio
    raws = [load_audio(f, 32000) for f in raw_files]
    seps = [load_audio(f, 32000) for f in sep_files] if sep_files else None
    out = {}
    for name in os.listdir(slices_dir):
        try:
            idx = int(name[1:3])
            st, en = [int(x) for x in name[:-4].split("_")[-2:]]
            a = load_audio(os.path.join(slices_dir, name), 32000)
            d = _frame_db(a)
            gap, dyn = 99.0, 99.0
            if d is not None:
                hi = float(np.percentile(d, 92))
                speech = d > hi - 12
                quiet = d[~speech]
                dyn = float(hi - np.percentile(d, 10))
                if len(quiet) >= 4 and speech.sum() >= 5:
                    gap = float(np.percentile(d[speech], 30) - np.median(quiet))
                else:
                    gap = dyn * 0.6  # 几乎没有停顿的段落，按整体动态保守估计
            bg = -99.0
            if seps is not None and idx < len(raws) and idx < len(seps):
                r, v = raws[idx][st:en], seps[idx][st:en]
                m = min(len(r), len(v))
                if m > 0:
                    r, v = r[:m], v[:m]
                    bg = float(10 * np.log10(((r - v) ** 2).mean() / ((v ** 2).mean() + 1e-10) + 1e-10))
            out[name] = (round(gap, 1), round(bg, 1), round(dyn, 1))
        except Exception:
            traceback.print_exc()
    return out


def speaker_check(slices_dir, names):
    """找出“主讲人”：说话时间最多的那个声音。其他人的声音（原片对白、嘉宾、路人）都标出来不拿去训练。
    做法：每段算一个声纹，按时长加权反复求“多数人”的中心；
    整段跟主讲人不像 → 别人在说话；段内某 2 秒跟主讲人不像 → 这段里混进了别人的声音。"""
    import numpy as np
    import torch
    from sv import SV
    from tools.my_utils import load_audio
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sv = SV(device, False)
    norm = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
    embs, wins, durs = [], [], []
    for i, name in enumerate(names):
        if i % 10 == 0:
            progress(60 + 2 * i / max(1, len(names)), "找出主讲人的声音 %d/%d" % (i + 1, len(names)))
        a = load_audio(os.path.join(slices_dir, name), 16000)
        with torch.no_grad():
            e = sv.compute_embedding3(torch.from_numpy(a)[None].to(device))[0].float().cpu().numpy()
            w = None
            if len(a) > 48000:
                segs = np.stack([a[k:k + 32000] for k in range(0, len(a) - 32000 + 1, 16000)])
                w = norm(sv.compute_embedding3(torch.from_numpy(segs).to(device)).float().cpu().numpy())
        embs.append(norm(e))
        wins.append(w)
        durs.append(len(a) / 16000)
    del sv
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    E, D = np.stack(embs), np.array(durs)
    c = norm((E * D[:, None]).sum(0))
    for _ in range(5):
        sim = E @ c
        top = sim >= np.percentile(sim, 50)
        c = norm((E[top] * D[top, None]).sum(0))
    sim = E @ c
    out = {}
    for i, name in enumerate(names):
        wmin = float((wins[i] @ c).min()) if wins[i] is not None else float(sim[i])
        other = bool(sim[i] < 0.6 or wmin < 0.45)
        out[name] = (round(float(sim[i]), 3), round(wmin, 3), other)
    return out


def cmd_prep(a):
    ensure_g2pw_cpu()
    work = os.path.abspath(a.work)
    raw = os.path.join(work, "raw")
    os.makedirs(raw, exist_ok=True)
    half = is_half()
    progress(2, "整理素材")
    files = []
    for i, src in enumerate(a.inputs):
        dst = os.path.join(raw, "src%02d.wav" % i)
        if not os.path.exists(dst):
            to_wav(src, dst)
        files.append(dst)
    import soundfile as sf
    total = sum(sf.info(f).duration for f in files)
    if total < 60:
        raise RuntimeError("素材总共只有 %.0f 秒，太短了，没法训练。训练专属声音至少要 1 分钟，"
                           "最好 10 分钟以上的清晰人声。只有几十秒的素材，请直接在“声音库”里添加，同样能配音。" % total)
    raw_files, sep_files = list(files), None
    if a.uvr:
        progress(8, "加载去背景模型")
        files = sep_files = uvr_roformer(files, work, half)
        if a.strong:
            progress(30, "加载人声提纯模型")
            files = main_vocal(files, work, half)
    if a.dereverb:
        progress(42, "加载去混响模型")
        files = dereverb(files, work, half)
    if a.moss:
        import torch
        progress(50, "最后一遍人声提纯")
        files = mossformer_clean(files, os.path.join(work, "moss"),
                                 "cuda" if torch.cuda.is_available() else "cpu")
    slices = os.path.join(work, "slices")
    if os.path.isdir(slices):
        shutil.rmtree(slices)
    n = slice_files(files, slices)
    if n == 0:
        raise RuntimeError("没有切出有效的人声片段，请检查素材是否有人说话")
    progress(60, "检查每段的背景杂音")
    scores = score_slices(slices, raw_files, sep_files)
    names0 = sorted(os.listdir(slices))
    try:
        spk = speaker_check(slices, names0)
    except Exception:
        traceback.print_exc()
        spk = {}
    progress(62, "加载语音识别模型")
    get_asr()
    names = sorted(os.listdir(slices))
    items = []
    for i, name in enumerate(names):
        progress(63 + 35 * i / max(1, len(names)), "识别文字 %d/%d" % (i + 1, len(names)))
        p = os.path.join(slices, name)
        text = asr_text(p, a.hotwords)
        import soundfile as sf
        dur = sf.info(p).duration
        gap, bg, dyn = scores.get(name, (99.0, -99.0, 99.0))
        noisy = gap < 19 or bg > -14
        sim, wmin, other = spk.get(name, (1.0, 1.0, False))
        items.append({"file": name, "text": text, "dur": round(dur, 2), "keep": bool(text) and not noisy and not other,
                      "noisy": noisy, "other": other, "dyn": dyn, "bg": bg, "gap": gap, "spk": sim, "spk_min": wmin})
    with open(os.path.join(work, "items.json"), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    total = sum(x["dur"] for x in items if x["keep"])
    progress(100, "素材处理完成")
    result({"count": len(items), "minutes": round(total / 60, 1), "noisy": sum(1 for x in items if x["noisy"]),
            "other": sum(1 for x in items if x["other"])})


# ------------------------------------------------------------------ TRAIN
def cmd_reasr(a):
    """只重新识别文字（例如补了人名表之后），不重新处理音频"""
    work = os.path.abspath(a.work)
    slices = os.path.join(work, "slices")
    items_p = os.path.join(work, "items.json")
    items = json.load(open(items_p, encoding="utf-8"))
    get_asr()
    for i, x in enumerate(items):
        if i % 5 == 0:
            progress(5 + 90 * i / max(1, len(items)), "重新识别文字 %d/%d" % (i + 1, len(items)))
        p = os.path.join(slices, x["file"])
        if os.path.exists(p):
            t = asr_text(p, a.hotwords)
            if t:
                x["text"] = t
    with open(items_p, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    progress(100, "识别完成")
    result({"count": len(items)})


def merge_parts(pattern, out_path, header=None):
    lines = [header] if header else []
    for p in sorted(glob.glob(pattern)):
        with open(p, "r", encoding="utf8") as f:
            lines += [x for x in f.read().strip("\n").split("\n") if x]
        os.remove(p)
    with open(out_path, "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")


def prepare_exp_dir(opt_dir, list_path, slices, fresh=True):
    """重试训练时决定沿用还是清空上次算好的中间文件。

    素材列表（勾选的片段 + 校对后的文字）和音频本身都没变就沿用，能省十几分钟的特征提取；
    变了就必须清空，否则会拿旧标注训练，出来的声音对不上。
    返回 True 表示“沿用了旧文件”。"""
    stamp = os.path.join(opt_dir, "guigui_input.md5")
    h = hashlib.md5()
    h.update(open(list_path, "rb").read())
    names = sorted(f for f in os.listdir(slices) if f.lower().endswith(".wav")) if os.path.isdir(slices) else []
    for n in names:
        try:
            st = os.stat(os.path.join(slices, n))
            h.update(("%s|%d|%d" % (n, st.st_size, int(st.st_mtime))).encode("utf8"))
        except Exception:
            pass
    fp = h.hexdigest()
    old = ""
    try:
        with open(stamp, encoding="utf8") as f:
            old = f.read().strip()
    except Exception:
        pass
    reuse = bool(old) and old == fp and os.path.isdir(opt_dir) and bool(glob.glob(os.path.join(opt_dir, "*")))
    if fresh and not reuse:
        shutil.rmtree(opt_dir, ignore_errors=True)
    os.makedirs(opt_dir, exist_ok=True)
    try:
        with open(stamp, "w", encoding="utf8") as f:
            f.write(fp)
    except Exception:
        pass
    return reuse


def count_trainable(opt_dir, path_text, want, version):
    """SoVITS 只用“文字标注 + 声音特征 + 32k音频 + 说话人特征”四样都齐的片段，
    少一样就整批被丢掉，最后报一个看不懂的 ZeroDivisionError。这里先数清楚。"""
    have = set()
    with open(path_text, encoding="utf8") as f:
        for line in f:
            c = line.split("\t")
            if len(c) == 4 and c[1].strip():
                have.add(os.path.basename(c[0]))
    need = [(os.path.join(opt_dir, "4-cnhubert"), "声音特征", ".pt"),
            (os.path.join(opt_dir, "5-wav32k"), "32k 音频", "")]
    if "Pro" in version:  # 老版本模型不需要说话人特征
        need.append((os.path.join(opt_dir, "7-sv_cn"), "说话人特征", ".pt"))
    for _d, _n, _suf in need:
        got = set()
        if os.path.isdir(_d):
            for f in os.listdir(_d):
                got.add(f[:-len(_suf)] if _suf and f.endswith(_suf) else f)
        have &= got
        if len(have) < 5:
            raise RuntimeError("素材特征没提取完整（%s 这一项只对上 %d 段，共勾选 %d 段）。"
                               "请回到校对页点“用最强去背景重新处理”，再重新训练。"
                               % (_n, len(have), len(want)))
    return len(have)


def phoneme_smoke(items, version):
    """先用一小句试注音。整合包里那个多音字小模型在某些机器上加载失败，
    会让每一段的注音都悄悄失败、最后生成一个空标注文件，白等好几分钟。
    这里几秒钟就能发现。放在单独进程里跑，不占主进程的内存。"""
    sample = (next((x["text"] for x in items if x.get("text")), "") or "你好").strip()[:40]
    probe = os.path.join(TEMP, "guigui_probe_text.py")
    try:
        with open(probe, "w", encoding="utf8") as f:
            f.write("import sys, os\n"
                    "sys.path.insert(0, os.getcwd())\n"
                    "from text.cleaner import clean_text\n"
                    "phones, _, _ = clean_text(sys.argv[1], 'zh', sys.argv[2])\n"
                    "print('@@PROBE', len(phones))\n")
        out = run([PY, probe, sample, version], {"version": version}, "注音预检", capture=True)
    except RuntimeError:
        raise RuntimeError("文字注音这一步跑不起来，训练没法继续。这是整合包里的文字处理组件出错，"
                           "不是素材的问题。请把“帮助”页的日志发给技术支持。")
    if "@@PROBE 0" in out or "@@PROBE" not in out:
        raise RuntimeError("文字注音结果是空的，训练没法继续。请把“帮助”页的日志发给技术支持。")
    # 把实际加载到的那份多音字模型文件打到日志里，出问题时能一眼看出用的是哪一份
    where = os.path.join(ROOT, "GPT_SoVITS", "text", "g2pw", "onnx_api.py")
    try:
        with open(where, encoding="utf-8", errors="replace") as fh:
            cpu_only = "GUIGUI_FORCE_CPU" in fh.read()
        print(">> 多音字模型：%s（%s）" % (where, "CPU 版" if cpu_only else "未修正的原始版本"), flush=True)
    except Exception:
        pass
    print(">> 注音预检通过（「%s」→ %s 个音素）" % (sample, out.rsplit("@@PROBE", 1)[-1].strip()), flush=True)


def cmd_train(a):
    ensure_g2pw_cpu()
    import yaml
    version = a.version
    pre = PRETRAINED[version]
    work = os.path.abspath(a.work)
    slices = os.path.join(work, "slices")
    items = json.load(open(os.path.join(work, "items.json"), encoding="utf-8"))
    items = [x for x in items if x.get("keep") and (x.get("text") or "").strip()]
    if len(items) < 5:
        raise RuntimeError("可用的片段太少（%d 段），至少需要 5 段有文字的片段" % len(items))
    list_path = os.path.join(work, "train.list")
    with open(list_path, "w", encoding="utf-8") as f:
        for x in items:
            f.write("%s|%s|ZH|%s\n" % (os.path.join(slices, x["file"]), a.exp, x["text"].strip().replace("|", " ")))

    exp = a.exp
    opt_dir = "logs/%s" % exp
    reuse = prepare_exp_dir(opt_dir, list_path, slices, a.fresh)
    print(">> 素材和上次一样，沿用已经算好的中间文件" if reuse
          else ">> 开始/重新提取素材特征（第一次训练或者素材有改动）", flush=True)
    half = is_half()
    mem = gpu_mem_gb()
    bs2 = a.batch or max(1, min(int(mem // 2) if mem else 2, 8))
    bs1 = a.batch or max(1, min(int(mem // 2) if mem else 2, 8))
    base_env = {"version": version, "is_half": str(half), "_CUDA_VISIBLE_DEVICES": "0", "i_part": "0", "all_parts": "1",
                "inp_text": list_path, "inp_wav_dir": slices, "exp_name": exp, "opt_dir": opt_dir}

    # 1a 文本 → BERT 特征
    path_text = "%s/2-name2text.txt" % opt_dir
    if not os.path.exists(path_text) or os.path.getsize(path_text) < 10:
        progress(3, "第 1 步：分析文字（音素与 BERT 特征）")
        phoneme_smoke(items, version)
        done = [0]  # 这个脚本每处理一段就打印一次文件名，靠它显示进度，免得看着像卡住
        def _tick(line):
            if line.rstrip().lower().endswith((".wav", ".mp3", ".flac")):
                done[0] += 1
                progress(3 + min(6, int(6 * done[0] / max(1, len(items)))), "第 1 步：分析文字（%d/%d 段）"
                         % (done[0], len(items)))
        run([PY, "-s", "GPT_SoVITS/prepare_datasets/1-get-text.py"], dict(base_env, bert_pretrained_dir=BERT),
            "文字分析", on_line=_tick)
        merge_parts("%s/2-name2text-*.txt" % opt_dir, path_text)
        if len(open(path_text, encoding="utf8").read().strip().split("\n")[0].split("\t")) != 4:
            raise RuntimeError("文字注音没成功（标注文件是空的）。多半是整合包里那个小模型加载失败，"
                               "程序已经自动改成用 CPU，请重新点一次“保存并开始训练”。如果还不行，把“帮助”页的日志发给技术支持。")
    # 1b 音频 → hubert + 32k wav (+ sv)
    progress(10, "第 2 步：提取声音特征")
    run([PY, "-s", "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"],
        dict(base_env, cnhubert_base_dir=HUBERT, sv_path=SV), "声音特征提取")
    if "Pro" in version:
        run([PY, "-s", "GPT_SoVITS/prepare_datasets/2-get-sv.py"],
            dict(base_env, cnhubert_base_dir=HUBERT, sv_path=SV), "说话人特征提取")
    # 1c 语义 token
    path_sem = "%s/6-name2semantic.tsv" % opt_dir
    if not os.path.exists(path_sem) or os.path.getsize(path_sem) < 31:
        progress(18, "第 3 步：提取语义特征")
        run([PY, "-s", "GPT_SoVITS/prepare_datasets/3-get-semantic.py"],
            dict(base_env, pretrained_s2G=pre["s2G"], s2config_path=pre["s2config"]), "语义特征提取")
        merge_parts("%s/6-name2semantic-*.tsv" % opt_dir, path_sem, header="item_name\tsemantic_audio")

    for _f, _n in ((path_text, "文字标注"), (path_sem, "语义特征")):
        if not os.path.exists(_f) or len(open(_f, encoding="utf8").read().strip().split("\n")) < 2:
            raise RuntimeError("%s 没生成出来，说明前面处理素材那一步有问题。请回到校对页点“用最强去背景重新处理”。" % _n)

    # 交叉检查：SoVITS 只会用四样都齐的片段，缺什么就在这一步说清楚
    n_ok = count_trainable(opt_dir, path_text, set(x["file"] for x in items), version)
    print(">> 可用于训练的片段：%d 段（共勾选 %d 段）" % (n_ok, len(items)), flush=True)

    # 2. SoVITS 训练（音色）
    progress(25, "第 4 步：训练音色模型（SoVITS，%d 轮）" % a.sovits_epochs)
    with open(pre["s2config"], encoding="utf-8") as f:
        data = json.load(f)
    if not half:
        data["train"]["fp16_run"] = False
        bs2 = max(1, bs2 // 2)
    sovits_dir = "SoVITS_weights_%s" % version
    os.makedirs(sovits_dir, exist_ok=True)
    os.makedirs("%s/logs_s2_%s" % (opt_dir, version), exist_ok=True)
    data["train"].update({
        "batch_size": bs2, "epochs": a.sovits_epochs, "text_low_lr_rate": 0.4,
        "pretrained_s2G": pre["s2G"], "pretrained_s2D": pre["s2D"], "if_save_latest": True,
        "if_save_every_weights": True, "save_every_epoch": a.sovits_epochs, "gpu_numbers": "0",
        "grad_ckpt": False, "lora_rank": 32,
    })
    data["model"]["version"] = version
    data["data"]["exp_dir"] = data["s2_ckpt_dir"] = opt_dir
    data["save_weight_dir"] = sovits_dir
    data["name"] = exp
    data["version"] = version
    s2cfg = os.path.join(TEMP, "guigui_s2_%s.json" % exp)
    with open(s2cfg, "w", encoding="utf-8") as f:
        json.dump(data, f)
    t = time.time()
    run([PY, "-s", "GPT_SoVITS/s2_train.py", "--config", s2cfg], {"version": version, "_CUDA_VISIBLE_DEVICES": "0"}, "SoVITS 训练")
    sovits = sorted(glob.glob(os.path.join(ROOT, sovits_dir, exp + "_e*.pth")), key=os.path.getmtime)
    if not sovits:
        raise RuntimeError("SoVITS 训练结束但没找到模型文件")
    progress(60, "音色模型完成（%.0f 分钟）" % ((time.time() - t) / 60))

    # 3. GPT 训练（语气、节奏）
    progress(62, "第 5 步：训练语气模型（GPT，%d 轮）" % a.gpt_epochs)
    with open("GPT_SoVITS/configs/s1longer-v2.yaml", encoding="utf-8") as f:
        d1 = yaml.load(f.read(), Loader=yaml.FullLoader)
    if not half:
        d1["train"]["precision"] = "32"
        bs1 = max(1, bs1 // 2)
    gpt_dir = "GPT_weights_%s" % version
    os.makedirs(gpt_dir, exist_ok=True)
    os.makedirs("%s/logs_s1" % opt_dir, exist_ok=True)
    d1["train"].update({
        "batch_size": bs1, "epochs": a.gpt_epochs, "save_every_n_epoch": a.gpt_epochs,
        "if_save_every_weights": True, "if_save_latest": True, "if_dpo": False,
        "half_weights_save_dir": gpt_dir, "exp_name": exp,
    })
    d1["pretrained_s1"] = pre["s1"]
    d1["train_semantic_path"] = path_sem
    d1["train_phoneme_path"] = path_text
    d1["output_dir"] = "%s/logs_s1_%s" % (opt_dir, version)
    s1cfg = os.path.join(TEMP, "guigui_s1_%s.yaml" % exp)
    with open(s1cfg, "w", encoding="utf-8") as f:
        f.write(yaml.dump(d1, default_flow_style=False))
    run([PY, "-s", "GPT_SoVITS/s1_train.py", "--config_file", s1cfg],
        {"version": version, "_CUDA_VISIBLE_DEVICES": "0", "hz": "25hz"}, "GPT 训练")
    gpt = sorted(glob.glob(os.path.join(ROOT, gpt_dir, exp + "-e*.ckpt")), key=os.path.getmtime)
    if not gpt:
        raise RuntimeError("GPT 训练结束但没找到模型文件")
    progress(100, "训练完成")
    result({"sovits": sovits[-1], "gpt": gpt[-1], "version": version})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("asr")
    p.add_argument("wav")
    p = sub.add_parser("prep")
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--uvr", type=int, default=1)
    p.add_argument("--dereverb", type=int, default=1)
    p.add_argument("--strong", type=int, default=1)
    p.add_argument("--moss", type=int, default=1)
    p.add_argument("--hotwords", type=str, default="")
    p = sub.add_parser("reasr")
    p.add_argument("--work", required=True)
    p.add_argument("--hotwords", type=str, default="")
    p = sub.add_parser("punc")
    p.add_argument("text", help="要补标点的文字文件（UTF-8）")
    p = sub.add_parser("train")
    p.add_argument("--work", required=True)
    p.add_argument("--exp", required=True)
    p.add_argument("--version", default="v2ProPlus")
    p.add_argument("--sovits_epochs", type=int, default=8)
    p.add_argument("--gpt_epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--fresh", type=int, default=1)
    a = ap.parse_args()
    try:
        if a.cmd in ("asr", "prep", "train", "reasr", "punc"):
            fix_search_path()  # 改完要下次启动 Python 才生效，先做总比不做好
        {"asr": cmd_asr, "prep": cmd_prep, "train": cmd_train, "reasr": cmd_reasr,
         "punc": cmd_punc}[a.cmd](a)
    except Exception as e:
        traceback.print_exc()
        print("@@ERROR " + str(e), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
