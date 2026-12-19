# -*- coding: utf-8 -*-
"""龟龟TTS 主程序：本地服务 + 独立窗口界面。

  - 管理三个引擎进程（GPT-SoVITS / IndexTTS-2.5 / Seed-VC），一次只开一个，省显存
  - 任务排队（显卡只有一块，所有生成/训练排队执行）
  - 声音库、训练素材、作品库都存在 data\\ 目录
"""
import json
import os
import queue
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
import director
import llm
import numpy as np
import punctuate
import pauseplan
import ratemodel
import refprep
import textnorm
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from prosody import speakable_end, shape_prosody

from humanize import BreathBank, breath_into_pause, harvest_breaths, room_noise
from postfx import compress, convolve_room, make_ir, peak_normalize

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
DATA = ROOT / "data"

# 用 pythonw 启动时没有控制台，把输出写到日志文件里
if sys.stdout is None or sys.stderr is None:
    (DATA / "logs").mkdir(parents=True, exist_ok=True)
    _f = open(DATA / "logs" / "console.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _f
    sys.stderr = sys.stderr or _f
ENGINES = ROOT / "engines"
GSV = ENGINES / "GPT-SoVITS"
IDX = ENGINES / "index-tts"
SVC = ENGINES / "seed-vc"
GSV_PY = GSV / "runtime" / "python.exe"
IDX_PY = IDX / ".venv" / "Scripts" / "python.exe"
SVC_PY = SVC / ".venv" / "Scripts" / "python.exe"
FFMPEG = GSV / "runtime" / "ffmpeg.exe"
PORT = 18860

for d in ["voices", "outputs", "uploads", "train", "logs", "engine"]:
    (DATA / d).mkdir(parents=True, exist_ok=True)

NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def dec(b: bytes) -> str:
    """子进程输出解码：优先 UTF-8，不行再按中文 Windows 的 GBK"""
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("gbk", "replace")


def log(*a):
    msg = "[%s] %s" % (datetime.now().strftime("%H:%M:%S"), " ".join(str(x) for x in a))
    print(msg, flush=True)
    try:
        with open(DATA / "logs" / "app.log", "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    except Exception:
        pass


def now_id(prefix=""):
    return prefix + datetime.now().strftime("%m%d%H%M%S") + uuid.uuid4().hex[:4]


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(DATA.resolve())).replace("\\", "/")


def data_path(r: str) -> Path:
    """把前端传来的相对路径变回 data 目录下的真实路径（防止越界）"""
    p = (DATA / r).resolve()
    if not str(p).startswith(str(DATA.resolve())):
        raise HTTPException(400, "路径不合法")
    return p


def url_of(p: Path) -> str:
    return "/data/" + rel(p) + "?t=%d" % int(Path(p).stat().st_mtime)


def child_env(extra=None):
    env = os.environ.copy()
    env["PATH"] = str(GSV / "runtime") + os.pathsep + env.get("PATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["no_proxy"] = "localhost,127.0.0.1,::1"
    env["NO_PROXY"] = "localhost,127.0.0.1,::1"
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    if extra:
        env.update(extra)
    return env


def kill_tree(pid):
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
        else:
            os.kill(pid, 9)
    except Exception:
        pass


# ---------------------------------------------------------------- 音频工具
def ffmpeg(*args):
    exe = str(FFMPEG) if FFMPEG.exists() else "ffmpeg"
    r = subprocess.run([exe, "-nostdin", "-y", "-hide_banner", "-loglevel", "error", *map(str, args)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError("音频转换失败：" + r.stderr.decode("utf-8", "replace")[-300:])


def to_wav(src: Path, dst: Path, sr=44100, start=None, dur=None):
    args = []
    if start is not None:
        args += ["-ss", "%.3f" % start]
    args += ["-i", str(src)]
    if dur is not None:
        args += ["-t", "%.3f" % dur]
    args += ["-vn", "-ac", "1", "-ar", str(sr), "-acodec", "pcm_s16le", str(dst)]
    ffmpeg(*args)


def duration(p: Path) -> float:
    try:
        return float(sf.info(str(p)).duration)
    except Exception:
        return 0.0


# ---------------------------------------------------------------- 引擎管理
class Engine:
    def __init__(self, key, name, py, args, cwd, port, env=None, health="/health"):
        self.key, self.name, self.py, self.args, self.cwd, self.port = key, name, py, args, cwd, port
        self.env, self.health = env or {}, health
        self.proc: Optional[subprocess.Popen] = None
        self.state = "stopped"
        self.lock = threading.RLock()
        self.logfile = DATA / "logs" / ("engine_%s.log" % key)
        self.last_line = ""
        self.extra = {}

    def installed(self):
        return Path(self.py).exists()

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def ping(self):
        try:
            httpx.get("http://127.0.0.1:%d%s" % (self.port, self.health), timeout=2)
            return True
        except Exception:
            return False

    def _pump(self, proc):
        with open(self.logfile, "a", encoding="utf-8") as f:
            for line in iter(proc.stdout.readline, b""):
                s = dec(line).rstrip()
                if s:
                    f.write(s + "\n")
                    f.flush()
                    if not s.startswith(" ") and len(s) < 300:
                        self.last_line = s

    def ensure(self, job=None):
        with self.lock:
            if self.alive() and self.state == "running":
                return
            if not self.installed():
                raise RuntimeError("软件还没安装完整，请重新双击“安装.bat”")
            for e in ENGINES_ALL.values():  # 一次只开一个引擎，显存不够同时放
                if e is not self:
                    e.stop()
            self.state = "starting"
            with open(self.logfile, "w", encoding="utf-8") as f:
                f.write("== 启动 %s %s ==\n" % (self.name, datetime.now()))
            cmd = [str(self.py), *self.args]
            log("启动引擎", self.key, cmd)
            self.proc = subprocess.Popen(cmd, cwd=str(self.cwd), env=child_env(self.env), stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
            threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
            t0 = time.time()
            while True:
                if self.proc.poll() is not None:
                    self.state = "stopped"
                    raise RuntimeError("声音模型加载失败，请把“帮助”页的详细记录发给技术支持：\n%s" % self.tail(6))
                if self.ping():
                    break
                if job:
                    job.msg = "正在加载声音模型，第一次使用约需 1~3 分钟（已等 %d 秒）" % (time.time() - t0)
                    if job.cancelled:
                        self.stop()
                        raise RuntimeError("已取消")
                if time.time() - t0 > 1200:
                    self.stop()
                    raise RuntimeError("声音模型加载超时，请重启软件再试")
                time.sleep(1.5)
            self.state = "running"
            self.extra = {}
            log("引擎就绪", self.key, "%.0fs" % (time.time() - t0))

    def stop(self):
        with self.lock:
            if self.proc is not None:
                log("关闭引擎", self.key)
                kill_tree(self.proc.pid)
                try:
                    self.proc.wait(10)
                except Exception:
                    pass
            self.proc = None
            self.state = "stopped"
            self.extra = {}

    def tail(self, n=40):
        try:
            lines = self.logfile.read_text("utf-8", "replace").splitlines()
            return "\n".join(lines[-n:])
        except Exception:
            return ""

    def post(self, path, payload, timeout=None):
        r = httpx.post("http://127.0.0.1:%d%s" % (self.port, path), json=payload, timeout=timeout)
        try:
            data = r.json()
        except Exception:
            raise RuntimeError("引擎返回异常：HTTP %s" % r.status_code)
        if not data.get("ok"):
            raise RuntimeError(data.get("error") or "引擎出错")
        return data


GSV_CFG = DATA / "engine" / "gsv_tts_infer.yaml"
GSV_BASES = {
    "v2ProPlus": ("GPT_SoVITS/pretrained_models/s1v3.ckpt", "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth"),
    "v5": ("GPT_SoVITS/pretrained_models/s1v3.ckpt", "GPT_SoVITS/pretrained_models/gsv-v5-pretrained/s2Gv5turbo.pth"),
}


def write_gsv_cfg():
    GSV_CFG.write_text(
        "custom:\n"
        "  bert_base_path: GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large\n"
        "  cnhuhbert_base_path: GPT_SoVITS/pretrained_models/chinese-hubert-base\n"
        "  device: cuda\n"
        "  is_half: true\n"
        "  t2s_weights_path: %s\n"
        "  version: v2ProPlus\n"
        "  vits_weights_path: %s\n" % GSV_BASES["v2ProPlus"], encoding="utf-8")


write_gsv_cfg()

ENGINES_ALL = {
    "gsv": Engine("gsv", "GPT-SoVITS 配音引擎", GSV_PY,
                  ["-I", "api_v2.py", "-a", "127.0.0.1", "-p", "9881", "-c", str(GSV_CFG)], GSV, 9881, health="/docs"),
    "index": Engine("index", "IndexTTS 情绪引擎", IDX_PY,
                    ["-u", str(APP_DIR / "workers" / "indextts_worker.py"), "--port", "9882"], IDX, 9882,
                    env={"HF_HUB_OFFLINE": "1"}),
    "seed": Engine("seed", "Seed-VC 变声引擎", SVC_PY,
                   ["-u", str(APP_DIR / "workers" / "seedvc_worker.py"), "--port", "9883"], SVC, 9883,
                   env={"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(SVC / "checkpoints")}),
}


# ---------------------------------------------------------------- 任务队列
class Job:
    def __init__(self, kind, title, fn, params):
        self.id = now_id("j")
        self.kind, self.title, self.fn, self.params = kind, title, fn, params
        self.status = "queued"
        self.progress = 0
        self.msg = "排队中"
        self.logs = []
        self.result = None
        self.error = None
        self.created = time.time()
        self.started = None
        self.ended = None
        self.cancelled = False
        self.proc = None
        # 下面两个是给“边生成边试听”用的：已经合成到哪几段、临时文件放在哪
        self.segs = None
        self.seg_dir = None
        # 每段的导演信息 [(重音下标, 要气口, 情绪倍率, 重音词字符区间), ...]。
        # “边做边听”也要用，不然试听里没有重音，跟最终成品听着不一样。
        self.seg_info = None
        self.intonation = 1.0     # 边做边听时按这个强度补升降调，跟正式成品一致

    def add_log(self, s):
        self.logs.append(s)
        if len(self.logs) > 400:
            self.logs = self.logs[-300:]

    def view(self, full=False):
        return {
            "id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
            "progress": self.progress, "msg": self.msg, "result": self.result, "error": self.error,
            "created": self.created, "started": self.started, "ended": self.ended,
            "logs": self.logs[-80:] if full else [],
        }


JOBS: dict = {}
JOBQ: "queue.Queue[Job]" = queue.Queue()


BUSY_MSG = "现在有任务在做（%s），等它做完或点底部“取消”之后再开始新的。显卡一次只能干一件事，同时开两个都会变慢、还可能出错。"


def current_busy():
    """正在跑或排队中的任务（一次只允许一个）"""
    run = [j for j in JOBS.values() if j.status == "running"]
    que = [j for j in JOBS.values() if j.status == "queued"]
    return (run + que)[0] if (run or que) else None


def ensure_idle():
    j = current_busy()
    if j:
        raise HTTPException(409, BUSY_MSG % (j.title or j.kind))


def submit(kind, title, fn, params):
    j = Job(kind, title, fn, params)
    JOBS[j.id] = j
    JOBQ.put(j)
    # 只保留最近的 100 个
    if len(JOBS) > 100:
        for k in sorted(JOBS, key=lambda k: JOBS[k].created)[:len(JOBS) - 100]:
            if JOBS[k].status in ("done", "error", "cancelled"):
                JOBS.pop(k, None)
    return j


def job_loop():
    while True:
        j = JOBQ.get()
        if j.cancelled:
            j.status = "cancelled"
            continue
        j.status, j.started, j.msg = "running", time.time(), "开始"
        log("任务开始", j.kind, j.title)
        try:
            j.result = j.fn(j, **j.params)
            j.status, j.progress, j.msg = "done", 100, "完成"
        except Exception as e:
            j.error = str(e)
            j.status = "cancelled" if j.cancelled else "error"
            j.msg = "已取消" if j.cancelled else "失败"
            j.add_log(traceback.format_exc())
            log("任务失败", j.kind, e)
        j.ended = time.time()


threading.Thread(target=job_loop, daemon=True).start()


def run_gsv_script(job, args, pmin=0, pmax=100):
    """在 GPT-SoVITS 环境里运行 guigui_gsv.py，解析进度"""
    if not GSV_PY.exists():
        raise RuntimeError("软件还没安装完整，请重新双击“安装.bat”")
    cmd = [str(GSV_PY), "-I", str(APP_DIR / "gsv" / "guigui_gsv.py"), *map(str, args)]
    log("运行", cmd)
    p = subprocess.Popen(cmd, cwd=str(GSV), env=child_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         creationflags=NO_WINDOW)
    job.proc = p
    res, err = None, None
    logf = open(DATA / "logs" / ("job_%s.log" % job.id), "w", encoding="utf-8")
    try:
        for raw in iter(p.stdout.readline, b""):
            s = dec(raw).rstrip()
            if not s:
                continue
            logf.write(s + "\n")
            logf.flush()
            if s.startswith("@@PROGRESS"):
                parts = s.split(" ", 2)
                try:
                    job.progress = pmin + (pmax - pmin) * int(parts[1]) / 100
                except Exception:
                    pass
                job.msg = parts[2] if len(parts) > 2 else job.msg
                job.add_log("▶ " + job.msg)
            elif s.startswith("@@RESULT"):
                res = json.loads(s[len("@@RESULT "):])
            elif s.startswith("@@ERROR"):
                err = s[len("@@ERROR "):]
            else:
                job.add_log(s)
                m = re.search(r"[Ee]poch[ =:]*(\d+)", s)
                if m and "训练" in job.msg:
                    job.msg = re.sub(r"（第 \d+ 轮）$", "", job.msg) + "（第 %s 轮）" % m.group(1)
        p.wait()
    finally:
        logf.close()
        job.proc = None
    if job.cancelled:
        raise RuntimeError("已取消")
    if p.returncode != 0 or err:
        raise RuntimeError(err or "处理失败（退出码 %s），请到任务日志里查看原因" % p.returncode)
    return res or {}


# ---------------------------------------------------------------- 声音库
VOICES = DATA / "voices"


def voice_dir(vid) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", vid or ""):
        raise HTTPException(400, "声音编号不合法")
    return VOICES / vid


def load_voice(vid):
    p = voice_dir(vid) / "voice.json"
    if not p.exists():
        raise HTTPException(404, "找不到这个声音，可能已被删除")
    return json.loads(p.read_text("utf-8"))


def save_voice(v):
    d = voice_dir(v["id"])
    d.mkdir(parents=True, exist_ok=True)
    (d / "voice.json").write_text(json.dumps(v, ensure_ascii=False, indent=1), "utf-8")


def _clip_chars(text):
    """参考文字的实际字数（标点、空白不算）"""
    return len(re.sub(r"[^\w一-鿿]", "", strip_pauses(text or "")))


# 参考片段的文字必须跟片段里真正说了多少字对得上。
# 引擎是拿这段文字去跟参考音频逐字对齐、学发音的：字数对不上，
# 学到的就是错位的读音和声调（该读 qǐ 的读成 qí、三声读成四声）。
# 实测中文解说语速中位数 4.9 字/秒、最快 5.8 字/秒，真人快嘴也就 8 字/秒，
# 所以超过 9 字/秒就一定对不上了。
CLIP_MAX_RATE = 9.0
# 判断“这段文字是不是整段参考音频的文稿”的下限：
# 真实说话的语速不会低于 3 字/秒，低于它就说明文字本来就只对应片段。
CLIP_WHOLE_MIN_RATE = 3.0
# 拿不到语速时退让用的估计值
CLIP_FALLBACK_RATE = 6.0


def clip_rate(v):
    """这个声音说话大概几字/秒。
    只有“文字长度 / 整段参考音频时长”落在正常语速范围内，才能认定这段文字
    是整段音频的文稿，那时算出来的才是真实的语速；否则用退让值。"""
    c = v.get("clip") or {}
    n = _clip_chars(c.get("text"))
    ref_dur = float(v.get("ref_dur") or 0)
    if n and ref_dur > 0.5:
        r = n / ref_dur
        if CLIP_WHOLE_MIN_RATE <= r <= CLIP_MAX_RATE:
            return r, True
    return CLIP_FALLBACK_RATE, False


def clip_check(v):
    """这个声音的参考文字和参考片段对得上吗"""
    c = v.get("clip") or {}
    dur = round(float(c.get("end", 0)) - float(c.get("start", 0)), 2)
    n = _clip_chars(c.get("text"))
    rate = round(n / dur, 1) if dur > 0.2 else 0.0
    spk_rate, whole = clip_rate(v)
    budget = max(1, int(dur * spk_rate))
    out = {"chars": n, "sec": dur, "rate": rate, "budget": budget, "spk_rate": round(spk_rate, 1),
           "empty": not n, "too_long": bool(n) and n > budget, "whole_text": whole}
    if whole and n:
        # 这段文字整段念下来大约要几秒（用来建议把片段拉长到多少）
        out["suggest_sec"] = round(min(10.0, max(3.0, n / spk_rate)), 2)
    return out


def fit_clip_text(text, dur, spk_rate=CLIP_FALLBACK_RATE):
    """参考文字比音频长太多时，截到跟音频对得上的长度（尽量停在标点上）。
    返回 (要用的文字, 是否截过)。截短远好过让引擎拿错位的文字去学发音。"""
    text = strip_pauses(text or "").strip()
    budget = max(1, int(max(1.0, dur) * spk_rate))
    if _clip_chars(text) <= budget:
        return text, False
    out, n = [], 0
    for ch in text:
        if n >= budget:
            break
        out.append(ch)
        if re.match(r"[\w一-鿿]", ch):
            n += 1
    cut = "".join(out)
    for i in range(len(cut) - 1, max(len(cut) // 2, 1), -1):
        if cut[i] in "，。！？、,.!?;；：":
            return cut[:i + 1], True
    return cut, True


def voice_view(v):
    d = voice_dir(v["id"])
    out = dict(v)
    for k in ["ref", "clip"]:
        f = d / ("%s.wav" % k)
        out[k + "_url"] = url_of(f) if f.exists() else None
    out["trained"] = bool(v.get("gsv"))
    out["clip_check"] = clip_check(v)
    # 素材体检：让用户看得见"为什么这个声音听起来别扭"。
    # 不体检的话，"音量太小""底噪偏高""录音削顶了"这些只能靠猜。
    try:
        out["ref_check"] = refprep.analyze(d / "ref.wav")
    except Exception:
        out["ref_check"] = None
    return out


def rebuild_voice_cuts(v):
    """根据完整参考音频，重做 3~10 秒片段（GPT-SoVITS 用）以及 15 秒/25 秒版本

    **参考音频要提纯**：IndexTTS2 / Seed-VC 都是零样本克隆，只听参考音频的
    声学特征。素材里音量不对、有直流偏置、头尾一大段静音，
    这些都会被当成"这个人的嗓音特征"学走——合成出来发虚、发闷、或者自带底噪。
    所以这里先把素材提纯（去直流 → 掐头尾静音 → 响度/峰值归一），
    再切出各个引擎用的片段。

    注意：**降噪不在这里做**。降噪会削掉气声和齿音，
    那是"真人感"要用的东西；真要降噪应该做在训练数据集那条链上。
    """
    d = voice_dir(v["id"])
    ref = d / "ref.wav"
    dur = duration(ref)
    c = v.get("clip") or {}
    start = max(0.0, float(c.get("start", 0)))
    end = float(c.get("end", min(dur, start + 8)))
    end = min(end, dur)
    if end - start < 3 or end - start > 10:
        raise HTTPException(400, "配音参考片段要在 3~10 秒之间，现在是 %.1f 秒" % (end - start))
    to_wav(ref, d / "clip.wav", sr=32000, start=start, dur=end - start)
    s15 = start if dur - start >= 6 else 0
    to_wav(ref, d / "ref_15.wav", start=s15, dur=min(15, dur - s15))
    to_wav(ref, d / "ref_25.wav", start=s15, dur=min(25, dur - s15))

    # 提纯：把上面切好的片段再收拾一遍，给零样本克隆的引擎当特征源。
    # IndexTTS2 的甜点区是 10~30 秒、最佳约 15 秒——ref_15 正落在这儿，
    # 所以提纯的对象就是**片段本身**，不是整份素材。
    #
    # 为什么必须提纯：IndexTTS2 是零样本克隆，只听参考音频的声学特征。
    # 素材音量不对、有直流偏置、头尾带一段静音——这些都会被当成
    # "这个人的嗓音特征"学走，合成出来发虚、发闷、自带底噪。
    #
    # 注意：**降噪不在这里做**。降噪会削掉气声和齿音，
    # 那是"真人感"要用的东西；真要降噪应该做在训练数据集那条链上。
    clean_info = {}
    for src_name, dst_name in (("ref_15.wav", "ref_15c.wav"), ("ref_25.wav", "ref_25c.wav")):
        src, dst = d / src_name, d / dst_name
        if not src.exists():
            continue
        try:
            clean_info[dst_name] = refprep.purify(src, dst, sr=24000)
        except Exception:
            # 提纯失败不该让整个声音保存失败，退回用未提纯的版本
            pass
    v["ref_clean"] = clean_info or None

    v["clip"] = {"start": round(start, 2), "end": round(end, 2), "text": (c.get("text") or "").strip()}
    v["ref_dur"] = round(dur, 2)


# ---------------------------------------------------------------- 呼吸库
# 真人录音里，说话前后会有呼吸；TTS 是干声，一路念下来中间一点气都没有，
# 这是"机器感"最大的来源。解法是从**这个声音自己的素材**里把呼吸采出来，
# 混回合成结果——用别人的呼吸和自己的音色对不上，一听就假。
# 采好之后缓存在 voices/<id>/breath.wav，素材换了可以重新采。

def _breath_sources(vid):
    """找可采呼吸的素材。

    优先级从高到低：
    1. 声音库里的原始上传文件（upload*.wav）——未经任何清洗，
       呼吸和房间底噪都在里面，这是最好的来源
    2. 这个声音的完整参考音频 ref.wav
    3. 训练任务的原始输入（data/train/<tid>/input 里的上传原片）
    4. 训练任务的切片（切片里的静音是清洗过的，可能已经没有呼吸了）

    为什么要留原始录音：清洗链（去音乐→去他人声→去混响→强降噪）会把
    呼吸和气声一起削掉——那正是"机器感"的来源之一。
    真人感只能从原始素材里取。
    """
    out = []
    d = voice_dir(vid)
    for p in sorted(d.glob("upload*")):
        out.append(p)
    f = d / "ref.wav"
    if f.exists():
        out.append(f)
    try:
        v = load_voice(vid)
    except Exception:
        v = None
    if v and v.get("gsv"):
        for td in sorted(TRAIN.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                m = load_tmeta(td.name)
            except Exception:
                continue
            if m.get("voice_id") != vid:
                continue
            # 原始输入文件（没被清洗过）
            ind = td / "input"
            if ind.exists():
                out.extend(sorted(ind.glob("*")))
            # 训练用的切片（退而求其次）
            items = json.loads((td / "items.json").read_text("utf-8")) \
                if (td / "items.json").exists() else []
            for it in items:
                if it.get("keep"):
                    out.append(td / "slices" / it["file"])
            break
    return out


def _build_breath_bank(vid):
    """采呼吸库并缓存。采不到就返回 None（不影响主流程）。"""
    if not vid:
        return None
    d = voice_dir(vid)
    srcs = _breath_sources(vid)
    if not srcs:
        return None
    try:
        bank = harvest_breaths(srcs, sr=32000, max_n=60)
        # 采不到真呼吸就用合成的补上——数字静音的机器感比合成气口明显得多
        bank.ensure_synth(n=8, seed=random.randint(0, 2 ** 31 - 1))
        # **房间底噪也必须有**。素材念得很满的时候（比如苏念那份，
        # 有声占比 94.2%，最长静音才 0.40 秒）根本采不到底噪，
        # 成品静音处就是 −180 dB 的数字零——耳朵对"绝对干净"极其敏感，
        # 这是"一听就是合成的"的一大来源。缺了就合成一层低频底噪。
        bank.ensure_noise(seed=random.randint(0, 2 ** 31 - 1))
        if len(bank):
            bank.save(d / "breath.wav")
            return bank
    except Exception as e:
        print("!! 采呼吸失败：", e, flush=True)
    return None


def _get_breath_bank(vid):
    """读缓存的呼吸库；没有就现采一次。"""
    if not vid:
        return None
    d = voice_dir(vid)
    bank = BreathBank.load(d)
    if bank is not None and len(bank):
        # 缓存里只有合成呼吸（素材当时采不到）时，重新采一次——
        # 用户可能后来换了更好的原始录音
        return bank
    return _build_breath_bank(vid)


# ---------------------------------------------------------------- 作品
OUTPUTS = DATA / "outputs"


PREVIEWS = DATA / "previews"


def preview_text(text, max_chars=60):
    """截一小段用来试听：取开头那一句（已经按停顿切开的第一段），最多 max_chars 字。
    这样听的是真实效果，又不用等整篇做完。"""
    for seg, _ in split_pauses(text):
        seg = (seg or "").strip()
        if seg:
            if len(seg) <= max_chars:
                return seg
            cut = seg[:max_chars]
            # 别把话说一半断在词中间：能停在标点上就停
            for ch in "，。！？、,.!?;；：":
                i = cut.rfind(ch)
                if i >= max_chars // 2:
                    return cut[:i + 1]
            return cut
    return ""


def new_output(engine_tag, text_hint="", preview=False):
    base = PREVIEWS if preview else OUTPUTS
    day = base / datetime.now().strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    # 文件名只留前几个字，并且先把停顿标记整段去掉，否则 #!4000ms# 会变成 4000ms 混进名字里
    hint = strip_pauses(text_hint or "")
    hint = re.sub(r"[\\/:*?\"<>|\s，。！？、,.!?；;：:“”\"'（）()\[\]【】#!]+", "", hint)[:12]
    name = "%s_%s%s.wav" % (datetime.now().strftime("%H%M%S"), engine_tag, ("_" + hint) if hint else "")
    return day / name


def finish_output(path: Path, meta: dict):
    meta = dict(meta)
    meta["created"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta["dur"] = round(duration(path), 2)
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    return {"file": rel(path), "url": url_of(path), "dur": meta["dur"], "name": path.name,
            "engine": meta.get("engine", ""), "voice": meta.get("voice", ""), "text": meta.get("text", "")}


def prepare_segments(text, use_punc=True, min_gap=None):
    """切段 + 解析导演标注。

    返回 (segs, seg_info)
    segs     [(文字(带记号), 停顿秒数), ...]
    seg_info [(重音下标列表, 要气口, 情绪倍率, 重音词字符区间), ...]  跟 segs 一一对应
             第 4 项是 [(起字符, 止字符), ...]，用来做词级重音（见 emphasis.py）

    记号必须在这一步之后才从文字里剥掉：引擎不认 {{}}，
    送给引擎的正文要是干净的，但重音下标要按剥掉记号之后的正文算。

    **文本归一化也在这里做**（数字、日期、单位 → 该念出来的中文）。
    放在这里而不是送给引擎之前，是因为：
    - 重音下标是按**剥掉记号之后的正文**算的，
      归一化会改变字数（"3.5万" → "三点五万"），
      如果归一化在切段之后做，下标就对不上音频了
    - 停顿分布是按字数算的，归一化后字数变了，分布也要跟着变
    所以顺序是：归一化 → 切段 → 解析记号。
    """
    text = textnorm.normalize(text)
    segs = tts_segments(text, use_punc=use_punc, min_gap=min_gap)
    info = []
    for seg, _ in segs:
        body, accents, breath, emo, spans = director.parse_segment(seg)
        info.append((accents, breath, emo, spans))
    return segs, info


def strip_dir_marks(text):
    """把导演记号从文字里去掉（送给引擎的正文）"""
    return director.strip_marks(text or "")


# ---------------------------------------------------------------- 具体任务
def _load_gsv_weights(job, eng, gpt, sovits):
    """把指定的音色/语气模型装进引擎（已经装好就跳过）"""
    if eng.extra.get("gpt") != gpt:
        job.msg = "加载声音模型"
        r = httpx.get("http://127.0.0.1:9881/set_gpt_weights", params={"weights_path": gpt}, timeout=600)
        if r.status_code != 200:
            raise RuntimeError("加载 GPT 模型失败：" + r.text[:300])
        eng.extra["gpt"] = gpt
    if eng.extra.get("sovits") != sovits:
        job.msg = "加载声音模型"
        r = httpx.get("http://127.0.0.1:9881/set_sovits_weights", params={"weights_path": sovits}, timeout=600)
        if r.status_code != 200:
            raise RuntimeError("加载 SoVITS 模型失败：" + r.text[:300])
        eng.extra["sovits"] = sovits


def gsv_model_label(v, base="auto"):
    """这个声音这次会用哪个模型（给界面显示用）"""
    if v.get("gsv") and base in ("auto", "trained"):
        return "专属模型"
    key = base if base in GSV_BASES else (v.get("base") if v.get("base") in GSV_BASES else "v2ProPlus")
    return {"v2ProPlus": "通用模型 A", "v5": "通用模型 B"}.get(key, "通用模型")


def job_gsv_tts(job, voice_id, text, base="auto", speed=1.0, temperature=1.0, top_k=15, top_p=1.0,
                rep=1.35, split="cut5", interval=0.3, seed=-1, lang="zh", punc=True, intonation=1.0,
                human=0.0, room=0.0):
    v = load_voice(voice_id)
    d = voice_dir(voice_id)
    clip = d / "clip.wav"
    if not clip.exists():
        raise RuntimeError("这个声音还没有设置 3~10 秒的配音参考片段，请到“声音库”里设置")
    eng = ENGINES_ALL["gsv"]
    job.msg = "准备中"
    eng.ensure(job)
    if v.get("gsv") and base in ("auto", "trained"):
        gpt, sovits = v["gsv"]["gpt"], v["gsv"]["sovits"]
    else:
        key = base if base in GSV_BASES else (v.get("base") if v.get("base") in GSV_BASES else "v2ProPlus")
        gpt, sovits = [str(GSV / x) for x in GSV_BASES[key]]
    label = gsv_model_label(v, base)
    _load_gsv_weights(job, eng, gpt, sovits)
    segs, seg_info = prepare_segments(text, use_punc=bool(punc))
    # 一整篇里的每一段必须用同一个随机种子。
    # 种子是 -1 时引擎每合成一次就重新随机一把，各段就变成了不同的“take”：
    # 音色浮动、语气跳、尾音不一致——一大段一大段拼起来自然听不下去。
    # 没指定种子时给这一篇固定抽一个，整篇就稳定了。
    if int(seed) == -1:
        seed = random.randint(0, 2 ** 31 - 1)
    tmpdir = DATA / "uploads" / ("_seg_" + job.id)
    tmpdir.mkdir(parents=True, exist_ok=True)
    job.segs, job.seg_dir = segs, tmpdir   # 让“边做边听”能拿到已经完成的段
    job.seg_info = seg_info                # 重音/情绪也要给"边做边听"，不然听到的不是最终效果
    job.intonation = intonation
    pieces = []
    # 语速有起伏：每段给一个略微不同的语速倍率。
    # GSV 的 speed_factor 是它自己的原生参数，改它只改时长不改音高。
    # 恒用同一个值的话，整段话每句快慢一样，就是"念稿"。
    rate_rng = np.random.default_rng(seed if seed is not None and seed >= 0
                                     else random.randint(0, 2 ** 31 - 1))
    rates = ratemodel.rate_plan([s for s, _ in segs], rng=rate_rng,
                                base=float(speed), engine="gsv")
    try:
        for k, (seg, pause) in enumerate(segs):
            if job.cancelled:
                raise RuntimeError("已取消")
            if seg:
                job.msg = "正在合成（%s，第 %d/%d 段）" % (label, k + 1, len(segs)) if len(segs) > 1 else \
                    "正在合成（%s，%d 字）" % (label, len(seg))
                job.progress = 30 + 65 * k / len(segs)
                f = tmpdir / ("%03d.wav" % k)
                # 送给引擎的是去掉导演记号的正文——引擎不认 {{}}，
                # 记号是给我们的语调塑形用的
                f.write_bytes(_gsv_tts_once(strip_dir_marks(seg), lang, clip, v, top_k, top_p,
                                             temperature, split, rates[k], interval, seed, rep))
                pieces.append((f, pause))
            else:
                pieces.append((None, pause))
        out = new_output("配音", strip_pauses(text))
        # 不管是单段还是多段，都走 join_with_pauses——
        # 语调塑形、呼吸、房间感、动态全在那个函数里，
        # 单独走一条路的话单段成品会比多段少好几层处理，听着就不一样。
        join_with_pauses(pieces, out, intonation, [s for s, _ in segs],
                         voice_id=voice_id, human=human, room=room,
                         seg_info=seg_info,
                         rng=np.random.default_rng(seed))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        job.segs = job.seg_dir = job.seg_info = None
    return finish_output(out, {"engine": "配音", "model": label, "voice": v["name"], "text": text,
                               "params": {"speed": speed, "temperature": temperature, "top_k": top_k,
                                          "seed": seed}})


def job_gsv_preview(job, voice_id, text, base="auto", speed=1.0, temperature=1.0, top_k=15, top_p=1.0,
                    rep=1.35, split="cut5", interval=0.3, seed=-1, lang="zh", punc=True, intonation=1.0,
                    human=0.0, room=0.0):
    """试听：只合成开头一小句，几秒钟就能听，不占作品库"""
    v = load_voice(voice_id)
    d = voice_dir(voice_id)
    clip = d / "clip.wav"
    if not clip.exists():
        raise RuntimeError("这个声音还没有设置配音参考片段，请到“声音库”里设置")
    short = preview_text(text)
    if not short:
        raise RuntimeError("请先写点文案再试听")
    eng = ENGINES_ALL["gsv"]
    job.msg, job.progress = "正在加载声音模型", 20
    eng.ensure(job)
    if v.get("gsv") and base in ("auto", "trained"):
        gpt, sovits = v["gsv"]["gpt"], v["gsv"]["sovits"]
    else:
        key = base if base in GSV_BASES else (v.get("base") if v.get("base") in GSV_BASES else "v2ProPlus")
        gpt, sovits = [str(GSV / x) for x in GSV_BASES[key]]
    label = gsv_model_label(v, base)
    _load_gsv_weights(job, eng, gpt, sovits)
    if int(seed) == -1:
        seed = random.randint(0, 2 ** 31 - 1)   # 跟正式生成一致：整篇共用一个种子
    job.msg, job.progress = "正在合成试听（%d 字）" % len(short), 55
    # 试听也要走同一套分段，否则听到的和正式生成的不一样
    segs, seg_info = prepare_segments(short, use_punc=bool(punc))
    tmpdir = DATA / "uploads" / ("_pvseg_" + job.id)
    tmpdir.mkdir(parents=True, exist_ok=True)
    try:
        pieces = []
        for k, (seg, pause) in enumerate(segs):
            if not seg:
                pieces.append((None, pause))
                continue
            f = tmpdir / ("%03d.wav" % k)
            f.write_bytes(_gsv_tts_once(strip_dir_marks(seg), lang, clip, v, top_k, top_p, temperature,
                                        split, speed, interval, seed, rep))
            pieces.append((f, pause))
        out = new_output("试听", short, preview=True)
        # 试听走同一套处理，听到的才是最终效果
        join_with_pauses(pieces, out, intonation, [s for s, _ in segs],
                         voice_id=voice_id, human=human, room=room,
                         seg_info=seg_info,
                         rng=np.random.default_rng(seed))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return {"url": url_of(out), "dur": round(duration(out), 2), "text": short, "model": label,
            "voice": v["name"], "preview": True}


def _gsv_tts_once(text, lang, clip, v, top_k, top_p, temperature, split, speed, interval, seed, rep):
    c = v.get("clip") or {}
    prompt_text = (c.get("text") or "").strip()
    # 兜底：参考文字比参考片段长太多时，引擎会把字和音频错位对齐，
    # 结果就是读错字、读错声调（“起”读成“奇”、三声读成四声）。
    # 宁可截短也不能让错位的文字进去。
    if prompt_text:
        dur = float(c.get("end", 0)) - float(c.get("start", 0))
        spk, _ = clip_rate(v)
        fixed, cut = fit_clip_text(prompt_text, dur, spk)
        if cut:
            print("!! 参考文字比参考片段长得多（%d 字 / %.1f 秒），这次只用前 %d 字对齐"
                  % (_clip_chars(prompt_text), dur, _clip_chars(fixed)), flush=True)
            prompt_text = fixed
    payload = {
        "text": text, "text_lang": lang, "ref_audio_path": str(clip),
        "prompt_text": prompt_text, "prompt_lang": "zh",
        "top_k": int(top_k), "top_p": float(top_p), "temperature": float(temperature),
        "text_split_method": split, "batch_size": 1, "speed_factor": float(speed),
        "fragment_interval": float(interval), "seed": int(seed), "parallel_infer": True,
        "repetition_penalty": float(rep), "media_type": "wav", "streaming_mode": False,
    }
    r = httpx.post("http://127.0.0.1:9881/tts", json=payload, timeout=None)
    if r.status_code != 200:
        try:
            msg = r.json()
            msg = msg.get("message", "") + " " + str(msg.get("Exception", ""))
        except Exception:
            msg = r.text[:300]
        raise RuntimeError("合成失败：" + msg)
    return r.content


PAUSE_PATTERNS = [
    # 标准写法：#!4000ms# / #!1.5s# / #!800#（不带单位按毫秒）
    # 前面必须带 #!，这样普通的 #话题# 不会被当成停顿
    re.compile(r"#[!！]\s*(\d+(?:\.\d+)?)\s*(ms|毫秒|s|秒)?\s*#", re.I),
    # 老写法也继续认：[停顿500ms]、【停顿1.5秒】、<停顿300>
    re.compile(r"[\[【<＜]\s*停顿?\s*(\d+(?:\.\d+)?)\s*(ms|毫秒|s|秒)?\s*[\]】>＞]", re.I),
]


def _pause_hits(text):
    """找出文案里所有停顿标记，返回 [(开始位置, 结束位置, 停顿秒数)]，按位置排序"""
    hits = []
    for rx in PAUSE_PATTERNS:
        for mm in rx.finditer(text):
            num, unit = float(mm.group(1)), (mm.group(2) or "ms").lower()
            hits.append((mm.start(), mm.end(), num if unit in ("s", "秒") else num / 1000.0))
    hits.sort()
    out = []  # 万一两种写法有重叠，只认前面那个
    for h in hits:
        if out and h[0] < out[-1][1]:
            continue
        out.append(h)
    return out


def split_pauses(text):
    """把文案按停顿标记拆开：'第一句#!500ms#第二句' -> [('第一句', 0.5), ('第二句', 0)]"""
    parts, pos = [], 0
    for start, end, sec in _pause_hits(text):
        seg = text[pos:start]
        if seg.strip():
            parts.append([seg.strip(), sec])
        elif parts:
            parts[-1][1] += sec  # 连着两个停顿就叠加
        else:
            parts.append(["", sec])  # 开头就停顿
        pos = end
    tail = text[pos:]
    if tail.strip() or not parts:
        parts.append([tail.strip(), 0.0])
    return [(t, min(max(p, 0.0), 30.0)) for t, p in parts]


def strip_pauses(text):
    out, pos = [], 0
    for start, end, _ in _pause_hits(text):
        out.append(text[pos:start])
        pos = end
    out.append(text[pos:])
    return "".join(out)


# 能收尾的标点。注意：分段只是为了让中间能插停顿，不代表一句话说完了。
SEG_END_PUNC = "，。！？!?…、；：,.;:~—"

# 标点 -> 停顿秒数。这个引擎本身不区分标点（逗号句号都只补同一个 0.3 秒、
# 问号感叹号也不改语调、《》在预处理时直接被丢掉），
# 所以停顿必须我们自己按标点补，否则写标点等于白写。
# 数值按真人解说的气口调的：顿号最短，逗号一档，句号问号感叹号一档，省略号最长。
PUNC_PAUSE = {
    "、": 0.20, "，": 0.35, ",": 0.35,
    "；": 0.40, ";": 0.40, "：": 0.32, ":": 0.32,
    "—": 0.45, "-": 0.30,
    "。": 0.70, ".": 0.70,
    "！": 0.75, "!": 0.75,
    "？": 0.75, "?": 0.75,
    "…": 0.90,
}
# 断句用的标点集合：比上面宽（多认 ！！ ?? ，， 。。 这类连写和全角变体）
PUNC_SET = set(PUNC_PAUSE) | set("．﹒｡") | set("！？。，、；：…")
# 一句话结束的标点（长停一档）
PUNC_STRONG = "。！？!?…."

# 一行中间的弱标点要停得更短：它只是让配音员喘口气、换个语气，
# 不该停得像句尾那么久（龟龟：中间的标点只是为了断一下，不需要特别长）。
# 句尾的标点不在这张表里，仍然按上面那张表走。
PUNC_PAUSE_MID = {
    "、": 0.12, "，": 0.20, ",": 0.20,
    "；": 0.22, ";": 0.22, "：": 0.18, ":": 0.18,
    "—": 0.25, "-": 0.18,
}


def _is_punc_only(s):
    """这一段是不是只有标点（连续省略号会被切成 […][…] 这类碎片）"""
    return bool(s) and all(ch in PUNC_SET or ch.isspace() for ch in s)


def tts_segments(text, use_punc=True, min_gap=None):
    """给合成用的分段。跟 split_pauses 一样，但会：
      1) 按标点切开，让标点真正变成停顿（引擎自己不分标点，逗号句号都只补 0.3 秒）
      2) 给每段补上合适的句尾标点，最后一段收句号
    返回 [(文字, 这段时间之后的停顿秒数)]

    **文字里会保留导演标注的记号**（{{重}}{{气}}{{情急}}），
    合成时再解析——记号跟随词，在切段之前解析才对，
    切完段之后同一个记号所在的位置可能已经变了。
    不想用导演标注的场合（比如送进引擎的正文），
    用 director.parse_segment 取干净的那一份。

    min_gap：每段之后至少停这么久（秒）。带情绪的配音用它接用户设的
    “每句之间默认停顿”——那种情况下是我们自己在拼段，引擎补的静音根本插不进来，
    不这样接一下，用户在界面上拖那个滑块等于没反应。None = 完全按标点表走。

    这是“分段之后语气完全听不下去”的根：
    引擎是按标点判断一句话说没说完的——一段文字结尾没标点，它会自己补个句号，
    于是每一小段都被读成一句完整的话（句尾降调、断开），拼起来自然不连贯。
    该用逗号还是句号，得由后面还有没有话决定，不能一律当句号。

    换行不是句子：引擎的预处理会把 "\\n" 直接换成英文句号，等于用户每敲一次回车
    就被读成一个整句（句尾落调 + 断气）。所以换行接着说的稿子会被连起来，
    只有当它真的一长到没法一口气念（超过 SEG_MAX_CHARS 字）才按换行分块。"""
    if not use_punc:
        segs = [(t, p, 0) for t, p in split_pauses(text)]
    else:
        segs = _split_by_punc(text)
    # 纯标点的碎片（连续省略号、感叹号）不能单独成段，把停顿并给前一段
    merged = []
    for seg, pause, manual in segs:
        if _is_punc_only(seg):
            if merged:
                merged[-1] = (merged[-1][0], merged[-1][1] + pause, merged[-1][2] or manual)
            # 前面没内容就丢掉，读标点没意义
            continue
        merged.append((seg, pause, manual))
    out = []
    for seg, pause, manual in merged:
        pieces = _join_lines(seg)
        for k, piece in enumerate(pieces):
            # 这一整段的停顿挂在它最后一块上，中间被硬切开的几块不留空档
            out.append((piece, pause if k == len(pieces) - 1 else 0.0,
                        manual if k == len(pieces) - 1 else 0))
    for i, (seg, pause, manual) in enumerate(out):
        if seg and seg[-1] not in SEG_END_PUNC:
            later = any(s for s, _m, _x in out[i + 1:])
            out[i] = (seg + ("，" if later else "。"), pause, manual)
    # 最后一段后面的停顿是白留的静音（成品结尾），直接去掉；
    # 但最后一段文字自己的句尾标点保留，那句话才收得干净。
    if out:
        out[-1] = (out[-1][0], 0.0, out[-1][2])

    # --- 换成按真人分布采出来的停顿 ---
    # 这一步在最后做，因为它需要看到**整篇**的上下文：
    # 采样器沿着真人分布游走，只有整篇一起走，相邻停顿才连贯。
    out = _apply_pause_distribution(
        out,
        rng=np.random.default_rng(random.randint(0, 2 ** 31 - 1)),
        scale=PAUSE_DIST * (1.0 if _PAUSE_SCALE is None else _PAUSE_SCALE),
    )
    if out:
        # 分布采样会重新填上结尾那段的停顿，但成品结尾不该留静音——去掉。
        out[-1] = (out[-1][0], 0.0, out[-1][2])
        if min_gap:
            # "每句之间最短停顿"是用户设的**下限**，必须落在分布采样**之后**。
            # 反过来的话，采样出来比下限短的会被抬上去，分布就被改坏了。
            out = [(s, (max(p, float(min_gap)) if s and s[-1] in PUNC_STRONG else p), m)
                   for s, p, m in out]
    return [(s, p) for s, p, _ in out] or [("", 0.0)]


# 一段最多念多少字。超过就按用户自己的换行分块（不是加标点，只是别让引擎硬啃太长的一段）
SEG_MAX_CHARS = 90


def _join_lines(seg):
    """把一段里的换行去掉——换行是我们排版的，不该变成停顿。

    引擎的预处理会把 "\\n" 直接换成英文句号，等于用户每敲一次回车就被读成一个整句
    （句尾落调 + 断气）。用户说了"不是每行都要加标点，只有需要换语气或者断句才需要"，
    所以换行只当排版看：能连就连着念。只有连起来实在太长（超过 SEG_MAX_CHARS）
    才退回按他自己写的换行分块，中间不留停顿。"""
    if "\n" not in seg:
        if len(seg) <= SEG_MAX_CHARS:
            return [seg]
        return [seg[i:i + SEG_MAX_CHARS] for i in range(0, len(seg), SEG_MAX_CHARS)]
    lines = [x.strip() for x in seg.split("\n") if x.strip()]
    if not lines:
        return [""]
    out, buf = [], ""
    for ln in lines:
        if buf and len(buf) + len(ln) > SEG_MAX_CHARS:
            out.append(buf)
            buf = ln
        else:
            buf += ln
    if buf:
        out.append(buf)
    if len(out) == 1 and len(out[0]) > SEG_MAX_CHARS:   # 单行本身就超长
        b = out[0]
        return [b[i:i + SEG_MAX_CHARS] for i in range(0, len(b), SEG_MAX_CHARS)]
    return out


# 标点停顿的强度是可调的（1.0 = 上面那张表，0 = 关掉，只用 #!Nms# 手动停顿）
PUNC_PAUSE_SCALE = 1.0


def _line_tail(text):
    """原文里“行尾那个字符”的下标集合（换行前最后一个非空白字符）。

    停顿标记 #!4000ms# 不算字：`这句话，#!4000ms#\n` 的行尾是那个逗号，
    不是标记里的 `#`。行尾的标点用长停顿（一句话说完了），
    行中间的用短停顿（只是喘口气）——两者得分开认，所以先把它离线算出来。"""
    keep, pos = [], 0
    for start, end, _ in _pause_hits(text):
        keep.extend((pos + i, c) for i, c in enumerate(text[pos:start]))
        pos = end
    keep.extend((pos + i, c) for i, c in enumerate(text[pos:]))
    tails = set()
    for k, (idx, ch) in enumerate(keep):
        if ch != "\n":
            continue
        for j in range(k - 1, -1, -1):
            if not keep[j][1].isspace():
                tails.add(keep[j][0])
                break
    for j in range(len(keep) - 1, -1, -1):
        if not keep[j][1].isspace():
            tails.add(keep[j][0])
            break
    return tails


def _split_by_punc(text):
    """按标点切成小片，并把每个标点换算成一段真实停顿。

    返回 [(文字, 停顿秒数, 是否手动标记), ...]
    第三个字段是为了后面**保住手动标记的精确时长**——
    手动标记是流程规定的间隔，不能被分布采样改掉。

    #!4000ms# 这类标记是**别的软件导入时要求的固定间隔**（客户/流程规定的），
    不是我们配音自己的气口。所以标记存在时以标记为准，不再把标点那段停顿加上去：
    `第一句。#!4000ms#` 应该正好停 4 秒，而不是 4.7 秒——多出来的 0.7 秒
    是句号自己的停顿，会让对方软件里的对轨全部错位。
    没有标记的地方，才按标点表算停顿。"""
    parts, pos = [], 0
    tails = _line_tail(text)
    for start, end, sec in _pause_hits(text):
        before = len(parts)
        _split_punc_slice(text[pos:start], parts, sec, pos, tails)
        # 有手动标记时，把这个标记之前那一小段的标点停顿清掉，
        # 只留用户（或对方软件）规定的那个时长
        if parts and len(parts) > before:
            parts[-1][1] = sec
            parts[-1][2] = 1        # 标记来源，停顿不许被分布采样改
        pos = end
    _split_punc_slice(text[pos:], parts, 0.0, pos, tails)
    if not parts:
        parts.append(["", 0.0, 0])
    return [(t, min(max(p, 0.0), 30.0), m) for t, p, m in parts]


# ---------------------------------------------------------------- 停顿分布

# 停顿不是查表来的，是一个按真人素材分布采出来的连续量。
# 详细说明和实测数据见 app/pauseplan.py。
# 这里只负责把它接到合成链路上。
PAUSE_DIST = 1.0        # 停顿分布开关的总强度（0 = 全回到查表）
_PAUSE_SCALE = PUNC_PAUSE_SCALE


def _apply_pause_distribution(segments, rng=None, scale=None):
    """把查表算出来的停顿，换成按真人分布采样出来的停顿。

    segments = [(文字, 停顿秒数, 是否手动标记), ...]
    返回同结构的列表。

    **为什么要这一步**：查表法每个逗号都停 0.20 秒、每个句号都停 0.70 秒，
    听着像节拍器。而真人素材实测出来的停顿是长尾偏斜的（中位 0.40、
    10% 分位 0.26、90% 分位 0.65、CV 0.412）——大多数不长，偶尔来一个长的。
    这个形状是查表法做不出来的。

    做法：整篇稿子作为一个整体过一遍采样器，
    这样相邻停顿之间有连贯性（不会一个 0.26 一个 0.96），
    但整篇的分布形状跟真人一致。

    **手动停顿标记（#!4000ms#）原样保留**——那是流程规定的间隔，不是我们的气口。
    """
    if not segments or PAUSE_DIST <= 0:
        return segments
    if scale is None:
        scale = _PAUSE_SCALE

    # 找出每段末尾的标点，以及它是不是句尾
    items = []
    for seg, pause, manual in segments:
        text = (seg or "").rstrip()
        mark = ""
        for ch in reversed(text):
            if ch in pauseplan.BASE_MID or ch in pauseplan.BASE_END:
                mark = ch
                break
            if ch.isalnum() or "一" <= ch <= "鿿":
                break
        is_tail = mark in pauseplan.BASE_END
        items.append((text, mark, is_tail))

    walk = pauseplan.PauseWalk(rng=rng)
    sampled = pauseplan.plan_pauses(items, rng=rng, scale=scale, walk=walk)

    out = []
    for (seg, pause, manual), (text, mark, is_tail), newp in zip(segments, items, sampled):
        # 手动标记的停顿不能动——它是流程规定的精确间隔
        if not mark or manual:
            out.append((seg, pause, manual))
            continue
        out.append((seg, newp, manual))
    return out


def _split_punc_slice(s, parts, tail_pause, base=0, tails=frozenset()):
    """把一段文字按内部标点切开，每个标点的停顿落到它后面那一小段上。

    base 是这一片在原文里的起始下标，用来判断某个标点是不是在行尾：
    行尾按 PUNC_PAUSE 停（话说完），行中间按 PUNC_PAUSE_MID 停（只是断一下，短）。"""
    if not s.strip():
        if parts:
            parts[-1][1] += tail_pause
        else:
            parts.append(["", tail_pause, 0])
        return
    buf = ""
    last_punc = ""
    for i, ch in enumerate(s):
        buf += ch
        if ch in PUNC_SET:
            table = PUNC_PAUSE if (base + i) in tails else PUNC_PAUSE_MID
            add = table.get(ch, PUNC_PAUSE.get(ch, 0.35)) * PUNC_PAUSE_SCALE
            body = buf.strip()
            if body and not _is_punc_only(body):
                parts.append([body, add, 0])
                buf = ""
                last_punc = ch
            elif parts:
                # 连着好几个标点（“！！！”“……”）：同一个标点重复时不再叠加，
                # 否则连打三个感叹号会停两秒多。不同的标点才相加一点点。
                if ch != last_punc:
                    parts[-1][1] += add
                last_punc = ch
                buf = ""
    rest = buf.strip()
    if rest:
        parts.append([rest, tail_pause, 0])
    elif parts:
        parts[-1][1] += tail_pause
    elif tail_pause:
        parts.append(["", tail_pause, 0])


def has_punctuation(text):
    """这段稿子有没有标点。没有标点的稿子引擎切不开句，
    只能把一大段当成一句硬读，语气、停顿、升降调全是乱的。"""
    body = strip_pauses(text or "")
    n = len(re.sub(r"[^\w一-鿿]", "", body))
    p = sum(1 for ch in body if ch in "，。！？!?…、；：,.;:")
    return bool(p) and p * 40 >= max(n, 1)


TAIL_GUARD_MS = 25


def trim_tail(a, sr, thresh=0.006, keep_ms=TAIL_GUARD_MS):
    """削掉结尾那段几乎没声音的空白（引擎每合成一段都会自己在末尾补 0.3 秒静音）。

    不削的话，用户设的 4 秒停顿实际会变成 4.3 秒。段数一多就很致命：
    768 段的稿子光这 0.3 秒就能多出将近四分钟的纯空白，画面会越对越歪。
    只削真正没声音的部分（引擎补的是数字静音，不是渐弱），
    留 25 毫秒保证金是收在气上而不是被切掉。"""
    if a.size == 0:
        return a
    guard = max(1, int(sr * keep_ms / 1000))
    # 从后往前找第一个“有声”的采样点，只看最后 2 秒
    tail = min(len(a), int(sr * 2.0))
    seg = np.abs(a[len(a) - tail:])
    loud = np.nonzero(seg > thresh)[0]
    if loud.size == 0:
        return a  # 整段都很轻，不敢动
    end = len(a) - tail + loud[-1] + 1 + guard
    return a[:max(1, min(end, len(a)))]


def _next_drift(state, rng):
    """给这一句算一个音高漂移量（半音），**跨句连续**。

    真人的音高是连着漂的：这句话高一点，下一句接着高一点。
    每句独立抽一个随机数的话，一段话念下来句句音高基准都不同，
    听着就是"音调乱跳"——这是"声音别扭"的一大来源。

    做法：维护一个状态量，每句往下走一小步（随机步长），
    并把它拉回 0 附近（均值回归），这样漂得动又不会跑飞。
    """
    if state is None or rng is None:
        return None
    step = float(rng.uniform(-0.55, 0.55))
    v = state.get("v", 0.0) + step
    # 均值回归：漂太远就往回拉一点，防止整段话音高越走越偏
    v -= 0.22 * v
    v = max(-1.0, min(1.0, v))
    state["v"] = v
    return v


def join_with_pauses(pieces, out: Path, intonation=1.0, texts=None, voice_id=None,
                     accents=None, human=0.0, room=0.0, rng=None, seg_info=None):
    """pieces: [(wav路径或None, 停顿秒数)]，统一采样率后拼接。

    texts    每段对应的文字，用来读句尾标点
    intonation 句尾升降调强度（0=关）。语调塑形在 prosody.py 里做：
             整句下沉 + 放大引擎本来就有的起伏 + 重音词上抬 + 随机漂移。
             上一版只在句尾动一下，听着像节拍器；这一版是整句的曲线。
    accents  每段的重音词字下标（导演标注层给的）
    human    真人感强度 0~1：控制插多少呼吸、铺多少房间底噪
    room     房间感强度 0~1：混响湿声量
    seg_info 每段的导演信息 [(重音下标, 要气口, 情绪倍率, 重音词字符区间), ...]，
             用来按句调语调强度、按句决定要不要插呼吸、按词做重音
    """
    datas, sr = [], None
    for f, _ in pieces:  # 先确定采样率，开头的停顿也要按它算
        if f is not None:
            sr = sf.info(str(f)).samplerate
            break
    guard = (TAIL_GUARD_MS / 1000.0) if sr else 0.0
    # 音高漂移的状态：跨句连续，让一段话的音高是"连着漂"的
    drift_state = {"v": 0.0}
    bank = _get_breath_bank(voice_id) if (human > 0 and voice_id) else None
    if human > 0 and bank is None and voice_id:
        bank = _build_breath_bank(voice_id)
    if human > 0 and bank is None:
        # 没有指定声音（预览、部分合成等）：合成一批通用气口兜底。
        # 宁可有"像呼吸的合成气口"，也不要一段数字静音——
        # 数字静音的机器感比合成呼吸明显得多。
        bank = BreathBank([], noise=None, sr=sr or 32000).ensure_synth(6, seed=1234)
        # 底噪同样兜底：真人录音的静音处是 −58 dB 左右的房间本底，
        # 不是数字零。合成音缺了这一层，静音听起来就是"机器断电了"。
        bank.ensure_noise(seed=1234)
    for i, (f, pause) in enumerate(pieces):
        if f is not None:
            a, r = sf.read(str(f), dtype="float32", always_2d=False)
            if a.ndim > 1:
                a = a.mean(axis=1)
            if sr is None:
                sr = r
                guard = TAIL_GUARD_MS / 1000.0
            elif r != sr:  # 采样率不一致时用线性插值对齐
                x = np.linspace(0, len(a) - 1, int(len(a) * sr / r))
                a = np.interp(x, np.arange(len(a)), a).astype("float32")
            a = trim_tail(a, sr)
            if intonation > 0 and texts and i < len(texts):
                txt = texts[i]
                if isinstance(txt, (tuple, list)):
                    txt = txt[0]
                # 记号要拿掉再算语调（引擎那边也是拿掉记号的正文）；
                # 标点保留——句尾升降调就是靠它判断的
                txt = strip_dir_marks(txt)
                # 这一句的情绪标记决定语调强度（"急切"的话上扬得多）
                mult = 1.0
                if seg_info and i < len(seg_info) and seg_info[i]:
                    mult = seg_info[i][2] or 1.0
                acc = None
                spans = None
                if accents and i < len(accents):
                    acc = accents[i]
                elif seg_info and i < len(seg_info) and seg_info[i]:
                    acc = seg_info[i][0]
                if seg_info and i < len(seg_info) and seg_info[i]:
                    # 第 4 项是重音词的字符区间（词级重音要用）
                    if len(seg_info[i]) > 3:
                        spans = seg_info[i][3]
                a = shape_prosody(a, sr, txt, speakable_end(txt),
                                  intonation * mult, accents=acc, rng=rng,
                                  drift_value=_next_drift(drift_state, rng),
                                  accent_spans=spans)
            datas.append(a)
        if pause > 0:
            # 每段末尾那 25 毫秒收尾也算在停顿里，否则 768 段会累积出十几秒
            room_sec = max(0.0, pause - (guard if f is not None else 0.0))
            if room_sec > 0:
                # 这一段结束后的停顿里要不要插呼吸。
                #
                # 关键：{{气}} 标在**下一句的开头**，意思是"念下一句之前先吸气"。
                # 所以这里看的是**下一段**的标记，不是当前段的——
                # 插在当前段后面的停顿里，正好就是"下一句之前"那个位置。
                need_next = False
                if seg_info and (i + 1) < len(seg_info) and seg_info[i + 1]:
                    need_next = bool(seg_info[i + 1][1])
                # 真人不是每句都换气，所以没标的地方按概率插一点
                prob = (0.85 if need_next else 0.30) * min(1.0, human)
                if bank is not None and human > 0 and prob > 0:
                    # 停顿里塞一次呼吸：真人是在停下来的空当吸气，
                    # 不是话说到一半突然换气
                    gap = breath_into_pause(room_sec, sr, bank, rng=rng, prob=prob)
                    if gap.size:
                        datas.append(gap)
                        room_sec = 0.0
                if room_sec > 0:
                    datas.append(np.zeros(int((sr or 32000) * room_sec), dtype="float32"))
    if sr is None:
        raise RuntimeError("文案是空的")
    audio = np.concatenate(datas) if datas else np.zeros(1, "float32")

    # 房间底噪：抹掉"绝对干净"这个破绽
    if bank is not None and bank.noise is not None and human > 0:
        audio = room_noise(audio, sr, bank.noise, level_db=-60.0 * min(1.0, human))
    # 房间感（小混响）
    if room > 0:
        ir = make_ir(sr, seed=1234)
        audio = convolve_room(audio, sr, ir, wet_db=-26.0 * min(1.0, room))
    # 动态：把过响的地方收一收，但保留自然起伏
    if human > 0:
        audio = compress(audio, sr, threshold_db=-18.0, ratio=1.8 + 0.8 * min(1.0, human))
    audio = peak_normalize(audio, 0.89)
    sf.write(str(out), audio, sr)


EMO_NAMES = ["开心", "生气", "悲伤", "害怕", "厌恶", "低落", "惊讶", "平静"]


def job_index_tts(job, voice_id, text, emo_mode="none", emo_audio=None, emo_alpha=0.8, emo_vector=None,
                  emo_text="", duration_factor=1.0, interval_silence=200, use_random=False, label=None,
                  tone_name=None, intonation=1.0, temperature=None, top_p=None, top_k=None,
                  repetition_penalty=None, max_tokens=None, punc=True, human=0.0, room=0.0):
    v = load_voice(voice_id)
    eng = ENGINES_ALL["index"]
    # 停顿全部由我们按标点算好、拼段时插进去。
    # 这个引擎自己的句间静音是个固定值（逗号句号一样长），留着只会和我们的叠加；
    # 所以 interval_silence 给引擎传 0，用户设的“每句之间最短停顿”改走 min_gap。
    req = _index_req(voice_id, text, emo_mode, emo_audio, emo_alpha, emo_vector, emo_text,
                     duration_factor, 0, use_random, temperature, top_p, top_k,
                     repetition_penalty, max_tokens)
    eng.ensure(job)
    job.msg, job.progress = "正在合成（%d 字）" % len(strip_pauses(text)), 30
    out = new_output("情绪", strip_pauses(text))
    segs, seg_info = prepare_segments(text, use_punc=bool(punc),
                                       min_gap=max(0.0, interval_silence / 1000.0))
    tmpdir = DATA / "uploads" / ("_seg_" + job.id)
    tmpdir.mkdir(parents=True, exist_ok=True)
    job.segs, job.seg_dir = segs, tmpdir   # 让“边做边听”能拿到已经完成的段
    job.seg_info = seg_info                # 重音/情绪也要给"边做边听"，不然听到的不是最终效果
    job.intonation = intonation
    try:
        pieces = []
        # 语速有起伏：每段给一个略微不同的时长倍率。
        # 引擎的 duration_factor 走的是 length_regulator——音素级拉伸，
        # 不改音高也不改音色（`infer_v2_5.py:829`）。
        # 恒用 1.0 的话整段话每句快慢一样，就是"念稿"。
        rate_rng = np.random.default_rng(random.randint(0, 2 ** 31 - 1))
        rates = ratemodel.rate_plan([s for s, _ in segs], rng=rate_rng,
                                    base=float(duration_factor), engine="index")
        for k, (seg, pause) in enumerate(segs):
            if job.cancelled:
                raise RuntimeError("已取消")
            if seg:
                job.msg = "正在合成（第 %d/%d 段）" % (k + 1, len(segs)) if len(segs) > 1 else \
                    "正在合成（%d 字）" % len(seg)
                job.progress = 30 + 65 * k / len(segs)
                f = tmpdir / ("%03d.wav" % k)
                eng.post("/infer", dict(req, text=strip_dir_marks(seg), out=str(f),
                                        duration_factor=float(rates[k])))
                pieces.append((f, pause))
            else:
                pieces.append((None, pause))
        # 句尾升降调：这个引擎虽然认得标点，但每段是分开合成的，
        # 逗号顿号收尾的那一小段常常收成了句号的味道，补一点起伏听着才连。
        join_with_pauses(pieces, out, intonation, [s for s, _ in segs],
                         voice_id=voice_id, human=human, room=room,
                         seg_info=seg_info,
                         rng=np.random.default_rng(random.randint(0, 2 ** 31 - 1)))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        job.segs = job.seg_dir = job.seg_info = None
    desc = {"none": "跟随参考音频", "audio": "参考另一段音频的语气", "vector": "手动调情绪",
            "text": "按文字描述：" + (emo_text or ""), "auto": "根据台词自动判断"}.get(emo_mode, emo_mode)
    if tone_name:
        desc = "语气来自：" + tone_name
    return finish_output(out, {"engine": label or "配音（带情绪）", "voice": v["name"], "text": text, "emotion": desc})


def _index_req(voice_id, text, emo_mode="none", emo_audio=None, emo_alpha=0.8, emo_vector=None,
               emo_text="", duration_factor=1.0, interval_silence=200, use_random=False,
               temperature=None, top_p=None, top_k=None, repetition_penalty=None, max_tokens=None):
    # 音色参考：优先用提纯过的版本（ref_15c.wav），没有就退回原版。
    # IndexTTS2 靠这段音频抽说话人特征，特征源干净度直接决定合成像不像。
    d = voice_dir(voice_id)
    spk = d / "ref_15c.wav"
    if not spk.exists():
        spk = d / "ref_15.wav"
    if not spk.exists():
        raise RuntimeError("这个声音缺少参考音频，请在“声音库”里重新保存一下")
    req = {"spk": str(spk), "text": text, "lang": "ZH", "emo_mode": emo_mode, "emo_alpha": emo_alpha,
           "duration_factor": duration_factor, "interval_silence": interval_silence,
           "use_random": use_random, "emo_vector": emo_vector or [0] * 8, "emo_text": emo_text}
    # 这几个是引擎的采样参数，None 就由引擎用自己的默认值（跟我们没接参数之前完全一致）
    for key, val_ in (("temperature", temperature), ("top_p", top_p), ("top_k", top_k),
                      ("repetition_penalty", repetition_penalty), ("max_tokens", max_tokens)):
        if val_ is not None:
            req[key] = val_
    if emo_mode == "audio":
        if not emo_audio:
            raise RuntimeError("请先上传或录一段“语气参考”音频")
        # 语气参考也是零样本特征源，一样要提纯。
        # 用得越狠（emo_alpha 越大），语气里的毛病越会被一起搬进结果——
        # 这就是"一合成就别扭"的另一半原因。
        src = data_path(emo_audio)
        clean = _purified_emo(src)
        req["emo_audio"] = str(clean)
    return req


_EMO_CACHE = {}


def _purified_emo(src: Path) -> Path:
    """语气参考提纯（带缓存：同一份素材反复用不重复处理）。"""
    key = str(src)
    hit = _EMO_CACHE.get(key)
    if hit and hit.exists():
        return hit
    dst = DATA / "uploads" / ("_emo_%s.wav" % uuid.uuid4().hex[:10])
    try:
        refprep.purify(src, dst, sr=24000, do_trim=True)
    except Exception:
        # 提纯失败就用原文件，别让合成整条路挂掉
        return src
    _EMO_CACHE[key] = dst
    # 缓存最多留 12 份，超了清最早的（临时文件，不是素材）
    if len(_EMO_CACHE) > 12:
        for k in list(_EMO_CACHE)[:6]:
            try:
                _EMO_CACHE.pop(k).unlink(missing_ok=True)
            except Exception:
                pass
    return dst


def job_index_preview(job, voice_id, text, emo_mode="none", emo_audio=None, emo_alpha=0.8, emo_vector=None,
                      emo_text="", duration_factor=1.0, interval_silence=200, use_random=False, tone_name=None,
                      intonation=1.0, temperature=None, top_p=None, top_k=None, repetition_penalty=None,
                      max_tokens=None, punc=True, human=0.0, room=0.0):
    """试听：只合成开头一小句，几秒钟就能听，不占作品库"""
    v = load_voice(voice_id)
    short = preview_text(text)
    if not short:
        raise RuntimeError("请先写点文案再试听")
    # 跟正式生成保持一致：停顿我们自己算，引擎的句间静音关掉
    req = _index_req(voice_id, short, emo_mode, emo_audio, emo_alpha, emo_vector, emo_text,
                     duration_factor, 0, use_random, temperature, top_p, top_k,
                     repetition_penalty, max_tokens)
    eng = ENGINES_ALL["index"]
    job.msg, job.progress = "正在加载声音模型", 20
    eng.ensure(job)
    job.msg, job.progress = "正在合成试听（%d 字）" % len(short), 55
    out = new_output("试听", short, preview=True)
    # 试听走跟正式生成同一套分段+升降调，听到的才是最终效果
    segs, seg_info = prepare_segments(short, use_punc=bool(punc),
                                       min_gap=max(0.0, interval_silence / 1000.0))
    tmpdir = DATA / "uploads" / ("_pvseg_" + job.id)
    tmpdir.mkdir(parents=True, exist_ok=True)
    try:
        pieces = []
        for k, (seg, pause) in enumerate(segs):
            if not seg:
                pieces.append((None, pause))
                continue
            f = tmpdir / ("%03d.wav" % k)
            eng.post("/infer", dict(req, text=strip_dir_marks(seg), out=str(f)))
            pieces.append((f, pause))
        join_with_pauses(pieces, out, intonation, [s for s, _ in segs],
                         voice_id=voice_id, human=human, room=room,
                         seg_info=seg_info,
                         rng=np.random.default_rng(random.randint(0, 2 ** 31 - 1)))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return {"url": url_of(out), "dur": round(duration(out), 2), "text": short, "voice": v["name"],
            "tone": tone_name or "", "preview": True}


def job_seed_vc(job, voice_id, source, mode="v1", diffusion_steps=30, length_adjust=1.0, pitch=0, f0=False,
                cfg_rate=0.7, convert_style=True, label=None, text=None, preview=False):
    v = load_voice(voice_id)
    # 目标音色参考：优先用提纯过的版本。Seed-VC 也是零样本克隆，
    # 目标音频的音量/底噪/直流偏置会一起被学进结果。
    vd = voice_dir(voice_id)
    tgt = vd / "ref_25c.wav"
    if not tgt.exists():
        tgt = vd / "ref_25.wav"
    if not tgt.exists():
        raise RuntimeError("这个声音缺少参考音频，请在“声音库”里重新保存一下")
    src = data_path(source)
    if preview:
        src = _first_seconds(src, 8)   # 试听只听开头 8 秒，快一点
    eng = ENGINES_ALL["seed"]
    eng.ensure(job)
    job.msg, job.progress = "正在变声（%.0f 秒音频）" % duration(src), 30
    if preview:
        out = new_output("试听", v["name"], preview=True)
        eng.post("/convert", {"source": str(src), "target": str(tgt), "out": str(out), "mode": mode,
                              "diffusion_steps": diffusion_steps, "length_adjust": length_adjust, "pitch": pitch,
                              "f0": f0, "cfg_rate": cfg_rate, "convert_style": convert_style})
        return {"url": url_of(out), "dur": round(duration(out), 2), "text": "（试听：开头 8 秒）",
                "voice": v["name"], "preview": True}
    out = new_output("变声", v["name"])
    eng.post("/convert", {"source": str(src), "target": str(tgt), "out": str(out), "mode": mode,
                          "diffusion_steps": diffusion_steps, "length_adjust": length_adjust, "pitch": pitch,
                          "f0": f0, "cfg_rate": cfg_rate, "convert_style": convert_style})
    return finish_output(out, {"engine": label or "真人变声", "voice": v["name"], "text": text or "（真人变声）",
                               "source": source})


def _first_seconds(src: Path, sec=8) -> Path:
    """把音频开头截一段出来（试听用）。原文件不动，截出来的放临时目录。"""
    if duration(src) <= sec + 0.5:
        return src
    d = DATA / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / ("_pv_%s%s" % (uuid.uuid4().hex[:8], ".wav"))
    to_wav(src, dst, sr=44100, start=0, dur=sec)
    return dst


def job_asr_clip(job, voice_id):
    d = voice_dir(voice_id)
    job.msg = "识别文字"
    res = run_gsv_script(job, ["asr", d / "clip.wav"])
    text = (res.get("text") or "").strip()
    if not text:
        raise RuntimeError("这段 %s 秒的参考片段里没听出文字。可以换一段人声更清楚的片段，或者直接手填。"
                           % res.get("dur", "几"))
    return {"text": text, "dur": res.get("dur"), "chars": res.get("chars") or len(text)}


TRAIN = DATA / "train"


def train_dir(tid) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", tid or ""):
        raise HTTPException(400, "编号不合法")
    return TRAIN / tid


def load_tmeta(tid):
    p = train_dir(tid) / "meta.json"
    if not p.exists():
        raise HTTPException(404, "找不到这个训练项目")
    return json.loads(p.read_text("utf-8"))


def save_tmeta(m):
    (train_dir(m["id"]) / "meta.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), "utf-8")


def job_train_prep(job, tid, uvr=True, dereverb=True, strong=True, moss=True, hotwords=""):
    for e in ENGINES_ALL.values():
        e.stop()
    m = load_tmeta(tid)
    d = train_dir(tid)
    inputs = sorted(str(p) for p in (d / "input").iterdir())
    m["status"] = "prepping"
    save_tmeta(m)
    try:
        res = run_gsv_script(job, ["prep", "--work", d, "--uvr", int(bool(uvr)), "--dereverb", int(bool(dereverb)),
                                   "--strong", int(bool(strong)), "--moss", int(bool(moss)),
                                   "--hotwords", hotwords or "", "--inputs", *inputs])
    except Exception:
        m["status"] = "prep_failed"
        save_tmeta(m)
        raise
    m["status"] = "review"
    m.update(res)
    save_tmeta(m)
    return res


def job_train_run(job, tid, sovits_epochs=8, gpt_epochs=15):
    for e in ENGINES_ALL.values():
        e.stop()
    m = load_tmeta(tid)
    d = train_dir(tid)
    m["status"] = "training"
    save_tmeta(m)
    exp = "gg_" + tid
    try:
        res = run_gsv_script(job, ["train", "--work", d, "--exp", exp, "--sovits_epochs", sovits_epochs,
                                   "--gpt_epochs", gpt_epochs])
    except Exception:
        m["status"] = "train_failed"
        save_tmeta(m)
        raise
    # 生成声音：挑一段 4~9 秒、文字最完整的片段做配音参考，拼 25 秒左右当完整参考
    items = json.loads((d / "items.json").read_text("utf-8"))
    good = [x for x in items if x.get("keep") and x.get("text")]
    cand = sorted([x for x in good if 4 <= x["dur"] <= 9.5], key=lambda x: -len(x["text"])) or \
        sorted([x for x in good if 3 <= x["dur"] <= 10], key=lambda x: -x["dur"])
    vid = m.get("voice_id") or now_id("v")
    vd = voice_dir(vid)
    vd.mkdir(parents=True, exist_ok=True)
    pieces, total, sr = [], 0.0, 32000
    first = cand[0] if cand else good[0]
    for x in [first] + [y for y in good if y is not first]:
        a, r = sf.read(str(d / "slices" / x["file"]), dtype="float32")
        if a.ndim > 1:
            a = a.mean(axis=1)
        pieces += [a, np.zeros(int(r * 0.25), dtype="float32")]
        sr, total = r, total + len(a) / r
        if total > 26:
            break
    sf.write(str(vd / "ref.wav"), np.concatenate(pieces), sr)
    fd = min(10, max(3, first["dur"]))
    v = {"id": vid, "name": m["name"], "note": "用 %.1f 分钟素材训练" % m.get("minutes", 0), "source": "trained",
         "created": datetime.now().strftime("%Y-%m-%d %H:%M"), "base": "trained",
         "clip": {"start": 0, "end": round(fd, 2), "text": first["text"]},
         "gsv": {"gpt": res["gpt"], "sovits": res["sovits"], "version": res.get("version", "v2ProPlus")}}
    rebuild_voice_cuts(v)
    save_voice(v)
    m.update({"status": "done", "voice_id": vid, "gsv": v["gsv"]})
    save_tmeta(m)
    return {"voice_id": vid}


# ---------------------------------------------------------------- Web API
app = FastAPI(title="龟龟TTS")
LAST_PING = {"t": time.time(), "seen": False}


@app.middleware("http")
async def no_cache(request: Request, call_next):
    resp = await call_next(request)
    if request.url.path.endswith((".html", ".js", ".css")) or request.url.path == "/":
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.exception_handler(Exception)
async def all_errors(request, exc):
    log("接口出错", request.url.path, exc)
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.get("/api/ping")
def ping():
    LAST_PING["t"], LAST_PING["seen"] = time.time(), True
    return {"ok": True}


@app.post("/api/bye")
def bye():
    LAST_PING["bye"] = time.time() + 0.001
    return {"ok": True}


@app.post("/api/quit")
def quit_app():
    """界面底部那个「退出」按钮。真的把程序关掉（引擎也一起关）。

    有任务在跑不让退——训练跑一半被关掉，那个项目会卡在“训练中”，
    只能下次启动时被标成失败。所以先让用户等它做完或者点取消。
    这里先返回响应，1 秒后再退，否则响应还没发出去进程就没了。"""
    j = current_busy()
    if j:
        raise HTTPException(409, "现在有任务在做（%s），等它做完或者点“取消”之后再退出" % (j.title or j.kind))
    def _die():
        time.sleep(1.0)
        log("用户点了退出，关闭程序")
        shutdown_all()
        os._exit(0)
    threading.Thread(target=_die, daemon=True).start()
    return {"ok": True}


_gpu_cache = {"t": 0, "v": None}


def gpu_info():
    if time.time() - _gpu_cache["t"] < 4:
        return _gpu_cache["v"]
    v = None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,driver_version",
                            "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           timeout=5, creationflags=NO_WINDOW)
        parts = [x.strip() for x in r.stdout.decode("utf-8", "replace").splitlines()[0].split(",")]
        v = {"name": parts[0], "used": int(parts[1]), "total": int(parts[2]), "util": int(parts[3]),
             "driver": parts[4]}
    except Exception:
        pass
    _gpu_cache.update(t=time.time(), v=v)
    return v


@app.get("/api/status")
def status():
    engines = {k: {"name": e.name, "installed": e.installed(),
                   "state": e.state if (e.state != "running" or e.alive()) else "stopped",
                   "last": e.last_line[-120:]} for k, e in ENGINES_ALL.items()}
    active = [j.view() for j in sorted(JOBS.values(), key=lambda j: j.created) if j.status in ("queued", "running")]
    return {"engines": engines, "gpu": gpu_info(), "jobs": active}


@app.post("/api/engines/{key}/{action}")
def engine_action(key: str, action: str):
    if action == "start":
        ensure_idle()
    e = ENGINES_ALL.get(key)
    if not e:
        raise HTTPException(404, "没有这个引擎")
    if action == "stop":
        e.stop()
        return {"ok": True}
    if action == "start":
        j = submit("engine", "加载声音模型", lambda job: (e.ensure(job), {"ok": True})[1], {})
        return {"job": j.id}
    raise HTTPException(400, "未知操作")


@app.get("/api/engines/{key}/log")
def engine_log(key: str):
    e = ENGINES_ALL.get(key)
    if not e:
        raise HTTPException(404, "没有这个引擎")
    return {"log": e.tail(200)}


@app.get("/api/jobs")
def jobs_list():
    return [j.view() for j in sorted(JOBS.values(), key=lambda j: -j.created)[:30]]


@app.get("/api/jobs/{jid}")
def job_get(jid: str):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404, "任务不存在（可能程序重启过）")
    return j.view(full=True)


@app.post("/api/jobs/{jid}/cancel")
def job_cancel(jid: str):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404, "任务不存在")
    j.cancelled = True
    if j.status == "queued":
        j.status, j.msg, j.error, j.ended = "cancelled", "已取消", "已取消", time.time()
    if j.proc is not None:
        kill_tree(j.proc.pid)
    if j.status == "running" and j.kind in ("gsv", "index", "seed", "engine"):
        # 正在生成的请求没法中途打断，只能连引擎一起关掉
        for e in ENGINES_ALL.values():
            if e.state != "stopped":
                e.stop()
    return {"ok": True}


# ---- 上传（录音 / 文件），统一转成 wav
@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    up = DATA / "uploads"
    raw = up / ("raw_" + uuid.uuid4().hex + Path(file.filename or "a.webm").suffix.lower())
    with open(raw, "wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    out = up / (datetime.now().strftime("%m%d_%H%M%S_") + uuid.uuid4().hex[:6] + ".wav")
    try:
        to_wav(raw, out)
    finally:
        raw.unlink(missing_ok=True)
    return {"path": rel(out), "url": url_of(out), "dur": round(duration(out), 2), "name": file.filename}


# ---- 声音库
@app.get("/api/voices")
def voices_list():
    out = []
    for d in sorted(VOICES.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            out.append(voice_view(json.loads((d / "voice.json").read_text("utf-8"))))
        except Exception:
            pass
    return out


@app.post("/api/voices")
async def voice_create(name: str = Form(...), note: str = Form(""), file: UploadFile = File(...)):
    vid = now_id("v")
    d = voice_dir(vid)
    d.mkdir(parents=True)
    raw = d / ("upload" + Path(file.filename or "a.wav").suffix.lower())
    with open(raw, "wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    try:
        to_wav(raw, d / "ref.wav")
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, str(e))
    # 原始上传文件**留着不删**：它是这个声音唯一带真实呼吸和房间底噪的素材，
    # 后面做"真人感"（插入气口、铺底噪）全靠它。
    # 删掉的话就只能从清洗过的切片里找，而清洗链会把呼吸一起削掉，
    # 最后采到的"呼吸"其实是零。
    dur = duration(d / "ref.wav")
    if dur < 3:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, "音频太短（%.1f 秒），至少需要 3 秒清晰人声" % dur)
    v = {"id": vid, "name": name.strip() or "未命名声音", "note": note, "source": "upload", "base": "v2ProPlus",
         "created": datetime.now().strftime("%Y-%m-%d %H:%M"), "clip": {"start": 0, "end": round(min(dur, 8), 2), "text": ""},
         "gsv": None}
    rebuild_voice_cuts(v)
    save_voice(v)
    return voice_view(v)


@app.put("/api/voices/{vid}")
async def voice_update(vid: str, request: Request):
    body = await request.json()
    v = load_voice(vid)
    for k in ["name", "note", "base"]:
        if k in body:
            v[k] = body[k]
    if "clip" in body:
        old = dict(v.get("clip") or {})
        v["clip"] = {**old, **body["clip"]}
        if (old.get("start"), old.get("end")) != (v["clip"].get("start"), v["clip"].get("end")):
            rebuild_voice_cuts(v)
        else:
            v["clip"]["text"] = (v["clip"].get("text") or "").strip()
    save_voice(v)
    return voice_view(v)


def _busy_with(**kw):
    """有没有排队中/进行中的任务用到这个声音或训练"""
    for j in JOBS.values():
        if j.status in ("queued", "running") and all(j.params.get(k) == v for k, v in kw.items()):
            return True
    return False


def _remove_trained_files(gsv):
    """删掉训练出来的模型文件（只删 GPT-SoVITS 权重目录里的，别的路径一律不碰）"""
    if not gsv:
        return
    others = set()
    for d in VOICES.iterdir():
        try:
            g = json.loads((d / "voice.json").read_text("utf-8")).get("gsv") or {}
            others.update([g.get("gpt"), g.get("sovits")])
        except Exception:
            pass
    root = GSV.resolve()
    for key in ("gpt", "sovits"):
        f = gsv.get(key)
        if not f or f in others:
            continue
        p = Path(f).resolve()
        if str(p).startswith(str(root)) and p.parent.name.startswith(("GPT_weights", "SoVITS_weights")) and p.exists():
            p.unlink(missing_ok=True)
    eng = ENGINES_ALL["gsv"]
    if eng.extra.get("gpt") == gsv.get("gpt") or eng.extra.get("sovits") == gsv.get("sovits"):
        eng.extra = {}


@app.delete("/api/voices/{vid}")
def voice_delete(vid: str):
    if _busy_with(voice_id=vid):
        raise HTTPException(400, "这个声音还有配音任务在排队或进行中，等它完成（或取消）后再删除")
    d = voice_dir(vid)
    gsv = None
    try:
        gsv = json.loads((d / "voice.json").read_text("utf-8")).get("gsv")
    except Exception:
        pass
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    _remove_trained_files(gsv)
    return {"ok": True}


@app.post("/api/voices/{vid}/asr")
def voice_asr(vid: str):
    load_voice(vid)
    ensure_idle()
    j = submit("asr", "识别参考片段文字", job_asr_clip, {"voice_id": vid})
    return {"job": j.id}


def job_punc(job, text, engine="auto"):
    """给配音稿加标点、断气口。

    本地那个标点模型是"书面语"标点器：它只会在字缝里机械撒逗号，
    整篇全是逗号、每句停得一样长，念出来一顿一顿——这就是"节奏完全是错的"。
    所以默认走大模型：把引擎里每个标点的后果（停多少毫秒、句尾升还是降）
    一起交给它，让它只在该换气、该换语气的地方加。
    没配大模型时退回本地模型，并且在结果里说明。"""
    job.msg = "分析文字、标气口"
    cfg = llm.load()
    if engine in ("auto", "llm") and llm.configured(cfg):
        out = punctuate.llm_punctuate(
            text, lambda p, m: (setattr(job, "progress", p), setattr(job, "msg", m)))
        if not out.strip():
            raise RuntimeError("大模型没有返回内容，等一会儿再试，或到“设置”页换一个模型")
        return {"text": out, "engine": "llm", "model": (cfg.get("model") or "").strip()}
    if engine == "llm":
        raise RuntimeError("还没配大模型：请到“设置”页填服务地址、令牌和模型名")
    # 退路：本地标点模型（只补逗号句号，节奏一般，但不用联网）
    job.msg = "用本地模型补标点（没配大模型时只能这样）"
    p = DATA / "uploads" / ("_punc_%s.txt" % job.id)
    p.write_text(text, "utf-8")
    try:
        res = run_gsv_script(job, ["punc", p])
    finally:
        p.unlink(missing_ok=True)
    out = (res.get("text") or "").strip()
    if not out:
        raise RuntimeError("没能给这段文字加上标点，可以手动在句子之间打上逗号和句号")
    # 本地模型只会撒逗号句号，行尾和重复词照样会漏，用同一套兜底规则补上
    return {"text": punctuate.enforce(out), "engine": "local"}

def job_polish(job, text, do_punc=True, do_direct=True):
    """一键把文案收拾干净：先加标点，再标表演。

    为什么合成一个按钮而不是两个：
    标表演必须在标好标点的稿子上做——大模型看到的断句就是最终要念的样子，
    它才知道哪句该重、哪句前该换气。两件事有先后顺序，用户不该管这个顺序，
    所以合成一个动作。

    没配大模型时：标点退回本地模型（还能用），标表演直接跳过
    （本地模型干不了这个活，硬做只会标得乱七八糟）。
    """
    cfg = llm.load()
    has_llm = llm.configured(cfg)
    cur = text or ""
    notes = []

    if do_punc:
        if has_llm:
            job.msg = "正在断句…"
            job.progress = 8
            cur = punctuate.llm_punctuate(
                cur, lambda p, m: (setattr(job, "progress", int(8 + p * 0.55)),
                                   setattr(job, "msg", m)))
            if not cur.strip():
                raise RuntimeError("大模型没有返回内容，等一会儿再试，或到“设置”页换一个模型")
        else:
            notes.append("没配大模型，标点用的是本地模型（只有逗号句号，节奏一般）")
            job.msg = "正在断句（本地模型）…"
            p = DATA / "uploads" / ("_polish_%s.txt" % job.id)
            p.write_text(cur, "utf-8")
            try:
                res = run_gsv_script(job, ["punc", p])
            finally:
                p.unlink(missing_ok=True)
            out = (res.get("text") or "").strip()
            if out:
                cur = punctuate.enforce(out)
            else:
                notes.append("本地模型没能加上标点")

    if do_direct:
        if has_llm:
            job.msg = "正在标表演…"
            job.progress = 70
            cur = director.direct(cur, lambda p, m: (setattr(job, "progress", int(70 + p * 0.28)),
                                                    setattr(job, "msg", m)))
        else:
            notes.append("没配大模型，没有标表演（语气会比较平）")

    return {"text": cur, "notes": notes,
            "marks": {"重音": cur.count("{{重}}"), "气口": cur.count("{{气}}"),
                      "情绪": len(director.EMO_RX.findall(cur))}}


@app.post("/api/polish")
async def polish_text(request: Request):
    """一键收拾文案：加标点 + 标表演。"""
    b = await request.json()
    text = (b.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "文案是空的")
    if not strip_pauses(text).strip():
        raise HTTPException(400, "文案里只有停顿标记，没有要念的字")
    do_punc = b.get("punc", True)
    do_direct = b.get("direct", True)
    if do_direct and not llm.configured():
        raise HTTPException(400, "标表演需要大模型。请到“设置”页填服务地址和令牌")
    ensure_idle()
    j = submit("polish", "收拾文案：" + strip_pauses(text).strip()[:14], job_polish,
               {"text": text, "do_punc": do_punc, "do_direct": do_direct})
    return {"job": j.id}


@app.post("/api/punc")
async def add_punctuation(request: Request):
    b = await request.json()
    text = (b.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "文案是空的")
    if not strip_pauses(text).strip():
        raise HTTPException(400, "文案里只有停顿标记，没有要念的字")
    engine = b.get("engine") or "auto"
    if engine == "llm" and not llm.configured():
        cfg = llm.load()
        if not cfg.get("enabled", False):
            raise HTTPException(400, "大模型加标点在“设置”页被关掉了，打开以后才能用")
        raise HTTPException(400, "还没配大模型：请到“设置”页填服务地址和令牌")
    ensure_idle()
    j = submit("punc", "加标点：" + strip_pauses(text).strip()[:14], job_punc, {"text": text, "engine": engine})
    return {"job": j.id}


def job_direct(job, text):
    """给配音稿加表演记号（重音 / 气口 / 情绪）。

    标点只解决"哪里断一下"，不解决"这一句该重、该急、还是该沉下去"——
    这正是"语气情绪太平"的根源：整篇稿子每句都用同一种念法。
    这里让大模型在词前面插记号，合成时按记号调整语调强度、
    把重音词的音高抬一点、按记号决定要不要插气口。

    铁律跟加标点一样：一个字都不许改，模型返回的正文必须和原文逐字一致。
    """
    job.msg = "分析表演"
    cfg = llm.load()
    if not llm.configured(cfg):
        raise RuntimeError("还没配大模型：请到“设置”页填服务地址和令牌")
    out = director.direct(text, lambda p, m: (setattr(job, "progress", p), setattr(job, "msg", m)))
    if not out.strip():
        raise RuntimeError("大模型没有返回内容，等一会儿再试，或到“设置”页换一个模型")
    n_acc = out.count("{{重}}")
    n_br = out.count("{{气}}")
    n_emo = len(director.EMO_RX.findall(out))
    return {"text": out, "engine": "llm", "model": (cfg.get("model") or "").strip(),
            "marks": {"重音": n_acc, "气口": n_br, "情绪": n_emo}}


@app.post("/api/direct")
async def add_direction(request: Request):
    b = await request.json()
    text = (b.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "文案是空的")
    if not strip_pauses(text).strip():
        raise HTTPException(400, "文案里只有停顿标记，没有要念的字")
    if not llm.configured():
        raise HTTPException(400, "还没配大模型：请到“设置”页填服务地址和令牌")
    ensure_idle()
    j = submit("direct", "标注表演：" + strip_pauses(text).strip()[:14], job_direct, {"text": text})
    return {"job": j.id}


@app.post("/api/direct/clear")
async def clear_direction(request: Request):
    """把表演记号去掉（记号是给我们自己看的，导出给别人时不该带）"""
    b = await request.json()
    text = b.get("text") or ""
    return {"text": director.strip_marks(text)}


# ---- 设置（大模型接口由用户自己填）
@app.get("/api/settings")
def get_settings():
    cfg = llm.load()
    tok = cfg.get("token") or ""
    return {"llm": {"url": cfg.get("url") or "", "model": cfg.get("model") or "",
                    "punc_style": cfg.get("punc_style") or "克制",
                    "enabled": cfg.get("enabled", False),
                    # 令牌不回传明文，只告诉前端"已经填过了"，留空就是不改
                    "has_token": bool(tok), "token_tail": "",
                    "token": ""},
            "ready": llm.configured(cfg)}


@app.put("/api/settings")
async def put_settings(request: Request):
    b = await request.json()
    new = {}
    for k in ("url", "model", "punc_style", "enabled", "timeout", "max_tokens"):
        if k in b:
            new[k] = b[k]
    # 令牌：留空 = 不改；填了就更新
    if (b.get("token") or "").strip():
        new["token"] = b["token"].strip()
    if b.get("clear_token"):
        new["token"] = ""
    if "url" in new and new["url"]:
        new["url"] = new["url"].strip()
    cur = llm.save(new)
    return {"ok": True, "ready": llm.configured(cur)}


@app.post("/api/settings/test")
async def test_settings(request: Request):
    """测一下地址和令牌通不通，顺便把能用的模型名拉回来"""
    b = await request.json()
    cfg = dict(llm.load())
    # 允许用还没保存的值先测（用户填完就想点测试）
    if (b.get("url") or "").strip():
        cfg["url"] = b["url"].strip()
    if (b.get("token") or "").strip():
        cfg["token"] = b["token"].strip()
    if (b.get("model") or "").strip():
        cfg["model"] = b["model"].strip()
    if not llm.configured(cfg):
        raise HTTPException(400, "服务地址和令牌都要填")
    try:
        return llm.test(cfg)
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/api/settings/models")
def list_models():
    cfg = llm.load()
    if not llm.configured(cfg):
        raise HTTPException(400, "还没填服务地址和令牌")
    try:
        return {"models": llm.models(cfg)}
    except Exception as e:
        raise HTTPException(400, str(e))



# ---- 生成
@app.post("/api/gen/gsv")
async def gen_gsv(request: Request):
    b = await request.json()
    if not (b.get("text") or "").strip():
        raise HTTPException(400, "请先输入要配音的文字")
    if not strip_pauses(b["text"]).strip():
        raise HTTPException(400, "文案里只有停顿标记，没有要念的字")
    ensure_idle()
    load_voice(b.get("voice_id", ""))
    keys = ["voice_id", "text", "base", "speed", "temperature", "top_k", "top_p", "rep", "split", "interval", "seed", "punc", "intonation", "human", "room"]
    j = submit("gsv", "配音：" + b["text"].strip()[:16], job_gsv_tts, {k: b[k] for k in keys if k in b})
    return {"job": j.id}


@app.post("/api/gen/index")
async def gen_index(request: Request):
    b = await request.json()
    if not (b.get("text") or "").strip():
        raise HTTPException(400, "请先输入要配音的文字")
    ensure_idle()
    load_voice(b.get("voice_id", ""))
    keys = ["voice_id", "text", "emo_mode", "emo_audio", "emo_alpha", "emo_vector", "emo_text", "duration_factor",
            "interval_silence", "use_random", "label", "tone_name", "intonation", "temperature", "top_p", "top_k",
            "repetition_penalty", "max_tokens", "punc", "human", "room"]
    j = submit("index", (b.get("label") or "配音（带情绪）") + "：" + b["text"].strip()[:16], job_index_tts, {k: b[k] for k in keys if k in b})
    return {"job": j.id}


@app.post("/api/gen/seed")
async def gen_seed(request: Request):
    b = await request.json()
    if not b.get("source"):
        raise HTTPException(400, "请先录音或上传你自己念的音频")
    ensure_idle()
    load_voice(b.get("voice_id", ""))
    keys = ["voice_id", "source", "mode", "diffusion_steps", "length_adjust", "pitch", "f0", "cfg_rate",
            "convert_style", "label", "text"]
    j = submit("seed", b.get("label") or "真人变声", job_seed_vc, {k: b[k] for k in keys if k in b})
    return {"job": j.id}


# ---- 试听（只合成开头一小段，不用等整篇）
@app.post("/api/preview/gsv")
async def preview_gsv(request: Request):
    b = await request.json()
    if not (b.get("text") or "").strip():
        raise HTTPException(400, "请先在文案里写一句话")
    ensure_idle()
    load_voice(b.get("voice_id", ""))
    keys = ["voice_id", "text", "base", "speed", "temperature", "top_k", "top_p", "rep", "split", "interval", "seed", "punc", "intonation", "human", "room"]
    j = submit("preview", "试听配音", job_gsv_preview, {k: b[k] for k in keys if k in b})
    return {"job": j.id}


@app.post("/api/preview/index")
async def preview_index(request: Request):
    b = await request.json()
    if not (b.get("text") or "").strip():
        raise HTTPException(400, "请先在文案里写一句话")
    ensure_idle()
    load_voice(b.get("voice_id", ""))
    keys = ["voice_id", "text", "emo_mode", "emo_audio", "emo_alpha", "emo_vector", "emo_text", "duration_factor",
            "interval_silence", "use_random", "tone_name", "intonation", "temperature", "top_p", "top_k",
            "repetition_penalty", "max_tokens", "punc", "human", "room"]
    j = submit("preview", "试听配音（带情绪）", job_index_preview, {k: b[k] for k in keys if k in b})
    return {"job": j.id}


@app.post("/api/preview/seed")
async def preview_seed(request: Request):
    b = await request.json()
    if not b.get("source"):
        raise HTTPException(400, "请先录音或上传你念的音频")
    ensure_idle()
    load_voice(b.get("voice_id", ""))
    keys = ["voice_id", "source", "mode", "diffusion_steps", "length_adjust", "pitch", "f0", "cfg_rate", "convert_style"]
    j = submit("preview", "试听变声", job_seed_vc, {k: b[k] for k in keys if k in b} | {"preview": True})
    return {"job": j.id}


@app.get("/api/jobs/{jid}/ready")
def job_ready(jid: str):
    """正在生成时，把已经做好的前几段拼起来给用户先听。
    返回 {ready: 段数, url: 试听地址}；一段都还没好的时候 url 为空。"""
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404, "任务不存在（可能程序重启过）")
    tmpdir, segs = j.seg_dir, j.segs
    if not tmpdir or not segs:
        return {"ready": 0, "url": ""}
    done, done_texts = [], []
    for k, (seg, pause) in enumerate(segs):
        f = tmpdir / ("%03d.wav" % k)
        if seg and f.exists() and f.stat().st_size > 1000:
            done.append((f, pause))
            done_texts.append(seg)
        elif seg:
            break  # 按顺序做的，遇到还没做好的就停
    if not done:
        return {"ready": 0, "url": ""}
    out = DATA / "previews" / "_partial.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    # 跟正式成品用同一套处理（含升降调、重音），听到的才是最终效果
    # seg_info 也要传——不然"边做边听"里没有重音，
    # 跟最终成品听着不一样，使用者会分不清哪个是成品效果。
    join_with_pauses(done[:3], out, j.intonation, done_texts[:3],
                     voice_id=j.params.get("voice_id"),
                     human=j.params.get("human", 0.0), room=j.params.get("room", 0.0),
                     seg_info=j.seg_info,
                     rng=np.random.default_rng(j.params.get("seed", 0) or 0))   # 最多先拼 3 段，够听出语气了
    return {"ready": min(len(done), 3), "url": url_of(out), "dur": round(duration(out), 2)}


# ---- 训练
@app.get("/api/train")
def train_list():
    out = []
    for d in sorted(TRAIN.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            out.append(json.loads((d / "meta.json").read_text("utf-8")))
        except Exception:
            pass
    return out


@app.post("/api/train")
async def train_create(name: str = Form(...), uvr: str = Form("1"), dereverb: str = Form("1"), strong: str = Form("1"),
                       moss: str = Form("1"), hotwords: str = Form(""), files: list[UploadFile] = File(...)):
    ensure_idle()
    tid = now_id("t")
    d = train_dir(tid)
    (d / "input").mkdir(parents=True)
    for i, f in enumerate(files):
        dst = d / "input" / ("%02d%s" % (i, Path(f.filename or "a.wav").suffix.lower() or ".wav"))
        with open(dst, "wb") as out:
            while chunk := await f.read(1 << 20):
                out.write(chunk)
    m = {"id": tid, "name": name.strip() or "我的声音", "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
         "status": "queued", "files": [f.filename for f in files], "uvr": uvr == "1", "dereverb": dereverb == "1",
         "strong": strong == "1", "moss": moss == "1", "hotwords": hotwords}
    save_tmeta(m)
    j = submit("prep", "处理训练素材：" + m["name"], job_train_prep,
               {"tid": tid, "uvr": uvr == "1", "dereverb": dereverb == "1", "strong": strong == "1",
                "moss": moss == "1", "hotwords": hotwords})
    m["prep_job"] = j.id
    save_tmeta(m)
    return m


@app.get("/api/train/{tid}")
def train_get(tid: str):
    m = load_tmeta(tid)
    p = train_dir(tid) / "items.json"
    items = json.loads(p.read_text("utf-8")) if p.exists() else []
    for x in items:
        x["url"] = "/data/" + rel(train_dir(tid) / "slices" / x["file"])
    m["items"] = items
    return m


@app.put("/api/train/{tid}/items")
async def train_items(tid: str, request: Request):
    b = await request.json()
    p = train_dir(tid) / "items.json"
    items = {x["file"]: x for x in json.loads(p.read_text("utf-8"))}
    for x in b.get("items", []):
        if x.get("file") in items:
            items[x["file"]]["text"] = (x.get("text") or "").strip()
            items[x["file"]]["keep"] = bool(x.get("keep"))
    lst = list(items.values())
    p.write_text(json.dumps(lst, ensure_ascii=False, indent=1), "utf-8")
    m = load_tmeta(tid)
    m["minutes"] = round(sum(x["dur"] for x in lst if x.get("keep")) / 60, 1)
    save_tmeta(m)
    return {"ok": True, "minutes": m["minutes"]}


@app.post("/api/train/{tid}/prep")
def train_reprep(tid: str, max_clean: int = 0):
    m = load_tmeta(tid)
    if _busy_with(tid=tid):
        raise HTTPException(400, "这个训练已经在处理中了")
    ensure_idle()
    if max_clean:  # 最强去背景：四道处理全开
        m.update(uvr=True, dereverb=True, strong=True, moss=True)
    j = submit("prep", "处理训练素材：" + m["name"], job_train_prep,
               {"tid": tid, "uvr": m.get("uvr", True), "dereverb": m.get("dereverb", True),
                "strong": m.get("strong", True), "moss": m.get("moss", True),
                "hotwords": m.get("hotwords", "")})
    m["prep_job"] = j.id
    m["status"] = "queued"
    save_tmeta(m)
    return {"job": j.id}


def job_train_reasr(job, tid, hotwords=""):
    m = load_tmeta(tid)
    d = train_dir(tid)
    m["hotwords"] = hotwords
    save_tmeta(m)
    return run_gsv_script(job, ["reasr", "--work", d, "--hotwords", hotwords or ""])


@app.post("/api/train/{tid}/reasr")
async def train_reasr(tid: str, request: Request):
    b = await request.json()
    m = load_tmeta(tid)
    ensure_idle()
    j = submit("reasr", "重新识别文字：" + m["name"], job_train_reasr,
               {"tid": tid, "hotwords": b.get("hotwords", "")})
    m["status"] = "queued"
    m["reasr_job"] = j.id
    save_tmeta(m)
    return {"job": j.id}


@app.post("/api/train/{tid}/start")
async def train_start(tid: str, request: Request):
    b = await request.json()
    m = load_tmeta(tid)
    ensure_idle()
    j = submit("train", "训练专属声音：" + m["name"], job_train_run,
               {"tid": tid, "sovits_epochs": int(b.get("sovits_epochs", 8)), "gpt_epochs": int(b.get("gpt_epochs", 15))})
    m["train_job"] = j.id
    m["status"] = "queued_train"
    save_tmeta(m)
    return {"job": j.id}


@app.delete("/api/train/{tid}")
def train_delete(tid: str):
    if _busy_with(tid=tid):
        raise HTTPException(400, "这个训练正在处理或排队中，请先点“取消”，再删除")
    d = train_dir(tid)
    shutil.rmtree(d, ignore_errors=True)
    # 训练过程中的中间文件（已经训练好的声音在声音库里，不受影响）
    shutil.rmtree(GSV / "logs" / ("gg_" + tid), ignore_errors=True)
    return {"ok": True}


# ---- 作品库
@app.get("/api/outputs")
def outputs_list():
    files = sorted(OUTPUTS.glob("*/*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)[:300]
    out = []
    for f in files:
        meta = {}
        try:
            meta = json.loads(f.with_suffix(".json").read_text("utf-8"))
        except Exception:
            pass
        out.append({"file": rel(f), "url": url_of(f), "name": f.name, **meta})
    return out


def _del_output(file):
    p = data_path(file)
    if p.suffix == ".wav" and str(p).startswith(str(OUTPUTS.resolve())) and p.exists():
        p.unlink()
        p.with_suffix(".json").unlink(missing_ok=True)
        try:
            p.parent.rmdir()  # 当天文件夹空了就一起删
        except OSError:
            pass


@app.delete("/api/outputs")
def outputs_delete(file: str):
    _del_output(file)
    return {"ok": True}


@app.post("/api/outputs/delete")
async def outputs_delete_many(request: Request):
    b = await request.json()
    files = b.get("files") or []
    if b.get("all"):
        files = [rel(f) for f in OUTPUTS.glob("*/*.wav")]
    for f in files:
        _del_output(f)
    return {"ok": True, "count": len(files)}


def _dir_size(p: Path):
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


@app.get("/api/storage")
def storage():
    mb = lambda p: round(_dir_size(p) / 1048576, 1)
    return {"outputs": mb(OUTPUTS), "uploads": mb(DATA / "uploads"), "train": mb(TRAIN), "voices": mb(VOICES),
            "logs": mb(DATA / "logs")}


@app.post("/api/cleanup")
async def cleanup(request: Request):
    """清理：临时上传（录音/语气参考） + 旧日志 + 已完成训练的中间文件"""
    if any(j.status in ("queued", "running") for j in JOBS.values()):
        raise HTTPException(400, "还有任务在进行中，等任务结束后再清理")
    before = _dir_size(DATA)
    for f in (DATA / "uploads").iterdir():
        f.unlink(missing_ok=True) if f.is_file() else shutil.rmtree(f, ignore_errors=True)
    for f in (DATA / "logs").glob("job_*.log"):
        f.unlink(missing_ok=True)
    for d in TRAIN.iterdir():
        try:
            m = json.loads((d / "meta.json").read_text("utf-8"))
        except Exception:
            continue
        if m.get("status") == "done":  # 训练完的只留校对后的切片，删掉原始/分离出来的大文件
            for sub in ("raw", "vocal", "dry", "input"):
                shutil.rmtree(d / sub, ignore_errors=True)
            shutil.rmtree(GSV / "logs" / ("gg_" + m["id"]), ignore_errors=True)
    shutil.rmtree(GSV / "TEMP", ignore_errors=True)
    freed = max(0, before - _dir_size(DATA))
    return {"ok": True, "freed_mb": round(freed / 1048576, 1)}


@app.post("/api/open")
async def open_path(request: Request):
    b = await request.json()
    target = b.get("file")
    p = data_path(target) if target else DATA / b.get("dir", "outputs")
    if os.name == "nt":
        if p.is_file():
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            os.startfile(str(p))
    return {"ok": True}


# 只对外提供播放器所需的音频，配置、任务记录和模型目录均不挂载。
@app.get("/data/{resource:path}", include_in_schema=False)
def read_audio(resource: str):
    from fastapi import HTTPException
    from fastapi.responses import FileResponse
    base = DATA.resolve()
    try:
        target = (base / resource).resolve()
        parts = target.relative_to(base).parts
    except (ValueError, OSError, RuntimeError):
        raise HTTPException(status_code=404)
    if (len(parts) < 2 or parts[0] not in {"voices", "outputs", "previews", "uploads", "train"}
            or target.suffix.lower() not in {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}
            or not target.is_file()):
        raise HTTPException(status_code=404)
    return FileResponse(target)



@app.get("/")
def index():
    return FileResponse(str(APP_DIR / "static" / "index.html"))


app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")


# ---------------------------------------------------------------- 窗口
def open_window():
    """用客户电脑的默认浏览器打开界面"""
    url = "http://127.0.0.1:%d/" % PORT
    try:
        if os.name == "nt":
            os.startfile(url)
        else:
            webbrowser.open(url)
    except Exception:
        webbrowser.open(url)


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def shutdown_all():
    for e in ENGINES_ALL.values():
        e.stop()
    for j in JOBS.values():
        if j.proc is not None:
            kill_tree(j.proc.pid)


def watchdog():
    """浏览器页面关掉后自动退出，顺便把引擎都关了（有任务在跑时不退出）。
    普通浏览器会把后台标签页的定时器降到每分钟一次，所以等待时间要放宽：
    页面主动告别后 75 秒没心跳就退出；没告别（比如浏览器崩了）则 180 秒没心跳退出。"""
    while True:
        time.sleep(5)
        busy = any(j.status in ("queued", "running") for j in JOBS.values())
        if not LAST_PING["seen"] or busy:
            continue
        idle = time.time() - LAST_PING["t"]
        bye = LAST_PING.get("bye", 0) > LAST_PING["t"]
        if (bye and idle > 75) or idle > 180:
            log("界面页面已关闭，退出程序")
            shutdown_all()
            os._exit(0)


def fix_stuck_states():
    """程序被关掉时正在跑的训练，状态会卡在“处理中/训练中”。启动时把它们改成失败状态，
    这样界面上会显示“重新开始”，而不是一直转圈。"""
    for d in TRAIN.iterdir():
        p = d / "meta.json"
        if not p.exists():
            continue
        try:
            m = json.loads(p.read_text("utf-8"))
        except Exception:
            continue
        st = m.get("status")
        if st in ("queued", "prepping", "training", "queued_train"):
            m["status"] = "prep_failed" if st in ("queued", "prepping") else "train_failed"
            m["interrupted"] = True
            p.write_text(json.dumps(m, ensure_ascii=False, indent=1), "utf-8")
            log("训练状态已重置", m.get("name"), st, "->", m["status"])


def auto_clean():
    cut = time.time() - 3 * 86400
    for f in (DATA / "uploads").glob("*"):
        try:
            if f.is_file() and f.stat().st_mtime < cut:
                f.unlink()
        except Exception:
            pass


def fix_gsv_paths():
    """整合包里有个文件记着打包者自己电脑上的目录，别人电脑上如果正好也有那个目录，
    程序就会从旧副本里加载模块，导致改进用不上（包括导致训练失败的那个小模型）。
    启动时按本机目录修正一次。"""
    try:
        import importlib.util
        f = APP_DIR / "gsv" / "gsvpaths.py"
        spec = importlib.util.spec_from_file_location("gsvpaths", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if mod.fix_search_path(str(GSV)):
            log("已修正引擎目录里指向别人电脑的旧路径")
    except Exception as e:
        log("修正引擎目录的路径失败（不影响使用）", e)


def main():
    if port_in_use(PORT):
        # 已经在运行了：只打开一个新窗口
        open_window()
        return
    log("龟龟TTS 启动，目录：", ROOT)
    fix_gsv_paths()
    fix_stuck_states()
    auto_clean()
    threading.Thread(target=watchdog, daemon=True).start()

    def _open_later():
        for _ in range(100):
            if port_in_use(PORT):
                break
            time.sleep(0.2)
        open_window()

    threading.Thread(target=_open_later, daemon=True).start()
    try:
        uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
    finally:
        shutdown_all()


if __name__ == "__main__":
    main()
