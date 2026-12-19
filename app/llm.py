# -*- coding: utf-8 -*-
"""大模型接口（用户自己填服务地址 + 令牌）。

只干两件事：发请求、把结果从各种返回格式里抠出来。
地址随便填都行——只填域名、填到 /v1、或者填完整的接口地址，这里都会补齐；
OpenAI 兼容格式（/v1/chat/completions，Bearer 令牌）和 Anthropic 格式
（/v1/messages，x-api-key）都认，绝大多数聚合站用的是前一种。
"""
import json
import re
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "data" / "settings.json"

DEFAULT = {"url": "", "token": "", "model": "", "enabled": False, "timeout": 180, "max_tokens": 4000,
           "punc_style": "克制"}


def load():
    cfg = dict(DEFAULT)
    try:
        cfg.update(json.loads(CFG_PATH.read_text("utf-8")).get("llm") or {})
    except Exception:
        pass
    return cfg


def save(new):
    """只覆盖传进来的那几项，别的设置（以后加的）不动。
    token 留空 = 不改（界面上的输入框永远是空的，留空表示"沿用已保存的"）；
    要清掉它必须明确传 clear_token=True。"""
    all_cfg = {}
    try:
        all_cfg = json.loads(CFG_PATH.read_text("utf-8"))
    except Exception:
        pass
    cur = dict(DEFAULT)
    cur.update(all_cfg.get("llm") or {})
    for k in DEFAULT:
        if k in (new or {}) and new[k] is not None:
            cur[k] = new[k]
    if (new or {}).get("clear_token"):
        cur["token"] = ""
    for k in ("url", "token", "model"):
        if isinstance(cur.get(k), str):
            cur[k] = cur[k].strip()
    if isinstance(cur.get("timeout"), (int, float)):
        cur["timeout"] = max(10, min(600, int(cur["timeout"])))
    all_cfg["llm"] = cur
    CFG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CFG_PATH.write_text(json.dumps(all_cfg, ensure_ascii=False, indent=2), "utf-8")
    return cur


def configured(cfg=None):
    cfg = cfg or load()
    if not cfg.get("enabled", False):
        return False      # 用户关掉了大模型，就走本地
    return bool((cfg.get("url") or "").strip() and (cfg.get("token") or "").strip())


# 三种格式都认：OpenAI 兼容（/v1/chat/completions）、Anthropic（/v1/messages）、
# Gemini（/v1beta/models/<模型>:generateContent）。大多数聚合站用的是第一种，
# 但也有不少站直接转发 Gemini 的原生接口，所以这个也得支持。

_GEMINI_ACTIONS = (":generatecontent", ":streamgeneratecontent")


def _gemini_model(url):
    """从 Gemini 风格的地址里抠出模型名：.../models/gemini-2.0-flash:generateContent"""
    m = re.search(r"/models/([^:/]+)", url)
    return m.group(1) if m else ""


def resolve(url):
    """把用户填的地址补成能直接 POST 的接口地址。返回 (地址, 格式)。"""
    u = (url or "").strip()
    if not u:
        raise RuntimeError("还没填服务地址")
    if "://" not in u:
        u = "https://" + u
    u = u.rstrip("/")
    low = u.lower()

    # 已经是完整地址
    if low.endswith("/chat/completions"):
        return u, "openai"
    if low.endswith("/messages"):
        return u, "anthropic"
    for act in _GEMINI_ACTIONS:
        if low.endswith(act):
            # 统一用不带流式的 generateContent
            return u[: -len(act)] + ":generateContent", "gemini"

    # Gemini 官方域名
    if "generativelanguage.googleapis.com" in low or "generativelanguage" in low:
        if "/models/" in low:
            return u + ":generateContent", "gemini"
        # 注意：不能用 rstrip("/v1beta")——它按字符集剥，会把结尾的字符一起吃掉
        base = re.sub(r"/(v1beta|v1)/?$", "", u)
        if base.endswith("/models"):
            return base, "gemini_list"
        return base + "/v1beta/models", "gemini_list"
    if ":generatecontent" in low or ":streamgeneratecontent" in low:
        return u, "gemini"
    # /v1beta/models 这一层最常见（Gemini 的模型列表接口就是这个），
    # 必须排在 /v1 那条前面判断，否则会被当成 OpenAI 地址拼成 .../models/v1/chat/completions
    if low.endswith("/v1beta/models") or low.endswith("/beta/models") or low.endswith("/models"):
        return u, "gemini_list"
    if low.endswith("/v1beta") or low.endswith("/v1beta/"):
        return u + "/models", "gemini_list"

    if low.endswith("/v1") or low.endswith("/compatible-mode/v1"):
        if "anthropic" in low:
            return u + "/messages", "anthropic"
        if "gemini" in low or "google" in low:
            return u + "/beta/models", "gemini_list"
        return u + "/chat/completions", "openai"
    if "anthropic" in low:
        return u + "/v1/messages", "anthropic"
    if "gemini" in low or "google" in low:
        return u + "/v1beta/models", "gemini_list"
    return u + "/v1/chat/completions", "openai"


def _base(url):
    """接口地址去掉最后一段，用来请求 /models"""
    u, _ = resolve(url)
    for tail in ("/chat/completions", "/messages"):
        if u.endswith(tail):
            return u[: -len(tail)]
    return u


def _headers(cfg, kind):
    tok = (cfg.get("token") or "").strip()
    if kind == "anthropic":
        return {"x-api-key": tok, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
    return {"Authorization": "Bearer " + tok, "Content-Type": "application/json"}


def is_throttle(msg):
    """这个报错是不是"发太快了"，值得等一会儿再试"""
    m = str(msg or "")
    return ("限流" in m) or ("429" in m) or ("rate limit" in m.lower()) or ("too many" in m.lower())


def _err(r):
    """把服务端的报错翻成人话"""
    txt = ""
    try:
        j = r.json()
        e = j.get("error")
        txt = (e.get("message") if isinstance(e, dict) else str(e)) or j.get("message") or ""
    except Exception:
        txt = (r.text or "")[:300]
    if r.status_code in (401, 403):
        return "令牌不对或没有权限（HTTP %s）：%s" % (r.status_code, txt[:200])
    if r.status_code == 404:
        return "接口地址不对（HTTP 404）。检查一下地址是不是少了 /v1 或者多写了路径：%s" % (txt[:200] or r.url)
    if r.status_code == 429:
        return "被限流了（HTTP 429），等一会儿再试：%s" % txt[:200]
    return "服务端返回 %s：%s" % (r.status_code, txt[:300])


def models(cfg=None, timeout=30):
    """列一下这个令牌能用哪些模型（拿不到就返回空，不算失败）"""
    cfg = cfg or load()
    url, kind = resolve(cfg.get("url"))
    out = []
    if kind == "gemini_list":
        # Gemini 原生：GET {base}/models?key=...
        base = url.rstrip("/")
        try:
            r = httpx.get(base, params={"key": (cfg.get("token") or "").strip()},
                          headers={"Content-Type": "application/json"}, timeout=timeout)
            if r.status_code == 200:
                for x in (r.json().get("models") or []):
                    name = (x.get("name") or "") if isinstance(x, dict) else ""
                    name = name.split("/")[-1]
                    if name:
                        out.append(name)
        except Exception:
            pass
        return _uniq(out)
    urls = [_base(cfg.get("url")) + "/models"]
    for u in urls:
        try:
            r = httpx.get(u, headers=_headers(cfg, "openai"), timeout=timeout)
            if r.status_code != 200:
                continue
            data = r.json().get("data") or r.json().get("models") or []
            for x in data:
                mid = x.get("id") if isinstance(x, dict) else str(x)
                if mid:
                    out.append(mid)
            if out:
                break
        except Exception:
            continue
    return _uniq(out)


def _uniq(xs):
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def chat(messages, cfg=None, max_tokens=None, temperature=0.3, timeout=None):
    """发一轮对话，返回纯文本。出错抛 RuntimeError（中文、能看懂）。"""
    cfg = cfg or load()
    if not configured(cfg):
        raise RuntimeError("还没配大模型：请到“设置”页填服务地址和令牌")
    url, kind = resolve(cfg.get("url"))
    model = (cfg.get("model") or "").strip()
    if not model:
        ms = models(cfg)
        if not ms:
            raise RuntimeError("还没填模型名，自动获取也失败了。请在“设置”页点“测试连接”，选一个模型")
        model = ms[0]
    mt = int(max_tokens or cfg.get("max_tokens") or 4000)
    to = float(timeout or cfg.get("timeout") or 180)

    if kind == "gemini_list":
        # 用户只填到 /v1beta/models 这一层，模型名又填了：拼成真正的接口
        url = url.rstrip("/") + "/" + model + ":generateContent"
        kind = "gemini"

    if kind == "gemini":
        # Gemini 原生格式：system 单独一个字段，其余都是 contents 数组，
        # 角色叫 user / model，文字包在 parts 里。输出上限叫 maxOutputTokens。
        sys = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
        contents = []
        for m in messages:
            if m.get("role") == "system":
                continue
            contents.append({"role": "model" if m.get("role") == "assistant" else "user",
                             "parts": [{"text": m.get("content") or ""}]})
        payload = {"contents": contents,
                   "generationConfig": {"temperature": temperature, "maxOutputTokens": mt}}
        if sys:
            payload["systemInstruction"] = {"parts": [{"text": sys}]}
        return _gemini_post(url, payload, cfg, to)

    if kind == "anthropic":
        sys = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
        msgs = [m for m in messages if m.get("role") != "system"]
        payload = {"model": model, "max_tokens": mt, "temperature": temperature, "messages": msgs}
        if sys:
            payload["system"] = sys
    else:
        payload = {"model": model, "messages": messages, "temperature": temperature,
                   "max_tokens": mt, "stream": False}

    # 各家对输出上限的写法不一样：多数认 max_tokens，新的 OpenAI 模型只认
    # max_completion_tokens。按报错信息换名字、降档重试一次，别的错直接抛。
    variants = [("max_tokens", mt)]
    if mt > 1200:
        variants.append(("max_tokens", 1200))
    variants.append(("max_completion_tokens", mt))
    last = None
    for field, cap in variants:
        body = dict(payload)
        body.pop("max_tokens", None)
        body[field] = cap
        try:
            r = httpx.post(url, headers=_headers(cfg, kind), json=body, timeout=to)
        except httpx.TimeoutException:
            raise RuntimeError("大模型 %d 秒没回复（%s）。网络不通，或者这个站太慢，可以换个地址" % (int(to), url))
        except Exception as e:
            raise RuntimeError("连不上大模型（%s）：%s" % (url, e))
        if r.status_code == 200:
            return _text(r, kind)
        msg = _err(r)
        low = (r.text or "").lower()
        retryable = ("max_tokens" in low or "max_completion_tokens" in low or
                     "max output" in low or "too large" in low or "invalid" in low and "token" in low)
        if not retryable:
            raise RuntimeError(msg)
        last = msg
    raise RuntimeError(last or "大模型没有返回内容")


def _gemini_post(url, payload, cfg, timeout):
    """发 Gemini 原生请求。令牌按官方习惯放在 ?key=，也带一份 Authorization
    头——不少聚合站只认后者。两边都给，哪边好用哪边。"""
    tok = (cfg.get("token") or "").strip()
    headers = {"Content-Type": "application/json"}
    params = {}
    if tok:
        params["key"] = tok
        headers["Authorization"] = "Bearer " + tok
        headers["x-goog-api-key"] = tok
    try:
        r = httpx.post(url, headers=headers, params=params, json=payload, timeout=timeout)
    except httpx.TimeoutException:
        raise RuntimeError("大模型 %d 秒没回复（%s）。网络不通，或者这个站太慢" % (int(timeout), url))
    except Exception as e:
        raise RuntimeError("连不上大模型（%s）：%s" % (url, e))
    if r.status_code != 200:
        raise RuntimeError(_err(r))
    return _text(r, "gemini")


# 上一次请求为什么停的：stop = 正常说完，length = 被输出额度截断了。
# 加标点那边要靠它判断"这几行没标点"是真的没有，还是尾巴被砍掉了。
LAST_FINISH = {"reason": None}


def _note_finish(reason):
    LAST_FINISH["reason"] = (reason or "").lower() or None


def _text(r, kind):
    try:
        d = r.json()
    except Exception:
        raise RuntimeError("大模型返回的不是 JSON：%s" % (r.text or "")[:200])
    if kind == "gemini":
        # Gemini：candidates[0].content.parts[].text
        cands = d.get("candidates") or []
        txt = ""
        for c in cands:
            fr = c.get("finishReason") or ""
            _note_finish("length" if fr == "MAX_TOKENS" else fr)
            for part in ((c.get("content") or {}).get("parts") or []):
                if isinstance(part, dict) and not part.get("thought"):
                    txt += part.get("text") or ""
        if not txt and d.get("promptFeedback"):
            fb = d["promptFeedback"]
            raise RuntimeError("Gemini 没有返回内容（%s）。可能是内容被拦了，换个模型或者改改措辞"
                               % (fb.get("blockReason") or fb.get("finishReason") or "未知原因"))
    elif kind == "anthropic":
        _note_finish(d.get("stop_reason"))
        blocks = d.get("content") or []
        txt = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))
    else:
        ch = (d.get("choices") or [{}])[0]
        _note_finish(ch.get("finish_reason"))
        m = ch.get("message") or {}
        txt = m.get("content") or ""
        if isinstance(txt, list):  # 少数站返回分段内容
            txt = "".join(x.get("text", "") for x in txt if isinstance(x, dict))
        if not txt:
            txt = m.get("reasoning_content") or ch.get("text") or ""
    if not isinstance(txt, str):
        txt = str(txt)
    if not txt.strip():
        raise RuntimeError("大模型返回了空内容。可能是这个站的输出长度限制把它截断了，"
                           "换个模型或者到“设置”页调低断句力度再试")
    return txt


def test(cfg=None):
    """测一下能不能用：返回 {reply, endpoint, model, models}"""
    cfg = cfg or load()
    url, kind = resolve(cfg.get("url"))
    ms = models(cfg, timeout=20)
    model = (cfg.get("model") or "").strip() or (ms[0] if ms else "")
    if not model:
        raise RuntimeError("这个地址拿不到模型列表，请在“设置”页手动填一个模型名")
    c = dict(cfg)
    c["model"] = model
    reply = chat([{"role": "user", "content": "只回复两个字：可以"}], c, max_tokens=16, temperature=0, timeout=60)
    return {"ok": True, "reply": reply.strip()[:60], "endpoint": url, "format": kind,
            "model": model, "models": ms[:200]}
