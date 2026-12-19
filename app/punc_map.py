# -*- coding: utf-8 -*-
"""把模型输出里的标点搬到原文上（不依赖任何第三方库）。

这是"加标点"最关键的一层保险：模型只被允许决定标点，字和空白一律用原文的。
所以它偶尔改错一个字、多加一个字、把两行合成一行，都不会污染用户的稿子——
用户的换行、空行、#!4000ms# 停顿标记一个都不动，那是镜头的切点。

规则只有一条，但很硬：**模型结果里的字必须和原文逐字一致**（标点和空白不算），
少一个字、多一个字都不采纳，整块退回原文并提示重试。
不这样卡住的话，模型漏掉一个字，后面所有标点就会集体错位半句，
出来的是"他说了三。遍"这种东西——比不加标点还糟。

大模型那条路（app/punctuate.py）和本地标点模型那条路
（app/gsv/guigui_gsv.py 的 add_punc）都用这里，行为才一致。
"""
import re

# 认得的所有标点：只有这些会被搬来搬去，其余符号（引号、书名号）会被丢掉
PUNC = set("，。！？、；：…—,.!?;:~-")
STRONG = set("。！？!?…")
WEAK = set("，、；：,—,;:")

# 停顿标记。用户自己画的气口，是硬边界
PAUSE_RX = re.compile(r"#[!！]\s*\d+(?:\.\d+)?\s*(?:ms|毫秒|s|秒)?\s*#|"
                      r"[\[【<＜]\s*停顿?\s*\d+(?:\.\d+)?\s*(?:ms|毫秒|s|秒)?\s*[\]】>＞]", re.I)


# 半角 → 全角。中文稿里混半角逗号句号很难看，而且导进别的软件容易出错，
# 所以模型给了半角也一律换成全角（英文句子里的不动，见 fullwidth()）。
_HALF2FULL = {",": "，", ".": "。", "?": "？", "!": "！", ";": "；", ":": "：",
              "(": "（", ")": "）"}


def fullwidth(s):
    """把半角标点换成全角。夹在两个英文字母/数字之间的不动（那是英文正文或小数）。"""
    if not s:
        return s
    out, n = [], len(s)
    for i, ch in enumerate(s):
        fw = _HALF2FULL.get(ch)
        if not fw:
            out.append(ch)
            continue
        prev_c = s[i - 1] if i else ""
        next_c = s[i + 1] if i + 1 < n else ""
        # 3.5、v1.2、A,B 这种是英文/数字里的标点，别动
        if prev_c.isascii() and prev_c.isalnum() and next_c.isascii() and next_c.isalnum():
            out.append(ch)
        else:
            out.append(fw)
    return "".join(out)


def is_p(ch):
    return ch in PUNC


def strip_marks(s):
    """把停顿标记（#!4000ms#、【停顿1.5秒】这类）整段拿掉，别让模型看见。

    模型会把 #!4000ms# 当成一串普通字符，然后往它后面补个句号或者往它中间插逗号，
    结果就是"点点关注#!4000ms#。"——标记后面多出一个标点，念出来白白多停一次。
    我们的做法是：发之前把标记挖掉换成占位符，拿回来再放回去，
    这样模型从头到尾看不见标记，也就不会去动它。"""
    return PAUSE_RX.sub("", s or "")


def letters(s):
    """只留字（去掉标点和空白）——用来确认模型没在改写"""
    return re.sub(r"[\W_]", "", s or "")


def clean(out):
    """剥掉模型偶尔多写的东西（代码块、'输出：'前缀、整体引号）"""
    t = (out or "").strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    t = re.sub(r"^(输出|结果|加好标点的原文|加标点后)[:：]?\s*", "", t)
    if len(t) >= 2 and t[0] in "“\"「『" and t[-1] in "”\"」』":
        t = t[1:-1]
    return t.strip()


def tidy(chs):
    """同一处给了好几个标点时整理一下，别叠成“，。”或“！！！”。
       · 同一个字重复 → 只留一个
       · 弱标点（，、；：—）后面跟了收句的（。！？…）→ 用收句的
       · 已经收句了，后面再来的弱标点丢掉
       · 问号和感叹号连写（？！）是有意义的，保留"""
    out = []
    for ch in chs:
        if not out:
            out.append(ch)
            continue
        prev = out[-1]
        if ch == prev:
            continue
        if ch in STRONG and prev in WEAK:
            out[-1] = ch
            continue
        if prev in STRONG and ch in WEAK:
            continue
        out.append(ch)
    return "".join(out)


def remap(src, out):
    """把 out 里的标点搬到 src 上。字对不上就返回 None（整块不采纳）。

    原文那个位置已经有标点的，用模型给的替换掉（逗号→句号是有意义的）；
    原文没有、模型给了的，插进去；模型没提到的标点，保留用户自己写的。
    模型给的引号、书名号这类引擎会丢掉的符号，一律不收。"""
    if letters(src) != letters(out):
        return None
    # 原文里每个"字"的序号（标点空白不算），用来给标点定位
    res, cnt, i = [], -1, 0
    while i < len(src):
        ch = src[i]
        if is_p(ch):
            j = i
            while j < len(src) and is_p(src[j]):
                j += 1
            res.append(("p", src[i:j]))      # 原文这一段标点，先占位，等模型的决定来覆盖
            i = j
            continue
        res.append(("c", ch))
        if not ch.isspace():
            cnt += 1
        i += 1
    # 模型那边：每个标点挂到它前面那个字的序号上
    ins, li = {}, -1
    for ch in out:
        if is_p(ch):
            ins.setdefault(li, []).append(ch)
        elif not ch.isspace():
            li += 1
    # 重放：字照抄，标点用它给的（它没提这个位置就留原文的）
    out_chunks, cnt, last_c = [], -1, -1
    for k, (kind, s) in enumerate(res):
        if kind == "c":
            out_chunks.append(s)
            if not s.isspace():
                cnt += 1
                last_c = k
                if cnt in ins and not _has_punc_after(res, k):
                    out_chunks.append(tidy(ins[cnt]))
        else:
            out_chunks.append(tidy(ins[cnt]) if cnt in ins else s)
    return "".join(out_chunks)


def _has_punc_after(res, k):
    """这个字后面紧跟着是不是原文本来就有的标点"""
    for kind, s in res[k + 1:]:
        if kind == "p":
            return True
        if not s.isspace():
            return False
    return False


def merge(src, out):
    """整块搬；整块对不上就按行搬（模型把行合并/拆开时还能救回来）。失败返回 None。"""
    got = remap(src, out)
    if got is not None:
        return got
    s_lines, o_lines = src.split("\n"), out.split("\n")
    if len(s_lines) == len(o_lines) and len(s_lines) > 1:
        fixed = [remap(a, b) for a, b in zip(s_lines, o_lines)]
        if all(x is not None for x in fixed):
            return "\n".join(fixed)
    return None
