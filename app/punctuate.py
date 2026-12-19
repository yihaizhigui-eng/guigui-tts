# -*- coding: utf-8 -*-
"""按语气给配音文案加标点。

为什么不用本地的标点模型：那个是"标准书面语"标点器，它只会在字缝里
机械地撒逗号——一篇文章全是逗号、每句断得一样长，念出来一顿一顿的，
而且它认为"每行末尾都该有个句号"。配音要的不是"语法正确的标点"，
是"哪里换气、哪里换语气"。

所以这里把配音引擎的真实后果交给大模型：每个标点后面停多少毫秒、
句尾音高往上还是往下多少半音。它照着这张表去判断该加什么、该省什么。
标点的落点由 punc_map 搬回原文，字和换行一个都不会被改。
"""
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import llm
import punc_map
from punc_map import PAUSE_RX as _PAUSE_RX

_PUNC = punc_map.PUNC

# 一段最多发多少字。太长模型容易漏行，也太慢
CHUNK = 500

SYSTEM = """你是短视频解说配音稿的"标点标注员"。你唯一的工作是在用户给的文字里加标点，一个字都不许改。

这个配音引擎按标点断句：你标的每个标点，都会变成一个真实的停顿。同一行里位置不同，停的时间也不同——
行中间的逗号只停 0.2 秒（喘口气），句号停 0.7 秒（话说完了）。所以标点不是排版，是呼吸。

注意：用户的稿子是一行一句写的，但**换行只是他排版的方式，不代表这句话结束了**。
有的行是半句话，下一行接着往下说（那种行尾就该是逗号）。
另外每行后面可能跟着 #!4000ms# 这类标记，那是**别的软件导入时要求的固定间隔**，
跟"这句话说没说完"没有任何关系——不要因为它后面要停 4 秒，就把这句话当成结束了。

三条硬规则，每一条都必须做到：

【1】每一行结尾必须有标点。用户是按"一行一句话"写稿的，不许让任何一行光秃秃地结束。
　标点什么，**只看这句话本身的意思**，不要管换行。
　· 这句话说完了 → 。
　· 这句话是提问、反问 → ？
　· 这句话在惊叹、拔高 → ！
　· 这句话还没说完、下一行接着说 → ，
　　　（判断依据是意思，不是换行：下一行以"说/就/才/也/还/又/而/可是/但是/所以/结果/然后"
　　　　这类词开头，多半是接着说的；上一行是"可偏偏..."这种半截话也一样）
　· 最后一行一定用收句的标点（。？！…）
　一句话：该是句号就是句号，该是逗号就是逗号，别为了"看起来整齐"把逗号改成句号。

【2】连着说的重复词，中间必须断开。不加标点引擎会连成一串念成"好的好的"四个字，听着像结巴。
　好的好的 → 好的，好的　　对对对 → 对，对，对，就是这样　　不行不行 → 不行，不行　　真的真的吗 → 真的，真的吗
　例外：叠词本身是一个词，不许拆——妈妈、爸爸、慢慢、看看、试试、谢谢、商量商量、研究研究、高高兴兴。

【3】句子中间该换气的地方要有逗号，但只能用逗号。找主谓之间、转折词前面、并列成分之间断：
　可偏偏这人脾气臭嘴还毒 → 可偏偏这人脾气臭，嘴还毒
　他推开门看见桌上放着一封信 → 他推开门，看见桌上放着一封信
　不是他不想去是他根本去不了 → 不是他不想去，是他根本去不了
　句中一律用 ，（或用 、表示并列）。**绝对不要用句号**——句号会把语调当场收死，
　而且停 0.7 秒，一句话中间出现这种停顿听起来就是被剁成了两截。
　但也不要三五个字就断一次，也不要把"一个""这个"这种词拆开。

其他要求：
　· 只用这些标点：，。！？、；：…　一律全角，不要用英文的 . , ? !
　· 《》「」『』""''（）【】和数字序号，配音引擎会整段删掉，不要用。
　· 问号感叹号只在真的需要变语气时用，平淡叙述用句号。
　· 换行和空行原样保留，一行还是一行，不许合并也不许拆成两行（程序会逐字校验，改了会被退回）。
　· 如果看到 #!4000ms# 这类标记，那是别的软件要求的固定间隔，一个字都不要动，也别在它前后加标点。
　· 不要输出解释、标题、代码块。只输出加了标点的原文。

示例（每行都收，句中只用逗号，重复词断开）：
输入：
第二天一早他又回到那家店
老板说昨晚没人来过
他愣在原地想了很久才明白那句话的意思
好的好的马上就来
输出：
第二天一早他又回到那家店，
老板说昨晚没人来过。
他愣在原地想了很久，才明白那句话的意思。
好的，好的，马上就来。

现在开始。只输出结果。"""

# 断句力度：只控制“句中的逗号有多密”。
# “每一行结尾必须有标点”“重复的词必须断开”“句中只用逗号”是硬规则，不受这里影响。
_STYLE = {
    "克制": "句中档：一行结尾一定标上，句中只在真的说不下去、必须换气的地方加逗号。",
    "适中": "句中档：一行结尾一定标上，句中按正常说话的呼吸来加，"
            "超过十二三字就找主谓、转折、并列的地方断一下。",
    "细致": "句中档：一行结尾一定标上，句中断得勤一些，适合慢节奏、抒情的片子。"
            "但不要把一个词拆开，也不要每三五个字就断一次。",
}

_clean = punc_map.clean
merge = punc_map.merge


# ---------------------------------------------------------------- 兜底硬规则
# “每行结尾必须有标点”“连着说的重复词必须断开”是用户明确要求的，
# 不能指望模型每次都做到（它偶尔会漏）。所以模型给完结果之后，
# 我们在代码里再核一遍——只补标点，一个字都不动。

# 下一行以这些词开头，说明它还接着上一行说，上一行就别用句号（会把语调收死）
_CONT = ("说", "就", "才", "也", "还", "又", "再", "却", "而", "然后", "结果", "所以",
         "因为", "可是", "但是", "不过", "而且", "并且", "于是", "接着", "最后", "毕竟",
         "其实", "当然", "另外", "同时", "甚至", "尤其", "反正", "总之", "要是", "如果",
         "虽然", "哪怕", "即使", "只要", "只有", "为了", "据说", "后来", "从此", "于是乎")

# 单个字重复时要断开的（这几种是在强调，不是叠词）
_EMPH = set("好是对行嗯哦噢啊哈嘿中")

# 两个字重复但属于正常的动词/形容词重叠（“商量商量”是一个词，不能拆）
_KEEP_AB = {"商量", "研究", "打听", "休息", "活动", "讨论", "考虑", "介绍", "收拾", "整理",
            "暖和", "高兴", "热闹", "认识", "锻炼", "检查", "准备", "打扫", "了解", "学习",
            "练习", "帮助", "明白", "清楚", "琢磨", "尝试", "体会", "欣赏", "补充", "说明",
            "解释", "观察", "分析", "交流", "沟通", "体验", "感受", "享受", "琢磨", "念叨"}

_CN = re.compile(r"[一-鿿]")


def _is_cn(ch):
    return bool(_CN.match(ch))


# 句末语气词：重复的词后面紧跟这些，说明它是句尾，不要再补逗号（“真的真的吗”）
_TAIL_WORDS = "吗呢吧啊呀嘛啦哈呗哦噢"


def _already_split(s, i, unit):
    """这一处是不是已经被标点隔开了：往后看，要么标点后紧跟同一个单元，
    要么这个单元本身后面就是标点。两种都算模型已经断好了。"""
    return _rest_is_split(s, i, unit)


def _rest_is_split(s, i, unit):
    """从 i 开始，把 unit 之间可能夹着的标点跳过去，看是不是同一个 unit 重复。"""
    j = i
    seen = 0
    while True:
        if s[j:j + len(unit)] != unit:
            break
        seen += 1
        j += len(unit)
        # 跳过中间夹的标点
        if s[j:j + 1] in punc_map.PUNC:
            j += 1
            continue
        break
    return seen >= 2


def split_repeats(s):
    """把连着说的重复词断开：“好的好的”→“好的，好的”，“对对对”→“对，对，对”。

    断开之后，如果后面还接着别的内容（“对对对就是这样”），最后那一个后面也要断，
    否则还是连在一起念：“对，对，对，就是这样”。
    正常的叠词（妈妈、慢慢、商量商量）不动；模型已经断好的（“对，对，对”）不重复加。"""
    out, i, n = [], 0, len(s)
    while i < n:
        ch = s[i]
        if not _is_cn(ch):
            out.append(ch)
            i += 1
            continue
        # 已经在标点后面了就不用再断（模型可能已经断好了）
        if out and out[-1] and out[-1][-1] in punc_map.PUNC:
            out.append(ch)
            i += 1
            continue
        hit = 0
        # 已经用标点隔开的（“对，对，对”）：把中间那个标点跳过去，
        # 后面还是同一个单元，就算重复；这种情况只要原样跟过去，不再插标点
        skip = 0
        if i + 1 < n and s[i + 1] in punc_map.PUNC:
            skip = 1
        # 单字重复：只在“好/对/是/行/嗯”这类强调字上断
        if ch in _EMPH and i + skip + 1 < n and s[i + skip + 1] == ch:
            hit = 1
        # 两个字重复：排除正常的动词重叠（商量商量、研究研究）
        if not hit and i + skip + 1 < n:
            unit2 = s[i:i + 2]
            if _is_cn(unit2) and len(unit2) == 2 and s[i + 2 + skip:i + 4 + skip] == unit2 and unit2 not in _KEEP_AB:
                hit = 2
        # 三个字以上的重复：几乎都是强调，直接断
        if not hit:
            for size in (3, 4):
                unit = s[i:i + size]
                if len(unit) == size and all(_is_cn(c) for c in unit) and s[i + size:i + size * 2] == unit:
                    hit = size
                    break
        if not hit:
            out.append(ch)
            i += 1
            continue
        unit = s[i:i + hit]
        # 模型已经用标点把它们隔开了（“对，对，对”）：原样跟过去，不再插标点
        if _rest_is_split(s, i, unit):
            out.append(unit)
            i += hit
            continue
        # 数一数这个单元连着重复了几次
        count, j = 1, i + hit
        while s[j:j + hit] == unit:
            count += 1
            j += hit
        if count < 2:
            out.append(ch)
            i += 1
            continue
        # 每个之间都断一下
        out.append("，".join(unit for _ in range(count)))
        nxt = s[j] if j < n else ""
        # 后面还接着别的内容（不是标点、不是句末语气词），最后一个也要断
        if nxt and nxt not in punc_map.PUNC and nxt not in _TAIL_WORDS and not nxt.isspace():
            out.append("，")
        i = j
    return "".join(out)


def _fix_line_end(line, is_last, nxt):
    """这一行结尾没标点就补一个。补什么看下一行接不接着说。
    行尾要是用户自己插的停顿标记（#!1000ms#），标点要加在标记前面。"""
    body = line.rstrip()
    if not body:
        return line
    # 把行尾的停顿标记先摘下来
    marks = ""
    while True:
        hits = list(_PAUSE_RX.finditer(body))
        if hits and hits[-1].end() == len(body):
            marks = body[hits[-1].start():] + marks
            body = body[:hits[-1].start()].rstrip()
            continue
        break
    if not body:
        return line
    if body[-1] in punc_map.PUNC:
        return body + marks
    if is_last:
        p = "。"
    elif nxt and any(nxt.startswith(w) for w in _CONT):
        p = "，"          # 下一行还接着这句话说：句中停顿，用逗号（短，不会把语调收死）
    else:
        p = "。"
    return body + p + marks


def enforce(text):
    """把两条硬规则补上：每一行结尾有标点、连着说的重复词断开。
    只加标点，不动任何字。模型已经标好的地方原样保留。"""
    if not text:
        return text
    lines = text.split("\n")
    # 先断重复词（逐行做，不跨行）
    lines = [split_repeats(ln) for ln in lines]
    # 再补行尾
    out = []
    for k, ln in enumerate(lines):
        nxt = ""
        for later in lines[k + 1:]:
            if later.strip():
                nxt = later.strip()
                break
        is_last = not nxt
        out.append(_fix_line_end(ln, is_last, nxt))
    return "\n".join(out)


def _split_long(s, limit=CHUNK):
    """超长的一段先按空行切，再按长度硬切"""
    if len(s) <= limit:
        return [s]
    out, buf = [], ""
    for part in re.split(r"(\n\s*\n)", s):
        if buf.strip() and len(buf) + len(part) > limit:
            out.append(buf)
            buf = ""
        buf += part
    if buf.strip():
        out.append(buf)
    res = []
    for c in out:
        while len(c) > limit:
            res.append(c[:limit])
            c = c[limit:]
        res.append(c)
    return res


def _one(chunk, sys_msg, cfg, tries=4):
    """给一小段加标点。

    重试三次，而且每次失败的原因不一样，所以分开处理：
    · 返回空内容 —— 站那边偶发截断/限流，稍等一下再发通常就好了；
    · 字数对不上 —— 模型改字了，重新发；
    · 其他报错 —— 直接抛（地址、令牌、模型名不对，重试没用）。
    """
    err = None
    # 输出额度按字数给。不同模型差得远：普通模型一个汉字 1~1.5 个 token，
    # 但"会思考"的模型（Gemini 3.x 这类）把额度花在大段推理上，
    # 实测 120 字的稿子要 4000 才够、2000 就截断了。
    # 所以从宽给，并且下面发现被截断时自动翻倍重试。
    n_est = len(punc_map.letters(chunk))
    want = max(4000, min(32000, n_est * 40))
    for i in range(tries):
        if i:
            time.sleep(1.5 * i)      # 空返回/被截断，多半是站那边一时抽风，等一下再发
        try:
            got = llm.chat([{"role": "system", "content": sys_msg}, {"role": "user", "content": chunk}],
                           cfg, max_tokens=want, temperature=0.3)
        except RuntimeError as e:
            msg = str(e)
            if llm.is_throttle(msg) and i < tries - 1:
                # 发得太快被限流：等久一点再发，别把整篇弄失败
                time.sleep(3.0 * (i + 1))
                err = "被限流了，等一会儿再试"
                continue
            if "空内容" in msg and i < tries - 1:
                err = "大模型返回了空内容（这个站偶尔会这样）"
                continue
            if "空内容" in msg:
                err = ("大模型连着几次返回空内容。多半是这个站这会儿不稳定，或者模型名的输出额度太小。"
                       "再点一次；还不行就到“设置”页换个模型")
                continue
            raise
        fixed = merge(chunk, _clean(got))
        if fixed is not None:
            return fixed
        # 字数对不上有两种：① 模型顺手改了个字（重发一次通常就好）；
        # ② 输出被额度截在半句上 —— 这种情况直接把额度翻倍再试。
        if (llm.LAST_FINISH.get("reason") in ("length", "max_tokens")) and want < 32000:
            want = min(32000, want * 2)
            err = "输出被截断了（已加大额度重试）"
        else:
            err = "大模型把文字改了（字数对不上）"
    raise RuntimeError(err + "。再点一次通常就好了；老是这样就换个模型。")


# ---------------------------------------------------------------- 停顿标记怎么绕开
# 以前是每遇到一个 #!4000ms# 就切开发一次请求：一篇稿子有十几个停顿标记就是
# 十几次网络往返，用户等到以为卡死了（龟龟："这个添加标点怎么这么慢啊"）。
# 现在整篇一次发过去（太长才按 CHUNK 拆几块）。
#
# 停顿标记不能直接发给模型——它会把 #!4000ms# 当成一串普通字符，
# 然后在它后面补句号（"点点关注#!4000ms#。"），念出来白白多停一次。
# 换成占位符也不行：模型照样会往占位符后面补标点，换回来就跑到标记后面去了。
# 所以这里不改字符、也不放占位符，只记"这个标记在第几个字之后"，
# 把标记整个拿掉再发，拿回来按字数插回原位。模型眼里从头到尾没有标记这回事。

def _mask(text):
    """把停顿标记挖掉。返回 (纯文字, [(第几个字之后, 标记), ...])"""
    hits = list(_PAUSE_RX.finditer(text))
    if not hits:
        return text, []
    plain, marks, cnt, pos = [], [], 0, 0
    for m in hits:
        seg = text[pos:m.start()]
        plain.append(seg)
        cnt += len(punc_map.letters(seg))
        marks.append((cnt, m.group(0)))
        pos = m.end()
    plain.append(text[pos:])
    return "".join(plain), marks


def _unmask(text, marks):
    """按"第几个字之后"把停顿标记插回去。

    标记一定插在那个字**之后、任何标点之前**：先说完这句话、停一下，
    再走标点带来的那点余韵，听起来才对。绝不放到标点后面去。"""
    if not marks:
        return text
    char_pos = [i for i, ch in enumerate(text) if ch not in punc_map.PUNC and not ch.isspace()]
    cut = {}
    for n, mark in marks:
        if n <= 0:
            idx = 0
        elif n >= len(char_pos):
            idx = len(text)
            # 末尾没有标点时，也允许挂在最后一个字后面
        else:
            # 停在第 n 个字之后、但要让过紧跟的标点：
            # 应该是"这句话。#!4000ms#"，先念完、收句号，再停那 4 秒；
            # 反过来写成"这句话#!4000ms#。"会变成停完 4 秒又补一个句号的停顿。
            idx = char_pos[n - 1] + 1
            while idx < len(text) and (text[idx] in punc_map.PUNC):
                idx += 1
        cut.setdefault(idx, []).append(mark)
    out = []
    for i in range(len(text) + 1):
        if i in cut:
            out.extend(cut[i])
        if i < len(text):
            out.append(text[i])
    return "".join(out)


# 同时发几块。
# 注意：不少聚合站其实是**把请求排队**处理的（实测某站 3 路并发总耗时 10.9 秒，
# 单路只要 3.1 秒）——这种情况下并发不但没用，还会撞 429 限流。
# 所以这里只开 2 路：碰到真能并发的站能省一半时间，碰到排队的站也不会太糟。
LANES = 2


def llm_punctuate(text, progress=None):
    """主入口：返回加好标点的整篇文字。

    停顿标记先挖掉，正文按 CHUNK 切块、几块同时发（最多 LANES 路），
    都回来之后按字数把标记放回原位。

    一万字的稿子 = 9 块 = 9 次请求，但并发 4 路，实际等两三块的时间。
    """
    cfg = llm.load()
    if not llm.configured(cfg):
        raise RuntimeError("还没配大模型")
    text = text or ""
    if not punc_map.letters(text):
        return text

    masked, marks = _mask(text)
    chunks = [c for c in _split_long(masked) if punc_map.letters(c)]
    if not chunks:
        return text

    style = _STYLE.get((cfg.get("punc_style") or "克制"), _STYLE["克制"])
    sys_msg = SYSTEM + "\n\n六、这次的断句力度：" + style
    total = len(chunks)

    outs = [None] * total
    if total == 1:
        if progress:
            progress(35, "大模型断句中…")
        outs[0] = _one(chunks[0], sys_msg, cfg)
    else:
        done = [0]
        lock = threading.Lock()

        def work(k):
            try:
                outs[k] = _one(chunks[k], sys_msg, cfg)
            except Exception:
                outs[k] = None      # 这块等会儿单独补，不让它拖垮整篇
            finally:
                with lock:
                    done[0] += 1
                    if progress:
                        progress(5 + int(88 * done[0] / total),
                                 "大模型断句中 %d/%d" % (done[0], total))

        with ThreadPoolExecutor(max_workers=LANES) as pool:
            list(pool.map(work, range(total)))
        # 并发撞上限流、或者某块一时没通过校验：剩下的块改成一条一条补，
        # 比整篇失败让用户重来一次强得多。
        missing = [k for k in range(total) if outs[k] is None]
        for k in missing:
            time.sleep(1.0)
            try:
                outs[k] = _one(chunks[k], sys_msg, cfg)
            except Exception as e:
                raise RuntimeError("第 %d/%d 块没加上标点：%s" % (k + 1, total, e))
        if any(o is None for o in outs):
            raise RuntimeError("有几块没加上标点，再点一次试试")

    if progress:
        progress(96, "补上漏掉的标点")
    # 两遍 enforce：第一遍在插入标记之前（行尾还是纯标点，好判断），
    # 第二遍在插入之后，兜住"某块模型原样返回、一个标点都没加"的情况——
    # 那种块的字数是对的，merge 会原样采纳，只能靠这里补上。
    # 顺序很讲究：
    #   ① 此时 outs 里还没有停顿标记，可以放心做半角→全角；
    #   ② enforce 补行尾、断重复词；
    #   ③ 最后才把 #!4000ms# 插回去 —— 全角化一定要在插入之前做完，
    #      否则标记里的 ! 会被转成 ！，#!4000ms# 就废了。
    got = enforce(punc_map.fullwidth("".join(outs)))
    got = enforce(got)          # 兜第二遍：某块模型原样返回时也能补上行尾
    return _unmask(got, marks)
