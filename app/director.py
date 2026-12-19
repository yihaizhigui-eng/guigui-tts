# -*- coding: utf-8 -*-
"""导演标注层：在标点之外，再标"这句话该怎么念"。

标点只回答了"哪里断一下"，没回答"这一句该重、该急、该沉下去"。
这正是"语气情绪太平"的根源——整篇稿子的每一句都用同一种念法，
标点再准也只是把同样的念法切得更碎。

所以这里让大模型再标一层，标三样东西：
· 重音：这一句里哪个词是重点（"他{{重}}愣在原地"）
· 气口：这一句前面要不要换气（真人说长句中间会换气，合成音不会）
· 情绪：这一句是叙述还是拔高（拔高的那句，语调强度调高）

**标注用行内标记跟着词走**，而不是另外给一张"第几句是什么"的表。
原因是最后要落到"某个词的音高抬一点"，必须知道词在句子里的位置；
行内标记天然带着这个位置，合成时按位置折算成时间，不用再做一次对齐。

铁律还是那条（跟 punc_map 一样）：**一个字都不许改**。
模型返回的正文去掉标记后，必须和原文逐字一致，否则整块退回。
"""
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import llm
import punc_map
import emphasis

# 情绪标记：{{情急}} 这种，情绪字紧跟在"情"后面
EMO_RX = re.compile(r"\{\{\s*情\s*([平急压叹疑])\s*\}\}")
# 行内标记。模型要能照着输出，而且不能跟稿子里可能出现的符号冲突
# （稿子里会有 #!4000ms#、中文标点），所以用 {{ }} 这种少见写法。
MARK_RE = re.compile(r"\{\{\s*(重|气)\s*\}\}")

# 情绪标记 -> (名称, 语调强度倍率)
# 只留真正影响听感的几档，不要把情绪拆太碎——拆碎了模型就会乱标。
EMOTIONS = {
    "平": ("平静", 1.0),
    "急": ("急切", 1.35),
    "压": ("压低", 0.75),
    "叹": ("感慨", 0.85),
    "疑": ("疑问", 1.25),
}

CHUNK = 500
LANES = 2

SYSTEM = """你是短视频解说配音的"表演指导"。你在给配音稿标表演记号。

配音员拿到稿子只能照着念，标点只告诉他"哪里断一下"，但没告诉他
"这一句该重、该急、还是该沉下去"。你的工作就是补上这一层。

**你唯一要做的是插入记号，一个字都不许改、不许加、不许删、不许调换顺序。**

三种记号，插在词的前面（记号紧挨着它标注的那个词）：

{{重}} —— 重音。标在这一句里最该被听见的词前面。
　　不是每个句子都有重音。一句话最多标一个。
　　该标什么：转折之后的关键词（"可偏偏{{重}}脾气臭"）、
　　　数字和金额（"赔了{{重}}三千万"）、结论性的判断（"他{{重}}根本不想去"）、
　　　反问和强调的词。
　　不该标：代词、虚词、句子的主干（"他{{重}}说"不用标）、每句都标。

{{气}} —— 气口。标在这一句**开头**（句子的第一个词前面），表示
　　念这一句之前先吸一口气。
　　什么时候要：这一句比较长、或者上一句刚说完一个完整的段落、
　　　或者这句是个转折的开始。句子很短、连着往下说的时候不用标。
　　不是每一句都要有气口。

{{情}} —— 情绪。标在这一句**开头**，表示这一句的念法要变。
　　而且必须紧跟一个情绪名，格式是 {{情急}} 这样：
　　　{{情平}} —— 正常叙述（绝大多数句子都是这个，其实可以不标）
　　　{{情急}} —— 语速快、带劲、往上冲（"他一把推开那扇门"）
　　　{{情压}} —— 压低声音、放慢、沉下去（爆料、说悄悄话）
　　　{{情叹}} —— 叹气、感慨、拖着尾巴
　　　{{情疑}} —— 疑问、试探、往上挑
　　默认不标；只有明显该换一种念法时才标，而且全文里这种地方不要太多
　　（十句话里最多两三句）。

硬性要求：
· 只加记号，正文一个字都不许改。
· 记号要插在词**前面**，不要插在词后面，也不要插在标点后面。
· 不要输出解释、不要输出标题、不要用代码块。只输出加了记号的原文。
· 如果看到 #!4000ms# 这类标记，那是别的软件要求的固定间隔，一个字都不要动，
　　也不要在它前后加记号。
· 换行原样保留，一行还是一行。

示例：
输入：
老板说昨晚没人来过
他愣在原地想了很久才明白那句话的意思
{{气}}他一把推开那扇门
输出：
老板说昨晚没人来过
他{{重}}愣在原地想了很久才明白那句话的意思
{{气}}{{情急}}他一把推开那扇门

现在开始。只输出结果。"""


def strip_marks(s):
    """去掉所有记号，只留正文"""
    return EMO_RX.sub("", MARK_RE.sub("", s or ""))


def letters(s):
    """只留字（去记号、去标点、去空白），用来核对模型没改字"""
    return punc_map.letters(strip_marks(s))


def clean(out):
    """剥掉模型偶尔多写的东西"""
    t = (out or "").strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    t = re.sub(r"^(输出|结果|标注后|加记号后)[:：]?\s*", "", t)
    if len(t) >= 2 and t[0] in "“\"「『" and t[-1] in "”\"」』":
        t = t[1:-1]
    return t.strip()


def _mask(text):
    """把停顿标记挖掉（跟加标点那条路一样，模型不该看见它们）"""
    return punc_map.PAUSE_RX.sub("", text or "")


def _unmask(text, marks):
    """把停顿标记按"第几个字之后"放回去。

    **口径必须和 _mask 一致，而且必须排除导演记号。**

    _mask 是把停顿标记挖掉、拿剩下正文数"第几个字"记下来的。
    放回去的时候，拿到手的文本里已经多了导演记号（{{重}} 这种），
    所以数的时候得把记号整体跳过去——记号里的"重"不是正文的字。

    之前这里有两个错：
    1. 口径不一致：_mask 用 punc_map.letters()（去掉标点和空白），
       这里却用"除了 {} 和空白都算"，标点也被算成一个位置。
       句子里逗号越多，位置偏得越前，标记就插到句子中间去
       （"让他一直站在原#!500ms#地"）。
    2. 记号里的字被算了进去：导演记号会往前挪位置，
       一次标表演就把所有停顿标记的位置都带偏了。
    """
    if not marks:
        return text
    # 数"正文的字"在文本里的位置：跳过导演记号，跳过标点和空白。
    # 判据用 isalnum()：punc_map.letters() 内部是 re.sub(r"[\W_]", "")，
    # 两者对汉字/字母/数字的结果完全一样（\W 就是非字母数字）。
    keep = []
    i, n = 0, len(text)
    while i < n:
        # 导演记号：整段跳过，里面的字不算
        if text.startswith("{{", i):
            j = text.find("}}", i)
            i = (j + 2) if j >= 0 else i + 2
            continue
        ch = text[i]
        if ch.isalnum():
            keep.append(i)
        i += 1
    cut = {}
    for n, mark in marks:
        if n <= 0:
            idx = 0
        elif n >= len(keep):
            idx = len(text)
        else:
            idx = keep[n - 1] + 1
            # 让过紧跟的标点：标记要落在"这个字之后、标点之前"
            # （先说完这句话、停一下，再走标点带来的那点余韵）
            while idx < len(text) and text[idx] in punc_map.PUNC:
                idx += 1
        cut.setdefault(idx, []).append(mark)
    out = []
    for i in range(len(text) + 1):
        if i in cut:
            out.extend(cut[i])
        if i < len(text):
            out.append(text[i])
    return "".join(out)


def _split_long(s, limit=CHUNK):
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


def _one(chunk, sys_msg, cfg, tries=3):
    """给一小段加表演记号。字对不上就重试。"""
    err = None
    n_est = len(punc_map.letters(chunk))
    want = max(4000, min(32000, n_est * 40))
    for i in range(tries):
        if i:
            time.sleep(1.5 * i)
        try:
            got = llm.chat([{"role": "system", "content": sys_msg},
                            {"role": "user", "content": chunk}],
                           cfg, max_tokens=want, temperature=0.35)
        except RuntimeError as e:
            msg = str(e)
            if llm.is_throttle(msg) and i < tries - 1:
                time.sleep(3.0 * (i + 1))
                err = "被限流了，等一会儿再试"
                continue
            if "空内容" in msg and i < tries - 1:
                err = "大模型返回了空内容"
                continue
            raise
        if llm.LAST_FINISH.get("reason") in ("length", "max_tokens") and want < 32000:
            want = min(32000, want * 2)
            err = "输出被截断了（已加大额度重试）"
            continue
        got = clean(got)
        # 字必须逐字一致（记号不算字）
        if letters(chunk) == letters(got):
            return got
        err = "大模型把文字改了（字数对不上）"
    raise RuntimeError((err or "标注失败") + "。再点一次通常就好了；老是这样就换个模型。")


def direct(text, progress=None):
    """主入口：返回加了表演记号的整篇文字。

    和"加标点"一样：停顿标记先挖掉，整篇按 CHUNK 切块并发发，
    拿回来按字数把标记放回去。
    """
    cfg = llm.load()
    if not llm.configured(cfg):
        raise RuntimeError("还没配大模型")
    text = text or ""
    if not punc_map.letters(text):
        return text

    # 挖掉停顿标记，记下位置
    hits = list(punc_map.PAUSE_RX.finditer(text))
    plain, marks, cnt, pos = [], [], 0, 0
    for m in hits:
        seg = text[pos:m.start()]
        plain.append(seg)
        cnt += len(punc_map.letters(seg))
        marks.append((cnt, m.group(0)))
        pos = m.end()
    plain.append(text[pos:])
    masked = "".join(plain)

    chunks = [c for c in _split_long(masked) if punc_map.letters(c)]
    if not chunks:
        return text
    total = len(chunks)
    outs = [None] * total
    if total == 1:
        if progress:
            progress(35, "大模型标注表演中…")
        outs[0] = _one(chunks[0], SYSTEM, cfg)
    else:
        done = [0]
        lock = threading.Lock()

        def work(k):
            try:
                outs[k] = _one(chunks[k], SYSTEM, cfg)
            except Exception:
                outs[k] = None
            finally:
                with lock:
                    done[0] += 1
                    if progress:
                        progress(5 + int(88 * done[0] / total),
                                 "大模型标注表演 %d/%d" % (done[0], total))

        with ThreadPoolExecutor(max_workers=LANES) as pool:
            list(pool.map(work, range(total)))
        for k in range(total):
            if outs[k] is None:
                time.sleep(1.0)
                outs[k] = _one(chunks[k], SYSTEM, cfg)
    if progress:
        progress(96, "整理记号")
    got = "".join(o for o in outs if o)
    # 记号要在标点前面、停顿标记前面都要让一下——统一放到"词前"
    return _unmask(got, marks)


# ---------------------------------------------------------------- 解析
def parse_segment(text):
    """解析一段文字里的记号。

    返回 (干净的文字, [重音词的字下标], 要不要气口, 情绪倍率)
    字下标是"这一段里第几个非空白字"，跟 prosody._count_chars 口径一致。

    记号必须紧挨着它标注的词（前面），否则切段时可能被切走。
    段尾如果悬着记号（用户手放的位置不对），这里会把它挪到段首——
    挪到段首至少不丢：情绪和气口在句首是说得通的。

    **第四个返回值是重音词的字符区间**（新加）：
    字下标只能告诉你"第几个字"，但要做词级重音还需要知道
    "这个词有**几个字**、覆盖哪一段"。
    老的重音处理是在一个字的位置上顶一个高斯脉冲，
    改不成"整个词抬起来"——因为不知道词在哪结束。
    这里把 (起字符下标, 止字符下标) 一起给出去，
    emphasis.py 才能按词给出一个"平台"而不是"针尖"。
    """
    body = text or ""
    accents, want_breath, emo_mult = [], False, 1.0
    spans = []
    out = []
    pending_heavy = False
    pending_breath = False
    pending_emo = 1.0
    count = 0          # 已经过了多少个非空白字
    i = 0
    n = len(body)
    while i < n:
        # 情绪标记要先试：{{情急}} 不匹配 MARK_RE（那个只认 {{重}}/{{气}}）
        em = EMO_RX.match(body, i)
        if em:
            pending_emo = EMOTIONS[em.group(1)][1]
            # match(body, i) 返回的 .end() 是**绝对**下标，不是相对长度
            i = em.end()
            continue
        m = MARK_RE.match(body, i)
        if m:
            if m.group(1) == "重":
                pending_heavy = True
            else:
                pending_breath = True
            i = m.end()
            continue
        ch = body[i]
        out.append(ch)
        if not ch.isspace():
            # 这个字前面挂着记号的话，现在生效
            if pending_heavy:
                accents.append(count)
                pending_heavy = False
            if pending_breath:
                want_breath = True
                pending_breath = False
            if pending_emo != 1.0:
                emo_mult = pending_emo
                pending_emo = 1.0
            count += 1
        i += 1
    # 段尾悬着的记号：挪到段首用掉，别白丢
    # （情绪、气口在句首是说得通的；重音没有字可标，只能丢）
    if pending_breath:
        want_breath = True
    if pending_emo != 1.0:
        emo_mult = pending_emo
    # 重音词的字符区间：先按标记位置找词，再回到干净正文里定位
    spans = _accent_spans(body, out_text="".join(out))
    return "".join(out), accents, want_breath, emo_mult, spans


def _accent_spans(marked, out_text=""):
    """找出每个 {{重}} 标记后面那个词，在**干净正文**里的字符区间。

    返回 [(起, 止), ...]，都是干净正文里的字符下标（左闭右开）。

    为什么要在干净正文里定位：
    prosody 和 emphasis 拿到的都是剥掉记号之后的正文，
    记号里的字（"重""气""情"）不是正文的字，
    直接在带记号的文本上算下标会全部错位。
    """
    out_text = out_text or ""
    if not marked or "{{" not in marked:
        return []
    spans = []
    body_pos = 0        # 当前字符在干净正文里的下标
    i = 0
    n = len(marked)
    pending = False
    while i < n:
        if marked.startswith("{{", i):
            j = marked.find("}}", i)
            if j < 0:
                i += 2
                continue
            if marked[i + 2:j].strip() == "重":
                pending = True
            # 标记整体跳过，不占正文位置
            i = j + 2
            continue
        if pending and not marked[i].isspace():
            a, b = emphasis.word_span(out_text, body_pos)
            if b > a:
                spans.append((a, b))
            pending = False
        body_pos += 1
        i += 1
    return spans


def has_marks(text):
    """这段文字里有没有表演记号（重音 / 气口 / 情绪都要算上）。

    情绪记号用的是另一条正则（EMO_RX），只看 MARK_RE 会漏掉——
    漏判的后果是"这段已经标过了"判断错，白标一遍。
    """
    return bool(MARK_RE.search(text or "") or EMO_RX.search(text or ""))
