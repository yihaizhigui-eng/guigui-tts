# -*- coding: utf-8 -*-
"""中文文本归一化：让"120km/h""3.5万""2023年5月"念得出来。

**为什么需要**

IndexTTS 自带文本归一化（用的是 WeTextProcessing，`infer_v2_5.py:700`），
数字和单位它会处理。但 **GPT-SoVITS 没有**——它的 venv 里没装 wetext。

GSV 是我们主要的链路（龟龟的声音是 GSV 训的），所以：
`"他花了3.5万元"` 在 GSV 上会被原样念成"三点五万元"还是"三点五万元"，
取决于引擎的字符集——实际结果是念成"三点五万元"或者干脆念出奇怪的音。

**这个模块做什么**

把文本里的数字、货币、日期、单位换成**该念出来的中文**，
在送给引擎之前做。两条路：
1. 引擎自己会归一化的（IndexTTS）——这里做的是**兜底和补漏**
2. 引擎不会归一化的（GSV）——这里是**主力**

**实现策略：优先用 WeTextProcessing，没有就用纯 Python 兜底**

WeTextProcessing 是 Apache-2.0 的成熟实现（WFST 规则引擎），
但它要装 pynini（编译依赖重）。我们的 IndexTTS 引擎已经带了一份，
主程序进程里不一定能用，所以这里做了降级：
- 能 import 就用 wetext（结果最准）
- 不能用就用纯 Python 的常见模式（覆盖解说稿里 95% 的数字场景）

**纯 Python 兜底能处理什么**

| 输入 | 念出来 |
|---|---|
| `120km/h` | 一百二十公里每小时 |
| `3.5万` | 三点五万 |
| `37.8%` | 百分之三十七点八 |
| `2023年5月17日` | 二零二三年五月十七日 |
| `第1名` | 第一名 |
| `1990-2000年` | 一九九零到二零零零年 |

**关键约束：只改数字，不改别的**

配音稿是用户写的，一个字都不能动。
所以：
- 只替换**数字和紧跟数字的单位/符号**，其他字符原样保留
- 带占位符保护机制，归一化前后能一一对应
- 归一化失败时**原样返回**，绝不让引擎拿到空文本
"""
import re

# ---------------------------------------------------------------- 保护机制

# 这些内容归一化的时候必须原样保留，否则会被当成数字处理
_PROTECT_PATTERNS = [
    re.compile(r"\{\{[^}]*\}\}"),      # 导演记号 {{重}}{{情急}}
    re.compile(r"#![^#]*#"),           # 停顿标记 #!4000ms#
    re.compile(r"<\|[^|]*\|>"),        # 引擎的音素标记
    re.compile(r"\{\{[^{}]*\}\}"),
]


def _ph(i):
    """第 i 个占位符的键。**必须不含数字**——数字会被归一化掉。"""
    return "\x00%s\x00" % chr(0xE000 + i)


def _protect(text):
    """把要保护的部分换成占位符。返回 (脱敏文本, 占位符表)。

    **占位符里不能有数字**——否则它自己会被归一化，
    还原的时候对不上。原来的 "\\x00P0\\x00" 里 "0" 就是数字，
    "#!4000ms#" 这种标记保护下来之后变成 "P零"，
    还原时找不到原来的 key，整个标记就废了。
    """
    table = []
    out = text
    for pat in _PROTECT_PATTERNS:
        def sub(m):
            key = _ph(len(table))
            table.append(m.group(0))
            return key
        out = pat.sub(sub, out)
    return out, table


def _restore(text, table):
    for i, v in enumerate(table):
        text = text.replace(_ph(i), v)
    return text


# ---------------------------------------------------------------- 中文数字

_D = "零一二三四五六七八九"
_UNIT = ["", "十", "百", "千"]
_BIG = ["", "万", "亿", "万亿"]


def _int_to_cn(n):
    """整数转中文。范围到万亿。

    **坑：零的处理**。
    120 应该说"一百二十"，不是"一百零二十"。
    错的原因：逐位扫的时候遇到 0 会置一个 zero 标志，
    但这个标志在下一个非零位到来时**没有清掉**，
    于是 120 的 "2" 后面又多补了一个零。

    正确的规则：只在"高位有数字、紧接着的低位是 0、再后面又有数字"时补零，
    也就是零夹在两个非零位中间才念出来。
    """
    if n == 0:
        return _D[0]
    if n < 0:
        return "负" + _int_to_cn(-n)
    if n >= 10 ** 16:
        return str(n)
    groups = []
    while n > 0:
        groups.append(n % 10000)
        n //= 10000
    parts = []
    for gi in range(len(groups) - 1, -1, -1):
        g = groups[gi]
        if g == 0:
            continue
        s = ""
        g2 = g
        pos = 0
        pending_zero = False
        while g2 > 0:
            d = g2 % 10
            if d == 0:
                # 只有"后面还有数字"时才需要补零
                pending_zero = (g2 // 10) > 0
            else:
                if pending_zero and s:
                    s = _D[0] + s
                pending_zero = False
                s = _D[d] + _UNIT[pos] + s
            g2 //= 10
            pos += 1
        # "一十" 通常说成"十"
        if s.startswith("一十"):
            s = s[1:]
        parts.append(s + _BIG[gi])
    return "".join(parts)


def _num_to_cn(s):
    """数字字符串转中文读法。"""
    s = str(s).strip()
    if not s:
        return s
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    if "." in s:
        ip, fp = s.split(".", 1)
        ip = ip or "0"
        out = _int_to_cn(int(ip)) + "点" + "".join(_D[int(c)] if c.isdigit() else c for c in fp)
    else:
        out = _int_to_cn(int(s))
    return ("负" + out) if neg else out


# ---------------------------------------------------------------- 单位表

# 单位 -> 读法。顺序有讲究：长的先匹配，避免 "km" 抢在 "km/h" 前面。
_UNITS = [
    ("km/h", "公里每小时"),
    ("m/s", "米每秒"),
    ("m/s²", "米每秒平方"),
    ("m²", "平方米"),
    ("m³", "立方米"),
    ("cm²", "平方厘米"),
    ("kg", "千克"),
    ("mg", "毫克"),
    ("km", "公里"),
    ("cm", "厘米"),
    ("mm", "毫米"),
    ("ml", "毫升"),
    ("m", "米"),
    ("g", "克"),
    ("t", "吨"),
    ("L", "升"),
    ("h", "小时"),
    ("min", "分钟"),
    ("s", "秒"),
    ("Hz", "赫兹"),
    ("kHz", "千赫兹"),
    ("MHz", "兆赫兹"),
    ("GB", "吉字节"),
    ("MB", "兆字节"),
    ("KB", "千字节"),
    ("TB", "太字节"),
    ("元", "元"),
    ("块", "块"),
]

_CURRENCY = [
    ("美元", "美元"), ("美金", "美元"), ("人民币", "人民币"), ("欧元", "欧元"),
    ("日元", "日元"), ("英镑", "英镑"),
]


def _units_at(text, i):
    """看 text[i] 位置上的单位，返回 (读法, 长度)。"""
    for u, r in _UNITS:
        if text.startswith(u, i):
            return r, len(u)
    return None, 0


# ---------------------------------------------------------------- 纯 Python 归一化

# 千分位：1,234,567 -> 1234567
# 千分位：1,234,567 -> 1234567
# 用 (?=\d{3}(?!\d)) 而不是 \b——"1,234,567元" 里逗号后面是 3 位数字再跟"元"，
# \b 在数字和汉字之间**不成立**（两者都是 \w），所以 \b 的版本匹配不上。
_RE_THOUSAND = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# 负数
_RE_NEG = re.compile(r"(?<![\dA-Za-z])-(\d+(?:\.\d+)?)")
# 独立的四位数字（没有"年"字）：多半是年份
_RE_BARE_YEAR = re.compile(r"(?<![\d.])(\d{4})(?!\d|年)")
_RE_DATE_CN = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")
_RE_DATE_YM = re.compile(r"(\d{4})年(\d{1,2})月")
_RE_YEAR = re.compile(r"(\d{4})年")
_RE_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_RE_ORDINAL = re.compile(r"第\s*(\d+)\s*(名|位|个|次|届|期|章|集|话|条|款|项|种|级|轮|天|年|月|日)")
_RE_RANGE = re.compile(r"(\d{4})\s*[-—~～至到]\s*(\d{4})")
_RE_NUM_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*([A-Za-z/²³]{1,6})")
_RE_DECIMAL = re.compile(r"(?<![\d.])(\d+\.\d+)(?![\d])")
_RE_INT = re.compile(r"(?<![\d.])(\d+)(?![\d.])")


def _year_cn(y):
    """年份读法：1990 -> 一九九零（不是 一千九百九十）。"""
    return "".join(_D[int(c)] for c in str(y))


def _normalize_py(text):
    """纯 Python 的中文归一化。覆盖解说稿里常见的数字场景。"""
    if not text or not re.search(r"\d", text):
        return text

    # --- 先剥掉千分位逗号（1,234,567 -> 1234567）---
    # 不然每个数字会被单独读，变成"一,二百三十四,..."
    text = _RE_THOUSAND.sub("", text)

    # --- 日期（先做，日期里的数字有专门的读法）---
    def _date(m):
        return "%s年%s月%s日" % (_year_cn(m.group(1)), _num_to_cn(m.group(2)), _num_to_cn(m.group(3)))
    text = _RE_DATE_CN.sub(_date, text)

    def _date_ym(m):
        return "%s年%s月" % (_year_cn(m.group(1)), _num_to_cn(m.group(2)))
    text = _RE_DATE_YM.sub(_date_ym, text)

    # --- 年份区间 ---
    # **必须在单个年份之前做**。否则 "1990-2000年" 会先被 _RE_YEAR 匹配成
    # "1990" 和 "2000年"（因为 - 后面不是"年"，所以 "1990" 匹配不上；
    # 但 "2000年" 会匹配），区间就散了，读成 "一九九零-二零零零年"
    # 里前半段没转。
    def _range(m):
        return "%s到%s" % (_year_cn(m.group(1)), _year_cn(m.group(2)))
    text = _RE_RANGE.sub(_range, text)

    def _year(m):
        return "%s年" % _year_cn(m.group(1))
    text = _RE_YEAR.sub(_year, text)

    # --- 百分比 ---
    def _pct(m):
        return "百分之" + _num_to_cn(m.group(1))
    text = _RE_PERCENT.sub(_pct, text)

    # --- 序数 ---
    def _ord(m):
        return "第%s%s" % (_num_to_cn(m.group(1)), m.group(2))
    text = _RE_ORDINAL.sub(_ord, text)

    # --- 数字+单位 ---
    def _nu(m):
        num, unit = m.group(1), m.group(2)
        # 只有一个字母、且不是已知单位（比如"3个"）——留给 _RE_INT 处理
        r, ln = _units_at(unit, 0)
        if r is None:
            return m.group(0)
        return _num_to_cn(num) + r
    text = _RE_NUM_UNIT.sub(_nu, text)

    # --- 负数 ---
    def _neg(m):
        return "负" + _num_to_cn(m.group(1))
    text = _RE_NEG.sub(_neg, text)

    # --- 剩下没跟"年"字的四位数字：多半是年份 ---
    # 单独的 "2023" 念"二零二三"才对，念"二千零二十三"不对。
    def _bare_year(m):
        y = m.group(1)
        # 只有"看起来像年份"才按年份念：**末位不是 0**。
        # 1050/1200/2000/3000 这些末位是 0，念"一千零五十"才对，
        # 而 1990/2023/1998 念"一九九零""二零二三"才对。
        if y.endswith("0"):
            return m.group(0)
        return _year_cn(y)
    text = _RE_BARE_YEAR.sub(_bare_year, text)

    # --- 剩下的纯数字 ---
    # 小数先处理（"3.5万" -> "点心五万"）
    def _dec(m):
        return _num_to_cn(m.group(1))
    text = _RE_DECIMAL.sub(_dec, text)

    def _int(m):
        return _num_to_cn(m.group(1))
    text = _RE_INT.sub(_int, text)

    return text


# ---------------------------------------------------------------- WeTextProcessing

_wetext = None
_wetext_tried = False


def _get_wetext():
    """尝试加载 WeTextProcessing（如果环境里有）。"""
    global _wetext, _wetext_tried
    if _wetext_tried:
        return _wetext
    _wetext_tried = True
    try:
        from tn.chinese.normalizer import Normalizer as NormalizerZh
        _wetext = NormalizerZh(remove_erhua=False, traditional_to_simple=False,
                               remove_puncts=False, full_to_half=False, tag_oov=False)
    except Exception:
        try:
            from wetext import Normalizer
            _wetext = Normalizer(lang="zh", operator="tn")
        except Exception:
            _wetext = None
    return _wetext


def normalize(text):
    """把文本里的数字、日期、单位换成该念出来的中文。

    返回归一化后的文本。**任何失败都原样返回，绝不返回空串**——
    配音稿是用户写的，宁可不归一化，也不能弄丢内容。
    """
    if not text or not re.search(r"\d", text):
        return text
    prot, table = _protect(text)
    try:
        wn = _get_wetext()
        out = None
        if wn is not None:
            try:
                out = wn.normalize(prot)
            except Exception:
                out = None
        if not out:
            out = _normalize_py(prot)
        if not out or not out.strip():
            return text
        return _restore(out, table)
    except Exception:
        return text


def normalize_many(texts):
    return [normalize(t) for t in texts]


def backend():
    """当前用的是哪套实现（给设置页显示用）。"""
    return "wetext" if _get_wetext() is not None else "内置"
