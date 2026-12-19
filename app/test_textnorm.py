# -*- coding: utf-8 -*-
"""textnorm 的自测。跑法：python app/test_textnorm.py"""
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")

import textnorm

# (原文, 期望)
CASES = [
    # 整数
    ("3", "三"),
    ("0", "零"),
    ("10", "十"),
    ("1050", "一千零五十"),
    ("1200", "一千二百"),
    ("120", "一百二十"),
    ("2023", "二零二三"),
    # 小数
    ("0.5", "零点五"),
    ("3.5", "三点五"),
    ("37.8", "三十七点八"),
    # 千分位
    ("1,234,567", "一百二十三万四千五百六十七"),
    ("3,000", "三千"),
    # 负数
    ("-5度", "负五度"),
    # 单位
    ("120km/h", "一百二十公里每小时"),
    ("3公里", "三公里"),
    ("2.5吨", "二点五吨"),
    ("175cm", "一百七十五厘米"),
    ("500GB", "五百吉字节"),
    # 日期
    ("2023年5月17日", "二零二三年五月十七日"),
    ("1990-2000年", "一九九零到二零零零年"),
    # 百分比 / 序数
    ("37.8%", "百分之三十七点八"),
    ("第1名", "第一名"),
    ("第100名", "第一百名"),
    # 标记必须原样保留
    ("他{{重}}根本不想去", "他{{重}}根本不想去"),
    ("第一句。#!4000ms#第二句。", "第一句。#!4000ms#第二句。"),
    # 没有数字
    ("没有任何数字", "没有任何数字"),
    ("", ""),
]

# 这些必须**完全不变**
UNCHANGED = [
    "没有任何数字的句子",
    "他说：\"这句话不改。\"然后走了。",
    "　",
]


def main():
    bad = 0
    print("=== 归一化 ===")
    for src, want in CASES:
        got = textnorm.normalize(src)
        ok = (got == want)
        if not ok:
            bad += 1
        print("  %-4s %-28s -> %s" % ("OK" if ok else "FAIL", src, got))
        if not ok:
            print("       期望: %s" % want)

    print()
    print("=== 必须原样不变 ===")
    for src in UNCHANGED:
        got = textnorm.normalize(src)
        ok = (got == src)
        if not ok:
            bad += 1
        print("  %-4s %s" % ("OK" if ok else "FAIL", src))

    print()
    print("=== 归一化后不应残留阿拉伯数字 ===")
    for src, _ in CASES:
        got = textnorm.normalize(src)
        if re.search(r"\d", got):
            # 标记里的数字是允许的
            stripped = re.sub(r"#![^#]*#", "", got)
            if re.search(r"\d", stripped):
                bad += 1
                print("  FAIL %-28s -> %s（残留数字）" % (src, got))

    print()
    if bad:
        print("失败 %d 项" % bad)
        return 1
    print("全部通过（后端：%s）" % textnorm.backend())
    return 0


if __name__ == "__main__":
    sys.exit(main())
