# -*- coding: utf-8 -*-
"""修正 GPT-SoVITS 整合包里写死的旧路径。

整合包的 runtime\\Lib\\site-packages\\users.pth 里记着打包者自己电脑上的目录
（例如引擎的安装目录）。Python 启动时会把这个
文件里的每一行当成“模块搜索目录”，所以：

  * 客户的电脑上如果正好也有那个目录（有人把安装包放在同一个位置解压过），
    程序就会从旧的副本里加载模块 —— 我们改好的东西全都用不上，
    包括那个默认抢用显卡、导致训练报错的多音字模型；
  * 那个目录不存在时，每次启动 Python 都要为这几条路径白等一会儿。

这个模块是纯标准库、没有任何副作用，可以被主程序和 guigui_gsv.py 共用
（用 importlib 按文件路径加载，避免把引擎目录塞进 sys.path）。
"""
import os
import shutil


def pth_path(gsv_root):
    return os.path.join(gsv_root, "runtime", "Lib", "site-packages", "users.pth")


def _inside(path, root):
    try:
        q = os.path.realpath(path)
    except Exception:
        q = path
    if not os.path.isdir(q):
        return False
    q, r = q.lower(), os.path.realpath(root).lower()
    return q == r or q.startswith(r + os.sep)


def fix_search_path(gsv_root):
    """把 users.pth 里指向别人电脑的路径按相对位置换成本机包里的目录。

    改动前留一份 .bak；已经是本机的、或者结构对不上的，都不动。
    返回改动的路径条数（0 表示没改）。
    """
    f = pth_path(gsv_root)
    if not os.path.exists(f):
        return 0
    try:
        with open(f, encoding="utf-8", errors="replace") as fh:
            lines = [x.strip() for x in fh.read().splitlines() if x.strip()]
    except Exception:
        return 0
    if not lines:
        return 0
    # 第一行是整包根目录，其余都是它下面的子目录，靠这个判断“是不是别的机器上的包”
    base = lines[0].replace("\\", "/").rstrip("/")
    if not base or _inside(base, gsv_root):
        return 0
    fixed = [gsv_root]
    for p in lines[1:]:
        q = p.replace("\\", "/")
        rel = q[len(base):].lstrip("/") if q.lower().startswith(base.lower()) else ""
        parts = [x for x in rel.split("/") if x]
        t = os.path.join(gsv_root, *parts) if parts else ""
        fixed.append(t if (t and os.path.isdir(t)) else p)
    try:
        if not os.path.exists(f + ".bak"):
            shutil.copy2(f, f + ".bak")
        # 注意：.pth 不能带 BOM，否则 Python 读第一行会多出几个字节，那条路径就失效了
        with open(f, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(fixed) + "\n")
    except Exception:
        return 0
    return len(fixed)
