"""本地引擎文件检查，不读取用户录音。"""
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[2] / "engines"
checks = {
    "GPT-SoVITS": ["runtime/python.exe", "GPT_SoVITS"],
    "index-tts": [".venv/Scripts/python.exe", "indextts/infer_v2_5.py", "checkpoints/config.yaml"],
    "seed-vc": [".venv/Scripts/python.exe", "seed_vc_wrapper.py", "configs/v2/vc_wrapper.yaml"],
    "cleanvoice": ["MossFormer2_SE_48K.pt"],
}
for engine, files in checks.items():
    missing = [name for name in files if not (root / engine / name).exists()]
    print(engine, "缺少 " + "、".join(missing) if missing else "入口文件已找到")
print("FFmpeg", "已找到" if (root / "GPT-SoVITS/runtime/ffmpeg.exe").exists() or shutil.which("ffmpeg") else "未找到")
print("这里只检查入口和部分配置。运行需要另外准备完整权重和依赖。")
