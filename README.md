# 龟龟 TTS

本地中文配音工作台。整理台词、调整发音和停顿、管理音色与合成任务，可按需安装语音引擎。仓库不附私人录音和模型权重。

**分类**　语音工具　·　公开源码　·　主分支 `main`

## 获取代码

在准备存放项目的目录打开 PowerShell。已安装 Git 就能克隆。只想读源码，可在仓库首页点 Code → Download ZIP。

```powershell
git clone https://github.com/yihaizhigui-eng/guigui-tts.git
cd guigui-tts
```

## 启动配音工作台

建议在 Windows 安装 Python 3.11、FFmpeg 和 Git。请先确认 `ffmpeg -version` 可用。以下命令启动空白工作台，无需先下载大型模型。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r app/requirements/hub.txt
.\.venv\Scripts\python.exe -m uvicorn --app-dir app main:app --host 127.0.0.1 --port 18860
```

打开 http://127.0.0.1:18860 。以后可直接双击 `启动开发版.cmd`。先在编辑区输入台词，试改多音字、标点与停顿。音色列表起初为空，请只添加自己有权使用的录音。试听、变声、训练和合成需要对应引擎、模型和算力，安装工作台不会自动下载这些内容。

## 准备引擎与模型

按 [语音引擎安装说明](语音引擎安装说明.md) 选择 GPT-SoVITS、IndexTTS 或 Seed-VC。各引擎使用独立 Python 环境。音色、录音、训练结果和导出文件只放在本机 `data`，不会随代码同步。需要辅助改写时可在设置页填写自己的模型地址、协议和模型名。未启用时可以直接编辑文本。

## 代码位置和测试

- `app/main.py` 管理接口、音色与工作进程，`app/static` 放页面和样式。
- `app/textnorm.py`、`app/emphasis.py` 和 `app/prosody.py` 负责文本规范、重音与节奏。修改规则先加一条能体现前后差异的短句。
- `app/workers` 与 `app/gsv` 对接语音引擎，`app/postfx.py` 处理音频，`app/cleanvoice` 用于可选的降噪。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe app/test_textnorm.py
.\.venv\Scripts\python.exe app/test_emphasis.py
.\.venv\Scripts\python.exe app/test_intonation.py
```

这些测试覆盖工作台和文本规则。使用新声学模型时，还需要在自己的设备上启用引擎，合成一句短文本并确认音频可播放。

## 怎么继续开发

可以先在 GitHub 上点 **Fork** 建立自己的副本，再将下方拉取命令中的账号换成你的账号。向原项目提交修改时，从自己的分支发起 Pull Request。

```powershell
git switch main
git pull --ff-only
git switch -c dev/my-change
```

改完后运行上面的测试，确认实际修改，再提交本次需要的文件。下面用修改说明书举例，改代码时把文件名换成对应的源码路径。

```powershell
git status --short
git add -- README.md
git diff --cached
git commit -m "补充中文开发步骤"
git push -u origin HEAD
```

`git pull --ff-only` 只会在能直接前进时更新。遇到本地修改或分支分叉先保留自己的工作，避免覆盖。从 ZIP 下载的文件没有 Git 历史，长期开发建议一开始使用 git clone。

[六项目入口与批量拉取](https://github.com/yihaizhigui-eng/shuying-desktop/tree/main/tools/workspace) · [参与开发](CONTRIBUTING.md) · [更新说明](更新说明.md) · [安全说明](SECURITY.md)

## 使用许可

本项目自有代码按 [MIT 许可证](LICENSE) 开放。降噪模块保留 [Apache 2.0 许可](app/cleanvoice/LICENSE) 与 [声明](app/cleanvoice/NOTICE)。外部引擎和模型各有自己的许可，使用前请阅读对应项目说明。
