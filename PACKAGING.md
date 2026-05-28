# Windows 打包说明

本项目的 Qt 桌面入口是：

```powershell
python -m deerflow_skills.qt_app
```

推荐用 PyInstaller 打包成可复制的 Windows 文件夹。

## 1. 准备环境

建议使用 Python 3.10、3.11 或 3.12 打包。当前项目也能在 Python 3.14 下运行，但 PyInstaller 对新 Python 版本的兼容性可能滞后。

安装依赖：

```powershell
python -m pip install -r requirements.txt
python -m pip install PySide6 pyinstaller
```

如果项目以源码方式运行，还可以安装为可编辑包：

```powershell
python -m pip install -e .
```

## 2. 执行打包

双击或在终端运行：

```powershell
.\build_exe.bat
```

成功后会生成：

```text
dist\DeerFlowQt\DeerFlowQt.exe
```

## 3. 发给另一台电脑

不要只复制 `DeerFlowQt.exe` 单个文件。请复制整个目录：

```text
dist\DeerFlowQt\
```

另一台 Windows 电脑直接双击：

```text
DeerFlowQt.exe
```

## 4. 仍然需要额外配置的内容

- 如果要使用 LLM/API 能力，程序启动时会在未检测到 API Key 时弹出配置窗口；Key 会保存到 exe 同目录的 `.env`。也可以提前把 `.env` 放在 `DeerFlowQt.exe` 旁边。
- `Agent` 页会使用已配置的 API Key 理解自然语言、拆分步骤，并把上一步的输出文件自动传给下一步。
- 如果要运行 MATLAB 仿真，另一台电脑也需要安装 MATLAB，并在界面里填写正确的 MATLAB 路径。
- 生成的报告、上传文件、仿真输出不会内置在 exe 里，需要用户运行时重新选择或生成。

## 5. 常见问题

如果 exe 打不开，先用源码调试脚本确认功能：

```powershell
.\start_qt_debug.bat
```

如果 PyInstaller 在 Python 3.14 下失败，安装 Python 3.11 或 3.12，重新安装依赖后再运行 `build_exe.bat`。
