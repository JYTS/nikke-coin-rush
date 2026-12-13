# nikke-coin-rush

NIKKE 小游戏《MADE IN RUSH》自动化与数据采集工具（Windows PC 客户端）。

> **风险提示**：在游戏中使用自动化脚本可能违反用户协议并存在封号风险，请自行评估并承担相应风险。

## 环境搭建

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## 运行命令

可以通过根目录的 `run.py` 直接运行（无需额外设置 `PYTHONPATH`）：

```powershell
.venv\Scripts\python run.py --help
.venv\Scripts\python run.py probe
.venv\Scripts\python run.py input-test
.venv\Scripts\python run.py record
.venv\Scripts\python run.py replay recordings\20261212-163000 --vision
.venv\Scripts\python run.py vision-eval recordings\20261212-170108
.venv\Scripts\python run.py bot-eval recordings\20261212-170108
.venv\Scripts\python run.py run
```

也可以设置 `PYTHONPATH` 后以模块方式运行：

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python -m coinrush --help
```

## 管理员权限说明

如果 NIKKE 客户端以管理员权限运行，脚本也必须使用**以管理员身份运行的终端**启动；否则 Windows UIPI 会拦截模拟按键和全局热键，导致按键无效或录制不到输入事件。

### 从结算页自动开局

在已打开的管理员 PowerShell 中，从仓库根目录执行下面的一行。游戏需已打开。执行后切回《MADE IN RUSH》的结算页。

```powershell
.venv\Scripts\python run.py run --auto-start
```

默认跑一局，加 `--max-runs 2` 可预设两局。脚本只在游戏处于前台并识别到可重开的结算页时点击，每局只点击一次。点击后通过倒计时和实际游玩画面确认开局，漏看倒计时时也可用连续的近满血落地画面确认。默认 `F8` 暂停或继续，`F9` 急停。局中暂停或失焦后可继续当前局，结算后结束批次。

自动启动的开局窗口为北京时间 00:00 至 03:55。等待结算页、开局确认或恢复各最多 90 秒，暂停期间等待计时照常。每局从点击起最多 5 分钟，到当天 04:00 松键退出。普通 `run` 仍通过 `F8` 启动。

## 录制说明（人工游玩采样）

- 启动 `record` 前请确认游戏处于**窗口化或无边框窗口模式**（独占全屏可能导致截图黑屏）。
- 游玩时可使用 **SPACE 键**或**鼠标左键**跳跃/发射绳索，脚本会同时记录两者的按下与松开时间。
- 默认热键：`F8` 开始/停止当前局录制，`F9` 退出程序（可在 `config.toml` 中修改）。
