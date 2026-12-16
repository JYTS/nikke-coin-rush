# nikke-coin-rush

NIKKE 小游戏《MADE IN RUSH》自动化与数据采集工具（Windows PC 客户端）。

**项目结项结论为失败，已停止开发与维护。** 原型可以运行，但未能在预算内证明可以稳定地零受伤、零坠崖跑到自然耗血结束。最后的运行版本为 [#85](https://github.com/JYTS/nikke-coin-rush/pull/85)（2026-12-16）。

- [项目复盘](docs/PROJECT_RETROSPECTIVE.md)
- [人机协作指南](docs/AI_COLLABORATION_PLAYBOOK.md)，可独立复制到其他项目使用。

以下运行和安全说明保留为历史参考。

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

## Windows 图形界面

在仓库根目录双击 `launch-gui.cmd`，或运行 `.venv\Scripts\python run.py gui`。启动器使用本仓库的 `.venv`，以当前权限启动。游戏若以管理员权限运行，请从已打开的管理员终端运行 GUI 命令。权限不匹配或无法确认时，GUI 保留历史浏览，禁用跑局。独立工作树可以直接用现有虚拟环境的 Python 执行工作树内的 `run.py gui`。

- **跑局控制**显示游戏客户区的实际像素大小、前台和权限状态。视觉识别统一使用 1280 × 720 坐标。选好局数和是否保存局报后点击开始，默认一局。自动模式可选 1～20 局，手动模式可选 1 或 2 局。手动模式需切回游戏按 F8 启用，选择两局时需在游戏中手动重开第二局。自动模式需切回《MADE IN RUSH》结算页，沿用下述开局保护。F8 暂停或继续，F9 停止，实际热键以配置为准，只有开始跑局后才监听。关闭窗口会请求停止并等待后台清理。
- **接灯模式**在开跑前选择“原策略”“仅评估”或“动态接灯（实验）”。默认“仅评估”，记录断崖和连续激光的接灯路线建议，按原策略操作。动态模式可根据证据调整起跳和出钩时机。按 F9（或配置的停止键）结束本次运行，再选“原策略”即可恢复。界面选择仅用于本次启动。
- **RUSH预测**可独立选择“关闭”“仅评估”或“RUSH预测实验”。默认仅评估，开启保存局报时记录预测建议。实验模式会在稳定 RUSH 中调整起跳时机，关闭保存也可运行。运行中锁定，停止后可为下次跑局切换。
- **历史记录**读取配置中的录制目录，展示可信最高分、最近 12 个可信成绩和可滚动浏览的全部局报。完整局和一致性判定沿用 `run-report`。开局推定与待复核局有单独标记。逐局详情显示吊灯观察、接灯路线建议与实际干预，并保留提前松手计数。点击“重识别结算图”可在后台只读重算已有结算图，并在逐局详情显示成绩来源。每张图处理结束后检查是否取消，退出时可能稍等。
- 如果独立工作树没有局报，可用 `run.py --config <配置路径> gui` 加载配置副本，在 `[recording].dir` 填写现有录制目录的绝对路径。仅浏览历史时打开 GUI 后切到历史页即可。点击开始且启用“保存局报”时，跑局会写入该配置目录。

## 管理员权限说明

如果 NIKKE 客户端以管理员权限运行，脚本也必须使用**以管理员身份运行的终端**启动；否则 Windows UIPI 会拦截模拟按键和全局热键，导致按键无效或录制不到输入事件。

### 从结算页自动开局

在已打开的管理员 PowerShell 中，从仓库根目录执行下面的一行。游戏需已打开。执行后切回《MADE IN RUSH》的结算页。

```powershell
.venv\Scripts\python run.py run --auto-start
```

默认跑一局，加 `--max-runs 2` 可预设两局。脚本只在游戏处于前台并识别到可重开的结算页时点击，每局只点击一次。点击后通过倒计时和实际游玩画面确认开局，漏看倒计时时也可用连续的近满血落地画面确认。默认 `F8` 暂停或继续，`F9` 急停。局中按 F8 暂停或失焦后，可以恢复当前局，该局结算后即结束批次。运行顺利时，脚本在达到预设局数后结束批次。开发期间，每版实机成绩验证安排 1～2 局，并先用历史记录做独立回放。

自动启动全天可用。等待结算页、开局确认或恢复各最多 90 秒，暂停期间等待计时照常。每局从点击起最多 300 秒，达到上限后释放按键并退出。普通 `run` 仍通过 `F8` 启动。

## 离线回归

在待验证的工作树根目录运行。独立工作树可将 `$py` 指向已有虚拟环境的 Python。pytest 会按项目配置加载当前工作树的 `src`，`run.py` 也从本工作树加载源码。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'pytest failed' }

# 固定种子 0～39 的标准生存对照
foreach ($simArgs in @(
    ,@('--fps', '40', '--no-jitter')
    ,@('--fps', '40', '--no-jitter', '--noisy')
    ,@('--fps', '30', '--noisy')
    ,@('--fps', '40', '--noisy')
)) {
    & $py run.py sim-eval --episodes 40 --seed 0 @simArgs
    if ($LASTEXITCODE -ne 0) { throw 'survival simulation failed' }
}

# 可复跑的留出组，种子 73000～73039，带噪声和默认策略抖动
foreach ($fps in 30, 40, 16.5) {
    & $py run.py sim-eval --scoring --episodes 40 --seed 73000 --fps $fps --noisy
    if ($LASTEXITCODE -ne 0) { throw 'scoring simulation failed' }
}
```

单测使用合成帧、Fake 后端与临时目录。对照仿真时固定种子、帧率、噪声和策略抖动设置。标准生存组记录 HP 耗尽、到达时限、坠崖、致命碰撞与平均存活时长。两种仿真都按全部仿真局统计整局无伤达标率，达标须在同一局自然耗血结束且受击为零。无伤到时限另列局数。收益组另记估算分数的均值、中位数和拾取统计。仿真命令成功退出表示计算完成，新旧策略的变化需要按同组指标比较。

### 可选的历史录制回归

已有历史录制时，可以独立运行以下只读命令。示例以 2026 年 12 月 14 日的固定批次为准，复核时可按已有数据调整截止日期和局数。

```powershell
& $py run.py fault-eval --no-jitter --through 20261214-024255
& $py run.py run-report --first 68 --recheck-ocr --review
& $py run.py run-report --last 10 --timing --pickups
& $py run.py run-report --last 10 --lamps
```

- `fault-eval --through` 从配置的录制目录筛选跑局，包含截止时刻。复跑时核对有效样本、有效帧、缺失或损坏数据、故障计数和终局输入。命令遇到回归失败、空样本或全部不可用时返回非零。
- 空钩诊断按录制事件去重，根据持爪时长定位原出爪。事件与尾段轨迹重合时优先对照尾段，比较范围为原出爪前后各一个记录持爪区间。报告汇总同帧、提前、延后、窗口内未复现及证据不足，默认列出最近 8 条，使用 `run.py --verbose fault-eval` 展开全部。缺帧、时间戳异常、原轨迹不完整或无法定位时显示证据不足。只有跑局计数的空钩单列。回放使用固定画面，输出只用于核对出爪时机。
- `run-report --recheck-ocr` 只读重识别已有结算图。`--review` 列出待复核项，`--first` 和 `--last` 分别选择最早和最近的批次。
- `run-report` 的整局无伤达标率以有开局证据的完整局为分母。同局自然耗血结束且有零受击记录才计达标。死因未知或受击记录无效、缺失的局计入局内证据不足，其他未纳入分母的局单列。JSON 使用 `observed_starts_count` 作为分母。
- `--timing` 报告逐局帧耗时 P50/P95、有效 FPS 和慢帧。`--pickups` 显示拾取证据、逐轮 RUSH 收益和中断记录。旧录制缺少观测时按未知处理。
- 保存局报或终局片段时，默认采样整局吊灯遭遇。配置 `[bot].save_lamp_evidence = false` 可单独关闭，`--no-save-runs` 也会关闭。默认库为 `build/lamp-layouts.json`，缺失或损坏时继续采样，预测记为未知。
- 命令行跑局通过 `[bot].lamp_planning` 选择原策略 `off`、仅评估 `shadow`（默认）或动态接灯 `active`，无效值回退到 `off`。按 F9 停止后，设为 `off` 再运行即可恢复原策略。关闭保存或吊灯证据时，`shadow` 使用原策略并跳过模板库。显式选用 `active` 时，关闭保存仍可动态接灯，局报省略接灯明细。
- 命令行跑局通过 `[bot].rush_planning` 独立设置 RUSH 预测。支持 `off`、`shadow`（默认）和 `active`，无效值回退到 `off`。
- `--lamps` 同时显示每局 RUSH 预测模式、起跳和等待建议、实际起跳及实验干预。实际起跳以成功发送的 SPACE 按下为准，评估中的连续等待按段计数。旧局显示记录未知。加 `--json` 可查看起跳时间样本和中断记录。RUSH 金币点仍在 `--pickups` 中查看。
- `--lamps` 按局列出断崖与激光遭遇、多灯预测核对、确认通过及未确认次数。接灯路线的起跳、出钩和等待建议同时按帧和连续同动作同路线的段数统计。实际干预只统计策略改变后成功发送的起跳或出钩按键，以及连续主动等待的段数。局报同时列出规划帧中沿用原策略成功发送的按键，以及失焦、暂停或输入失败等拦截原因。出钩发送与图像确认通过分别记录。提前松手仍按每次持爪去重，并单独统计成功发送次数。旧局缺少路线记录时显示未知。加 `--json` 可查看典型动作的路线、目标、滚速证据、以当前帧为起点的建议窗口（毫秒）和原因。
- 若录制位于另一目录，给 `run-report` 添加 `--recordings-dir`。给 `fault-eval` 使用 `run.py --config <配置路径> fault-eval ...`，将配置副本的 `[recording].dir` 指向录制目录。录制数据可以留在原处。

历史基线及实机快照见[项目进度快照](docs/PROJECT_PROGRESS.md)。专题说明见[拾取路线](docs/SCORE_ROUTING.md)、[道具和 RUSH 观测](docs/PICKUP_EVIDENCE.md)、[急坠测速与抓灯](docs/FALL_SPEED_WINDOW.md)及[计分仿真模型](src/coinrush/sim/SCORING.md)。

## 录制说明（人工游玩采样）

- 启动 `record` 前请确认游戏处于**窗口化或无边框窗口模式**（独占全屏可能导致截图黑屏）。
- 游玩时可使用 **SPACE 键**或**鼠标左键**跳跃/发射绳索，脚本会同时记录两者的按下与松开时间。
- 默认热键：`F8` 开始/停止当前局录制，`F9` 退出程序（可在 `config.toml` 中修改）。
