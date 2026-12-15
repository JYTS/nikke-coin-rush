# 固定 RUSH 金币配对检验

`rush-routes` 在同一合成场景和种子下分别运行原策略、只评估和主动预测。三组均使用 `PerceptionTracker` 与 `BotPolicy`。原策略使用默认设置，只评估调用 `enable_rush_planning(active=False)`，主动预测调用 `enable_rush_planning(active=True)` 并使用默认的 `coins` 策略。入口独立于跨崖灯路策略，使用项目默认的策略和视觉配置。

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python -m coinrush rush-routes
.venv\Scripts\python -m coinrush rush-routes --seed 42 --seed 73 --json
```

每个种子都会覆盖四个标准场景。省略 `--seed` 时使用 42、43、44、45。多个 `--seed` 保留首次出现的顺序，重复值只跑一次。

## 场景和配对条件

| 帧率 | 首灯中心初始相对距离 | 金币布局 | 观测 | 脱钩 |
| --- | ---: | --- | --- | --- |
| 30 FPS | 685 px | 常规 | 可见 | 固定上抛 |
| 40 FPS | 815 px | 常规 | 部分漏检 | 依高度上抛 |
| 30 FPS | 815 px | 含高处密块 | 部分漏检 | 固定上抛 |
| 40 FPS | 685 px | 含高处密块 | 可见 | 依高度上抛 |

所有坐标按 1280×720 定义。场景是无障碍、无崖、不自然掉血的平地。可玩窗口为 6.22 秒，从 5.63 秒开始观测段尾标记。每 20 列重复一次金币模板，列距 38.65 px。吊灯宽 146 px，纵向范围 252–325 px。金币碰撞框半径约 14 px。高处密块在第二和第五周期的前六列内额外覆盖三个高度。速度以 975 px/s 为中心按种子做 ±12 px/s 扰动。高度相关脱钩采用 3500 px/s² 重力和 262.5 px 的脚点顶高，其余物理沿用 `SimWorld`。

同一场景同一种子共用帧间隔、按帧预定的漏检条件和策略抖动起始状态。每帧间隔围绕目标帧率上下浮动 12%。部分漏检场景包含玩家漏检、灯整帧漏检、金币局部带状漏检，以及约 2.4 秒的一帧抓取中断。抓取中断释放按键并重置跟踪和策略。末尾提供正常平地观测以检查退出 RUSH 后的恢复。策略输入来自转成 `FramePerception` 的当前观测，接不到后续帧或模拟物理配置。

## 如何读结果

- 金币数是 `SimWorld` 在可玩窗口实际收集的金块数，每枚金块计两金币点。净变化以主动预测减原策略计算。改善和退化按同场景同种子的金币差判定。
- 首跳时间从可玩窗口起算，取实际触发世界跳跃的那一帧。空钩是模拟器已判定的失败钩爪。被取消或结束时仍未命中的钩爪记在 `other_uncaught_attempts`。接灯 ID 仅在世界实际挂住灯时记录。
- 只评估逐帧核对含理由的决策序列、策略随机状态与模拟结果，同时要求零已应用建议。一致性失败时以退出码 1 返回。
- JSON 按场景和种子给出三种操作摘要。`operation_changes` 每项依次为帧索引、SPACE 是否按下、状态和理由。每项持续到下一项所在帧之前。`frame_dt_s` 是各帧推进物理世界的时长，过场和恢复帧记 0。另有首跳时间、实际跳跃和出钩帧、段尾首帧、无画面帧和主动策略首个操作差异帧。`applied_plans` 仅记录策略标记已应用的建议，金币和接灯指标始终直接从物理世界读取。

结果只能说明当前合成场景下的配对差异。游戏中的拾取判定、识别误差及脱钩轨迹可能不同，合成结果不能用来预测实机金币数。

## 固定路线复核

对高手录像约 25.17–32.43、114.90–122.27、208.37–215.77 秒的三轮 RUSH 和七段历史入场片段做了只读回放。录像区间用于选取素材，策略逐帧使用画面识别结果进入相位。高手录像中的三轮分别有 5、11、6 帧出现金币带等待建议改变决策。七段入场片段没有应用建议。画面中的角色运动来自录像，无法从这些决策差异推算另一条路线的实收金币。

标准场景和下面四组留出场景各使用种子 42–49。64 组成对闭环里，只评估和关闭的操作、理由、随机流与模拟结果全部一致。当前主动路线在 53 组增加金币，11 组减少金币。标准场景共增加 427 枚金币，四组留出合计增加 451 枚。24 FPS 的近首灯场景有 6 组退化，说明平均收益掩盖了起始位置和采样条件的影响。

| 留出场景 | 首灯相距 | 币阵与观测 | 脱钩 | 主动比关闭多收金币 |
| --- | ---: | --- | --- | ---: |
| 24 FPS | 586 px | 常规、部分漏检 | 依高度上抛 | -62 |
| 36 FPS | 742 px | 高位密块、可见 | 固定上抛 | +206 |
| 48 FPS | 908 px | 常规、可见 | 依高度上抛 | +187 |
| 60 FPS | 1,010 px | 高位密块、部分漏检 | 固定上抛 | +120 |

在仓库根目录运行以下 PowerShell 命令。CLI 使用指定种子跑四个标准场景，Python 调用显式传入表中的留出场景。

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python -B -m coinrush rush-routes --seed 42 --seed 43 --seed 44 --seed 45 --seed 46 --seed 47 --seed 48 --seed 49

@'
from coinrush.sim.rush_routes import RushCase, evaluate_rush_routes

cases = (
    RushCase("offset-586-24", 24, 586, False, True, "height"),
    RushCase("offset-742-36", 36, 742, True, False, "fixed"),
    RushCase("offset-908-48", 48, 908, False, False, "height"),
    RushCase("offset-1010-60", 60, 1010, True, True, "fixed"),
)
report = evaluate_rush_routes(range(42, 50), cases=cases)
for group in report["groups"]:
    gold = {mode: total["gold"] for mode, total in group["totals"].items()}
    print(group["case"]["name"], gold, f"净变化 {group['delta_gold']:+d}",
          f"退化种子 {group['regressed_seeds']}")
print("观察模式一致", report["shadow_pass"])
raise SystemExit(0 if report["shadow_pass"] else 1)
'@ | .venv\Scripts\python -B -X utf8 -
```

临时候选与现有主动路线在四个标准场景和种子 42–49 上逐组配对，每项对照共 32 组。基于确认相位、按单点预测推迟一帧的候选合计少收 44 枚金币。在字母币带统一推迟已有跳跃的候选合计少收 207 枚。即时和一帧延迟均需预测有增益的候选没有改变操作。缩窄低位币带判定和扩大落地前出爪复核也未取得稳定增量。本次复核保留现有 RUSH 决策。
