# 生存约束下的拾取路线

普通段确认落地后，在前方没有可见吊灯时，用画面标定的地面高度、当前滚动速度和跳跃抛物线估计拾取窗口。角色框因遮挡或姿势缩短时，半空道具仍按实际地面高度计算。前方出现吊灯时沿用原来的起跳判断，避免因修正脚底读数而新增可能触发空中出爪的跳跃。落地确认、跳跃冷却和下一次障碍或悬崖起跳所需的提前量一起决定净空范围。净空充足时，蓝图和巧克力可以在落地 0.08 秒后起跳，护盾、磁铁和金币路线等待 0.22 秒。贴地已经能拾到的道具无需起跳。金币路线扣除起跳会漏掉的地面币，按结算的金 50 分、银 5 分估值。

普通跳挑选道具时，`pickup_min_px` 是道具中心相对角色的最小前向距离，`pickup_max_px` 是最大距离的基值，超过默认滚动速度时按原有速度补偿扩大。`pickup_max_cy` 是道具中心的纵坐标上限。通过这些范围后，仍须同时满足跳跃轨迹可达、跑步拾不到和前方净空。

### 平地脚底偏差复核

- 同一平地并排放置一枚金币和一个道具。对角色落地读数注入 40 px 上偏，组合 30/36/40 FPS 与 0/1 帧输入延迟。每组均跑 24 米。6 组蓝图和 6 组巧克力中，旧估计均漏取金币和道具，地面标定估计每组均用一次普通跳拾到两者。6 组巧克力均有有效回血，所有对照均无碰撞或出爪。
- 拱形币带按手动录像的币距和高度布置。用 560/740/860 px/s、30/36/40 FPS、0/1 帧输入延迟和两种脚底读数，组成 36 组等距对照，共 1,104 米。蓝图从 4 枚增至 6 枚，金币从 166 枚降至 164 枚，银币从 93 枚增至 94 枚，均无碰撞或出爪。拱形币带的联合拾取时机仍待改善。
- 扩大道具范围并放开吊灯金币限制的候选在同一拱形场景拿到 36 枚蓝图、120 枚金币。30 FPS 收益仿真的固定组和留出组各跑 40 局，坠崖从 10 和 12 局增至 11 和 14 局。默认策略只采用地面标定修正。相同收益仿真的 30/40 FPS 固定组和留出组中，坠崖、伤害、估算分及拾取总数均与修正前相同。
- 整局达标要求自然耗血结束且受伤次数为零，超时不计。对照组和修正版各跑 240 局标准仿真、160 局收益仿真，达标均为 0 局。两版标准仿真均坠崖 72 局、受伤 183 次，收益仿真均坠崖 37 局、受伤 133 次。平地拾取的局部修正尚未达到整局目标。

### 平地联合拾取时机

- 原本会为金币起跳时，最多向前比较 160 ms。只有视野能覆盖预计落地和缓冲、前方净空充足且近期没有障碍读数时，才考虑等待巧克力或蓝图进入起跳位置。比较即时输入和延迟一帧两种情况，要求稍晚起跳都能拾到道具，且预计净币值与贴地币值都达到原跳时机的水平。
- 等待时保留选定的起跳时刻。逐帧复核原币值门槛、道具可达性和净空。到点时重新估算，若原期限内仍有能兼顾币值与道具的时机，继续等待。若没有这样的时机，按当帧可达性和避险要求恢复普通决策。50 FPS 的合成回归中，币框下移时有余量的分支补等两帧，拾到蓝图和两枚金币。配置距离已无余量时，按可达条件拾到蓝图及一枚金币。等待时出现激光会优先执行避险跳。
- 高手录像约 7.4–7.9 秒可见拱形币带下有兔子障碍，当前识别在起跳帧出现漏检。这个地形用于核对障碍短暂消失的负例。历史监测记录里的其他蓝图和巧克力漏捡缺少能同时复核起跳位置、净空与道具通过的连续画面。
- 受控平地重建用 480/520/560/600/740/860 px/s、30/36/40 FPS、0/1 帧输入延迟和两种脚位读数组成 144 组成对闭环。蓝图、巧克力均从 10 次增至 30 次，金银币分别从 624、576 枚增至 652、584 枚。保留每个基线已收集物，两版各跳 144 次，均无受击和出爪。拾取增量由仿真碰撞确认。

RUSH 的新选择通过 `BotPolicy(experimental_rush_routing=True)` 供离线对照。它在有可达跳跃收益时比较短跳净收益与附近吊灯上方可见币带的机会。固定组在两档帧率下的均分均低于只改普通段的方案，留出组在 30 FPS 改善、40 FPS 回落。因此常规 RUSH 继续使用原路线。

## 固定场景对照

使用合成场景，巧克力位于玩家前方约 118 px，窄崖分别从 250 和 760 px 开始。使用种子 4、带噪声和默认策略抖动运行 30/40 FPS。

- 近崖两局中，旧策略均拾到巧克力，约 8 米处坠崖。新策略均在崖前避险，约 2,090 米自然耗血结束。
- 远崖两局中，两版均拾到巧克力，有效回血约为满血的 0.12%，并越过悬崖。这个对照中的道具在开局血量接近上限时出现。

## 标准生存仿真

每行 40 局。生存计自然耗血与到达仿真时限。基线为 `6d714226aa84920751f04ea9c0afa7f31e22c09f`。

| 种子 | FPS | 观测噪声 | 策略抖动 | 生存 基线 → 当前 | 坠崖 基线 → 当前 |
| --- | ---: | --- | --- | ---: | ---: |
| 0–39 | 40 | 关 | 关 | 38 → 38 | 2 → 2 |
| 0–39 | 40 | 开 | 关 | 31 → 31 | 9 → 9 |
| 0–39 | 30 | 开 | 默认 | 23 → 23 | 17 → 17 |
| 0–39 | 40 | 开 | 默认 | 29 → 29 | 10 → 10 |
| 27100–27139 | 30 | 开 | 默认 | 23 → 23 | 17 → 17 |
| 27100–27139 | 40 | 开 | 默认 | 23 → 23 | 17 → 17 |

## 收益仿真

每行 40 局，均带观测噪声及默认策略抖动。有效回血为跨局总量，以一条满血为单位。巧克力和蓝图次数是仿真确认的拾取，跨局总量也受跑局时长影响。

| 种子 | FPS | 估算总分中位数 基线 → 当前 | 估算总分均值 基线 → 当前 | 坠崖 基线 → 当前 | 巧克力 基线 → 当前 | 有效回血 基线 → 当前 | 蓝图 基线 → 当前 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–39 | 30 | 259,745 → 259,710 | 210,170 → 224,412 | 14 → 11 | 427 → 453 | 27.15 → 29.42 | 567 → 582 |
| 0–39 | 40 | 260,247.5 → 261,637.5 | 226,296 → 247,201 | 11 → 7 | 474 → 503 | 30.13 → 31.81 | 585 → 632 |
| 27100–27139 | 30 | 260,507.5 → 260,022.5 | 228,099 → 216,358 | 14 → 15 | 479 → 429 | 29.63 → 27.38 | 624 → 553 |
| 27100–27139 | 40 | 260,212.5 → 261,385 | 209,419 → 223,536 | 14 → 9 | 437 → 426 | 27.79 → 27.79 | 540 → 562 |

固定组基线仅关闭普通段道具和安全币跳跃时，30/40 FPS 坠崖分别为 12 和 4 局，估算均分为 222,300 和 251,829。对应的巧克力拾取为 447 和 499 次，蓝图为 563 和 633 次。固定组的标准生存对这一开关没有反应。

新普通段策略在两组 40 FPS 收益仿真均提高估算总分并减少坠崖。30 FPS 固定组均分上涨，留出组均分回落且多一次坠崖。标准生存结果一致，近崖对照保住了避险窗口，远崖对照仍可主动拾取。合成赛道的道具分布、RUSH 场景和屏幕可见距离限制了结论，实机收益待测。

RUSH 实验与当前默认策略对照如下。均分与坠崖统计整局，金币点统计所有实际进入的 RUSH 局部阶段。不同的决策会改变进入 RUSH 的轮数及后续噪声采样。

| 种子 | FPS | 估算总分均值 默认 → 实验 | 坠崖 默认 → 实验 | RUSH 金币点 默认 → 实验 |
| --- | ---: | ---: | ---: | ---: |
| 0–39 | 30 | 224,412 → 207,042 | 11 → 16 | 20,732 → 18,636 |
| 0–39 | 40 | 247,201 → 240,954 | 7 → 12 | 22,659 → 21,971 |
| 27100–27139 | 30 | 216,358 → 224,025 | 15 → 12 | 19,302 → 19,817 |
| 27100–27139 | 40 | 223,536 → 221,992 | 9 → 10 | 19,479 → 19,008 |

## 复跑

从工作树根目录运行。下面的 PowerShell 命令使用同一个工作树的 `src`，从 Git 读取基线策略来做同种子对照。标准套件单独运行，收益套件额外输出逐组得分、已确认拾取和 RUSH 金币点。

```powershell
$py = 'D:\gemini-work\nikke-coin-rush\.venv\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path .\src).Path
& $py -B -m pytest -q -p no:cacheprovider

foreach ($seedStart in 0, 27100) {
    foreach ($fps in 30, 40) {
        & $py -B run.py sim-eval --episodes 40 --seed $seedStart --fps $fps --noisy
        & $py -B run.py sim-eval --scoring --episodes 40 --seed $seedStart --fps $fps --noisy
    }
}
& $py -B run.py sim-eval --episodes 40 --seed 0 --fps 40 --no-jitter
& $py -B run.py sim-eval --episodes 40 --seed 0 --fps 40 --no-jitter --noisy

@'
from dataclasses import replace
from functools import partial
from statistics import mean, median
import subprocess
import sys
import types

from coinrush.bot.policy import BotPolicy
from coinrush.config import load_config
from coinrush.sim import runner
from coinrush.sim.physics import NoiseProfile, WorldConfig
from coinrush.sim.scoring import evaluate_scoring_suite

baseline = types.ModuleType("baseline_policy")
sys.modules[baseline.__name__] = baseline
revision = "6d714226aa84920751f04ea9c0afa7f31e22c09f"
source = subprocess.check_output(["git", "show", revision + ":src/coinrush/bot/policy.py"])
exec(compile(source, "baseline_policy.py", "exec"), baseline.__dict__)
cfg = load_config("config.toml")
no_ground_hops = replace(cfg.bot, jump_for_pickups=False, jump_for_safe_coins=False)

for label, policy, settings in (
    ("baseline", baseline.BotPolicy, cfg.bot),
    ("baseline_no_ground_hops", baseline.BotPolicy, no_ground_hops),
    ("current", BotPolicy, cfg.bot),
    ("rush_experiment", partial(BotPolicy, experimental_rush_routing=True), cfg.bot),
):
    runner.BotPolicy = policy
    for seed in (0, 27100):
        for fps in (30, 40):
            report = evaluate_scoring_suite(
                settings, cfg.vision, 40, seed,
                NoiseProfile(enabled=True), WorldConfig(sim_fps=fps),
            )
            rows = report.results
            scores = [row.estimated_score for row in rows]
            print(label, seed, fps, {
                "median": median(scores), "mean": mean(scores),
                "cliffs": report.survival.cliff_death_count,
                "chocolate": sum(row.chocolate_count for row in rows),
                "healed_hp": sum(row.healed_hp for row in rows),
                "blueprints": sum(row.blueprint_count for row in rows),
                "rush_points": sum(phase.coin_points for row in rows for phase in row.rush_rounds),
            })
'@ | & $py -B -
```

历史回归截至 20261214-010904，共 63 局、210 个有效样本和 19,757 个有效帧，零报警。360 个待结算与结算帧中零输入。临时配置只把录制路径指向原仓库录制目录。

```powershell
$faultConfig = New-TemporaryFile
(Get-Content -Raw -Encoding UTF8 config.toml).Replace(
    'dir = "recordings"', 'dir = "D:/gemini-work/nikke-coin-rush/recordings"'
) | Set-Content -Encoding UTF8 -LiteralPath $faultConfig.FullName
& $py -B run.py --config $faultConfig.FullName fault-eval --no-jitter --through 20261214-010904
```
