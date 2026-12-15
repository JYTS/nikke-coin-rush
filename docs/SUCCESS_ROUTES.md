# 历史过崖轨迹检索

从工作树运行。下例将 2026-12-15 22:17:40 起的整秒记录保留为时间留出集，JSON 报告输出到标准输出。可省略 `--library` 仅读取历史记录。库文件必须是录制目录之外的一个新路径。

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
& 'D:\gemini-work\nikke-coin-rush\.venv\Scripts\python.exe' -B -X utf8 -m coinrush.bot.success_routes --recordings-dir 'D:\gemini-work\nikke-coin-rush\recordings' --holdout-from 20261215-221740 --library "$env:TEMP\coinrush-success-routes.json"
```

命令默认扫描 `runs` 下的局目录。可传入指定局目录，或用 `--through YYYYMMDD-HHMMSS` 限定扫描范围。带 `--holdout-from` 的库仅包含留出时间之前的记录。请将本地库保存在 Git 跟踪范围之外。

## 证据要求

- 整局 `runs.csv` 和 `meta.json` 核对尾段终局原因。片段共享至少两张唯一且时间差一致的帧时合并计数，保留尾段与事件来源。场景的所有特征均在其记录帧生成。旧版缺列时用现有跟踪器从截至当帧的 JPEG 重建竖直速度和最近灯距，结果以 `reconstructed` 标识。
- 成功要求画面曾处于崖上方，同一段对岸边缘连续向角色移动并经过角色位置，随后至少两帧同时检测到近地脚底、实时落地和下方地板。首个落地证据之后还须持续观测至少 120 ms。确认期内通过后续崖沿和帧间行进距离检查岸面连续性。疑似跳过了画面采样之间的另一处短崖时，结束原遭遇的落地核验。记录片段内可见的障碍种类、最低 HP 和落地时间。
- 正向候选中每个后续出钩须有按住期间的多帧拉升和配对松手。拉升使用重检脚底的连续三帧中位数及至少 65 px 的高度变化，属于运动证据。按键由实时日志中的升降沿和相应动作状态确定。地面候选须有完整起跳记录，空中候选须从参考帧实录的出钩开始。候选动作到落地为止，并保留同帧完成旧钩的松手。
- 失败要求尾段明确进入结算或结束等待，同一崖段内仍无对岸穿越记录，结束前可见角色向下超出地面高度，并与整局坠崖原因一致。不完整记录保留可见的接力拉升和对岸证据。事件名仅用于定位来源片段。

## 规划器接口

```python
from pathlib import Path
from coinrush.bot.success_routes import RouteQuery, load_index

index = load_index(Path(r"C:\Users\me\AppData\Local\Temp\coinrush-success-routes.json"))
snapshot = RouteQuery.from_tracked(tracked, "relay", since_release_s=elapsed_since_release)
if snapshot is not None:
    matches = index.query(snapshot, before_group="20261215-221740")
```

`approach` 查询时角色在地面且崖沿在前方 220 px 内。`first_hook` 和 `relay` 用于空中查询，`relay` 须提供距上一次松钩的时间。历史空中参考点取已记录的出钩帧，候选仅用于比较当时可见的姿态和后续动作。连续腾空跨过岸段时保留上次松钩的绝对时间，落地、重新起跳或记录中断时清除。距离依据当前滚速、脚底位置和竖直速度、崖沿、灯距、可见灯间距与岸距、币阵和障碍。当前画面之外的几何保持未知。

查询截止时间使用局目录的本机时钟，排除截止秒内的所有局和之后的历史。每秒每种结果最多计一份支持，因此同秒重录不会提高成功票数。提示至多返回三条历史后续动作，时间相对于参考帧，并附到岸时间、是否接力、支持数及相似距离。单组成功或存在邻近失败返回 `uncertain`，仅有失败或缺少相似记录返回 `fallback`。两个以上独立成功组且附近无失败时返回 `advisory`。支持数是局部历史观察，样本缺少替代动作的反事实结果。当前入口为数值检索接口，由调用方自行处理既有规划与动作约束。

## 在机器人中启用

在本机配置的 `[bot]` 下设置 `lamp_strategy = "rolling"`。`lamp_planning = "shadow"` 只评估，`"active"` 允许执行已核验的末灯补救和历史择时，`"off"` 使用原控制。省略策略选项时使用 `route`。常规滚动只记录提前松钩建议。离线实验可显式调用 `enable_lamp_planning(..., strategy="rolling", active=True, experimental_rolling_shore_release=True)` 执行该建议。

以下是同一批 32 组连续合成对照的各项合计。

| 策略 | 接灯与 RUSH 模式 | 坠崖次数 | 受伤次数 | 总距离 |
| --- | --- | ---: | ---: | ---: |
| 原策略对照 | 均为 `shadow` | 24 | 10 | 51,735 m |
| 滚动，执行提前松钩 | 均为 `active` | 25 | 9 | 52,931 m |
| 滚动，提前松钩仅作建议 | 均为 `active` | 23 | 10 | 55,788 m |

执行提前松钩相对原策略出现三组大幅距离回退，分别为 3,292→248 m、3,377→910 m 和 3,385→1,320 m。提前松钩仅作建议时，坠崖比执行版少 2 次、比原策略少 1 次，并保留原策略的全部成功案例。

将数值库放在 `build/success-routes.json`。机器人在启用滚动策略后读取一次。缺库、坏库或开局时钟未确认时，由物理规划继续处理。实时查询以观察到的最后一个开局倒计时秒为截止时间，排除该秒及之后的记录。

启用滚动策略后也可使用 [单局防护](GUARDED_SINGLE_RUN.md)，启动前核对包含策略数据的版本摘要和生效配置摘要。历史观察与策略决策共用单局防护的决策时限，RUSH 转场及挂钩续持期间的画面中断会清除历史提示，终态只保留结算读取。

历史出钩帧必须能确认唯一可见目标。旧库缺少这项证据时可重新提取。三组独立成功均指向当前可见的同一盏灯、时间一致且附近无失败记录时，历史候选才可排序物理窗口。普通出钩目标必须与历史提示在当帧锁定的灯一致。验证窗口取 50 ms 与最近帧间隔两倍中的较大值，窗口内必须持续满足物理检查和等待判据。`active` 可以在同一次腾空中延后一帧，下一帧重新判断。`shadow` 记录这项建议。

以下命令比较同一批只读帧上的原控制、影子评估、纯物理滚动及带历史提示的滚动。每个实验使用同样的随机种子与帧时钟。将截止秒设在独立核实的开局秒或之前。目录名本身是落盘时间。留空或传入无效开局时间时，该局只运行物理对照，并列入输出的 `physical_only_runs`。通过 `--layouts` 提供的布局样本也按同一截止秒过滤。

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
$runDirectory = '.\recordings\runs\run-20261215-221740'
$verifiedStart = Read-Host '输入已核实的开局秒 YYYYMMDD-HHMMSS，留空仅运行物理对照'
$replayArgs = @('--index', '.\build\success-routes.json', '--before-group', '20261215-220000')
if ($verifiedStart) {
    $replayArgs += @('--round-start', "$(Split-Path -Leaf $runDirectory)=$verifiedStart")
}
& 'D:\gemini-work\nikke-coin-rush\.venv\Scripts\python.exe' -B -X utf8 -m coinrush.bot.rolling_lamp_eval @replayArgs $runDirectory
```

## 首版历史验证

全量档案包含 81 局和 273 个可读片段。按重叠合并后重放了 22,659 帧，合并了 3,092 个重复帧。74 局旧版尾段缺少竖直速度和最近灯距两列。

`221740` 尾段的第一处跨崖可见两次拉升和持续落地，随后同一局中另一次跨崖在结算前坠落。`010113/events/00` 见到两次拉升且角色越过岸缘，片段结束时仍在空中。`233316/events/02` 见到接力拉升和对岸接近，画面在接岸前结束。后两段按部分证据保留。

最新版在 7 局定向验证中重放 2,195 帧，确认 7 次落地和 5 次坠崖，保留 10 个证据不完整的遭遇。以 `20261215-221740` 为界，训练侧有 4 个可检索落地和 3 个坠崖。留出侧 3 个落地和 2 个坠崖提供 11 个查询点，其中 4 个不确定、7 个回退。两次落地各得到一个成功参考，两次坠崖也各得到一个成功参考。两个留出的真实落地接力查询均回退。

留存片段主要由结算或事件触发。整局统计提供关联与终局核对，覆盖不了整局中的每次跨崖。时间留出按记录秒分组并固定训练范围。评估的是历史相似度覆盖和回退，后续动作对分数与过崖成功率的影响仍需单独验证。


## 本地录像的画面参考

录像入口独立生成 `video_visual` 数值库。默认去掉顶部超出 16:9 的区域，再归一化至 1280×720。窗口标题栏高度不同的文件可用 `--top-crop-px` 指定。只对核实过的连续画面提取路线。整段未剪辑可用 `--continuous` 确认，其他素材用可重复的 `--trusted-span` 指定连续区间。时间使用解码器提供的画面显示时间戳，区间边界及时间跳跃均结束当前轨迹。

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
$video = 'C:\path\to\local-recording.mp4'
& 'D:\gemini-work\nikke-coin-rush\.venv\Scripts\python.exe' -B -X utf8 -m coinrush.bot.success_routes_video $video --trusted-span 35.8 59.8 --trusted-span 80.2 101.6 --output "$env:TEMP\coinrush-visual-routes.json"
```

```python
from pathlib import Path
from coinrush.bot.success_routes_video import load_visual_library, query_visual

visual = load_visual_library(Path(r"C:\Users\me\AppData\Local\Temp\coinrush-visual-routes.json"))
matches = query_visual(visual, snapshot, query_source_id=current_run_id)
prior_frames = query_visual(visual, video_snapshot, query_source_id=visual.source_id, query_at_s=video_pts_s)
```

画面路线以同段岸缘通过角色及持续落地为核验条件。`query_visual` 用当前地面或空中姿态查找相似画面，返回原片时间、到岸间隔和后续可见姿态。录像只提供视觉相似性，出钩、松手及接力输入时刻未知。单个录像文件经过哈希标识，同一文件中的多个相似片段合计一个视觉来源。同源检索只返回在查询时间之前完成落地确认的路线。输出路径须在源视频目录和录制归档之外，自定义归档根可用 `--archive-root` 声明。结果保持 `weak_visual`，历史索引的成功和失败支持数由局记录独立计算。

实测自动裁去顶部 19 px 标题栏，完整解码 6,757 帧，在 35.8–59.8、80.2–101.6、151.9–162.8 和 196.8–204.8 秒四个核对区间分析 964 帧。20 个候选遭遇中有 11 条具备持续落地证据。129 个可检索姿态包括 11 个地面姿态和 118 个空中姿态。以 158.867 秒的空中姿态为同源查询，返回约 47.000 秒和 85.267 秒的参考，且对应路线均在查询前完成落地确认。
