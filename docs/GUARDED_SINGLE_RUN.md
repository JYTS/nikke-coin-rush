# 单局就绪与失焦停止保护

从已审查的工作树中确认 Python 环境、配置和可选吊灯布局库。下面的摘要命令只读取文件。记录与本次审查对应的两个值，实际启动时直接使用这两个已核验值。

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.venv\Scripts\python.exe -B -c "from coinrush.bot.guarded_run import guarded_build_sha256, guarded_config_sha256; from coinrush.config import load_config; print(guarded_build_sha256()); print(guarded_config_sha256(load_config('config.toml')))"
```

在同一台电脑的本地解锁桌面打开 NIKKE，进入《MADE IN RUSH》的可重开结算页。脚本和游戏需要相同的 Windows 完整性级别。普通权限启动优先。如果当前游戏已经以管理员权限启动，由用户在到场时按 Windows 的正常授权流程，使用已核验的 Python 和工作树启动。

```powershell
.venv\Scripts\python.exe -B run.py --config config.toml run --guarded-single-run 120 --guarded-build-sha256 <已核验版本摘要> --guarded-config-sha256 <已核验配置摘要>
```

在指定的 15～300 秒内切回游戏。保护会连续检查结算页，确认就绪后按已核验配置的重开延时最多点击一次。开局需要观察到本次点击后的连续倒计时和游戏画面。F8、F9 或 Ctrl+C 可以退出。

从确认就绪开始，失焦、锁屏、窗口或进程变化、权限未知和采样中断都会终止。倒计时异常重现、过渡闪帧或玩家不可辨认也会导致保守退出。明确的死亡或结算画面会先释放按键，只在短时限内等待结算页显示完整，随后使用已有局报路径保存。成功结算并保存时返回 0，未完成或保存失败时返回 1，Ctrl+C 返回 130。

版本和配置在启动时与点击前核验。版本摘要覆盖仓库入口、Python 源码和可选吊灯布局库，配置摘要覆盖生效配置。请保留审核时的解释器、依赖和工作树。

本入口适用于有人可以在预备期限内把游戏切到前台的场景。需要提前数小时安排时，目前可在约定时间由用户解锁并打开结算页，然后显式运行已核验版本。若后续设计长时准备，应使用固定且受权限保护的运行快照，在用户亲自授权启动的同一个交互进程内一次性等待，限定截止时间。等待期间禁用按键和点击，检查当前会话及固定目标，在稳定就绪后立即适用单局保护。运行快照和依赖需在等待前固定并验证，避免在等待中载入普通权限进程可替换的文件。
