# nikke-coin-rush 项目协作与开发规范

本项目为 NIKKE 小游戏《MADE IN RUSH》的 Windows PC 端纯视觉（OpenCV）自动化脚本与数据采集工具。所有在本仓库中工作的协作者与 AI Agent 均须遵守以下规范。

## 1. Git 提交与 PR 规范

- **Commit Message（强制中文）**
  - 提交说明统一使用中文，推荐保留英文类型前缀以便检索：`<type>(<scope>): <中文描述>` 或 `<type>: <中文描述>`。
  - 常用 `type`：`feat`、`fix`、`bot`、`vision`、`refactor`、`test`、`docs`、`chore`。
  - 示例：`fix(vision): 修复低血量橙条被误判为游戏结束的问题`、`docs: 新增项目 AGENTS.md 协作规范`。
  - **禁止**在提交信息中附带任何 AI 署名、工具标记或 `Co-Authored-By` 等冗余页脚。
- **Pull Request（强制中文）**
  - PR 标题与正文统一使用中文。
  - PR 正文须简要说明：**改动目的**、**核心修改内容**、**测试与验证方式**（如 `pytest` 与离线/实机回归结果）。
- **提交范围与远端操作**
  - `git add` 时显式指定变更文件路径，避免使用 `git add -A` 或 `git add .` 误带入无关或临时文件。
  - 未经用户明确要求，不主动执行 `git push`，也不改写已提交历史（`amend` / `rebase` / `reset`）。

## 2. 开发与测试红线

- **单元测试严格隔离**
  - 运行测试命令：`.venv\Scripts\python -m pytest -q`。
  - 所有单元测试（`tests/`）必须使用合成帧、Fake 后端或 `tmp_path`，**严禁**依赖 `recordings/` 下的真实录屏数据、发送真实键鼠输入或向 `recordings/` 目录写入产物。
- **合规与安全边界**
  - 仅使用公开的屏幕捕获与 `SendInput` 键鼠模拟接口，禁止任何内存读取或绕过安全检测的行为。
  - 按键释放路径（如 `up()` / `release_all()`）必须无条件可执行，不得受窗口前台状态限制；在暂停、急停、失焦或结算时确保释放全部按键。
- **仓库资产与平台细节**
  - **禁止**向仓库提交游戏原图、版权素材或本地录屏（`recordings/` 与 `.venv/` 已由 `.gitignore` 忽略）。
  - Windows 下图片读写统一使用 `cv2.imencode` / `cv2.imdecode` 配合 `Path` 字节流，避免中文路径兼容问题。
