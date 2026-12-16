# RepoToTask Studio（本地与在线可视化工作台）

- **点开即用（GitHub Pages 在线体验）**：👉 [https://zizhengpeng-code.github.io/RepoToTask/](https://zizhengpeng-code.github.io/RepoToTask/)（零安装，直接交互查看流水线四飞轮、单题解剖台与协同经验库）
- **本地完整运行（含实时任务发起与 SSE 日志）**：`./scripts/start_ui.sh` 或 `repototask ui --runs-dir ./pilot_runs/ext_stage01`

RepoToTask 内置零第三方 Python 依赖的本地 Web 工作台，用于可视化查看 Stage 0–4 全链路漏斗、四条协同演化飞轮状态、单题解剖台、协同经验库，并直接在页面发起本地任务运行与实时日志流。

## 核心界面

1. **流水线总览（Pipeline Overview）**
   - 瑞士极简地铁轨道 + 光学彗星流光动画，完整呈现 `输入源 → Stage 0–4 → 标准化交付物` 正向主干与 4 条回流飞轮（验证器抗作弊进化、DPO 难负例沉淀、弱项定向挖题、跨任务经验迁移）。
   - 实线代表已实测跑通，虚线代表机制已合入待量化；支持悬停预览、点击聚焦、自动巡检、缩放拖拽与亮/暗双主题一键切换。
2. **单题解剖台（Task Inspector）**
   - 顶部平铺高辨识度任务选题卡带（含状态徽章、仓库与 PR 号、强弱分差/逃逸率摘要），支持按 `全部 / 已冻结 / 已淘汰` 快速筛选。
   - 单题视图覆盖 Stage 1 消融矩阵、Stage 2 脱敏冻结、Stage 3 强弱模型分差、Stage 4 协同进化 Round 0→1→2 交互滑块，以及 Harbor `task.toml` 元数据预览。
3. **协同经验库（Experience Bank）**
   - 直接读取脱敏后的 `coevolution/experience_bank.jsonl`，严格按 `layer`（`L1/L2/L3`）、`anti_pattern`（反模式）、`violated_contract`（违背契约）、`guardrail_check`（自查护栏）四列展示，支持关键词搜索与内容指纹去重筛选。
4. **运行控制台（Run Console）**
   - 自动展示脱敏后的本机环境体检状态（Python 运行时、Docker 与基础镜像、GitHub 凭证、LLM 网关，**后端永不向前端暴露任何明文 Token**）。
   - 支持在页面配置目标仓库、Profile、扫描深度、提示词语言与 Stage 4 演化轮数，一键调用 `repototask run` 并通过 SSE 实时推流终端日志。

---

## 一键启动（无需 Node.js）

前端生产包已编译并内嵌至 `repototask/ui_dist/index.html`，宿主机只需 Python 3.10+ 即可直接启动：

```bash
# 方式 1：使用内置一键脚本（自动探测 Python 3.10+）
./scripts/start_ui.sh

# 方式 2：使用 CLI 命令指定任意 runs 目录与端口
repototask ui --runs-dir ./pilot_runs/ext_stage01 --port 8765

# 方式 3：仅启动服务不自动弹浏览器
repototask ui --runs-dir ./pilot_runs/ext_stage01 --no-browser
```

> 离线预览：也可以直接用浏览器打开 `repototask/ui_dist/index.html` 查看内嵌实测快照（离线模式下自动关闭实时运行接口）。

---

## 本地后端接口（零第三方依赖）

后端位于 `repototask/studio_server.py`，基于 Python 标准库 `ThreadingHTTPServer` 实现：

| 接口 | 说明 |
| :--- | :--- |
| `GET /` | 托管单文件前端页面 `repototask/ui_dist/index.html` |
| `GET /api/health` | 服务健康检查与当前 `runs-dir` 路径 |
| `GET /api/runs` | 发现当前目录下的可用实验批次 |
| `GET /api/snapshot` | 实时聚合并脱敏指定批次的 Stage 0–4、消融、演化与经验库数据 |
| `GET /api/doctor` | 脱敏本机环境体检与可用 Profiles 列表 |
| `GET /api/jobs` / `POST /api/jobs` | 查看或异步启动 `repototask run` 任务 |
| `POST /api/jobs/<id>/stop` | 安全终止正在运行的任务进程 |
| `GET /api/jobs/<id>/stream` | SSE（`text/event-stream`）实时推送子进程终端日志 |

---

## 前端二次开发与重新打包

前端源码位于 `web/`（React 19 + TypeScript + Vite + Tailwind CSS v4 + `vite-plugin-singlefile`）：

```bash
cd web
npm ci
npm run dev        # 本地热重载开发

# 修改后重新编译并更新内嵌单文件产物
npm run build
cp dist/index.html ../repototask/ui_dist/index.html
```
