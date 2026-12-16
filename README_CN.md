<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg" />
  <img src="docs/assets/logo-light.svg" alt="RepoToTask" height="54" />
</picture>

<br/>

**一条命令，把任意 Python 代码仓自动锻造成「可复现 Docker 编程任务 + 反作弊盲测套件 + RLVR / DPO 难负例数据」。**

[![CI](https://github.com/zizhengpeng-code/RepoToTask/actions/workflows/ci.yml/badge.svg)](https://github.com/zizhengpeng-code/RepoToTask/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker Isolated](https://img.shields.io/badge/docker-断网沙箱隔离-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![Host Deps: Zero](https://img.shields.io/badge/宿主机依赖-零第三方包-059669)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Live Studio UI](https://img.shields.io/badge/Studio_UI-点开即用_在线体验-385ec6)](https://zizhengpeng-code.github.io/RepoToTask/)

[English](README.md) · **简体中文** · [▶ 在线体验工作台](https://zizhengpeng-code.github.io/RepoToTask/) · [可视化工作台说明](docs/studio_ui.md) · [系统架构详解](docs/architecture.md) · [外置外挂与档位指南](docs/profiles_and_plugins.md) · [大模型供应商配置](docs/providers.md) · [实用场景示例](examples/README.md)

</div>

---

<p align="center">
  <img src="docs/assets/architecture_zh.svg" alt="RepoToTask 流水线架构与外置外挂全景图" width="100%" />
</p>

## 为什么做 RepoToTask？

无论你是在做 **Coding Agent 后训练（RLVR / GRPO / DPO）**，还是想搭建 **防污染的真实代码评测集**，大概率都会撞上这三堵墙：

1. **手工造 Docker 题太慢、环境冲突修到崩溃**：一个仓从挑 PR、配依赖、修 `pytest` 插件冲突到跑通隔离评测，人工往往要折腾好几天。
2. **LLM 直接生成的单测要么误杀、要么被模型钻空子（Reward Hacking）**：脆性断言会把正确补丁判错（假阳性），弱断言又会让“只修表面现象”的补丁拿到 100% 通过率（假阴性）。
3. **传统 AST 变异体选测太烧算力**：每道题跑 30～100 个变异体容器，还没开始训/测模型，机器先卡死。

**RepoToTask 把整条工程流水线彻底产品化、插件化——既能一键跑通全链路，也能只拆你需要的单块能力直接用：**

| 关键环节 | 传统手工 / 朴素 LLM 方案 | RepoToTask 工程方案 |
| :--- | :--- | :--- |
| **任意仓 → Docker 环境** | 手写 Dockerfile，常被 `dev` 组与全局 `pytest` 插件污染 | 零污染 `minimal` 底座 + 仅装核心与 `test` 组依赖 + 外挂宿主机 `uv` / Wheelhouse 缓存 |
| **选测与沙箱速度** | 34～100 次冷启动 Docker 容器（60～180 秒/题） | 位掩码与 CELF 选测。热容器并发执行，每份补丁使用独立的工作目录。 |
| **规则检查** | 跨模块规则不一致 | `rules_registry.py` 集中管理规则。第六阶段分别报告回归样例、状态枚举及可选的 Z3 检查结果。 |
| **私仓 / 无 Issue 仓库** | 没有 GitHub Issue 或开源许可证直接报废 | 开启 `commit_issue_fallback` 外挂 + `--skip-license-audit` 即可严格脱敏兜底，并自动打 `issue_source` 溯源标 |
| **隔离 Agent 评测** | 裸机直跑不安全，或绑定某一家私有 CLI | `--network none --cap-drop ALL` 断网沙箱 + 双协议本地代理 + 内置零依赖 Agent（**实测 92.2% 提示缓存命中**） |
| **防 Reward Hacking** | 静态测试集有漏洞永远发现不了 | **Stage 4 三角 Mill（`Author ↔ Solver ↔ Reviewer`）** + Mechanical Gate（`traps/` 全挂、`alternatives/` 全过），`poetry #7088` 实测准确率 **0% → 100%** |
| **生态直通 & 本地回放** | 私有目录结构、只能挖 GitHub PR | **`repototask export --format harbor \| dpo-jsonl`**（直通 Harbor / Terminal-Bench / verl）+ **`repototask snapshot`**（零 PR 本地快照打包）+ **`--failure-cards`** 弱项定向回流挖新题 |

---

## 30 秒极速上手

### 1. 安装 CLI 并构建通用基础镜像（宿主机零第三方依赖）

```bash
git clone https://github.com/zizhengpeng-code/RepoToTask.git
cd RepoToTask
pip install -e .
docker build --platform linux/amd64 -t repototask-base:v1 .
# Apple Silicon (arm64)：保留上面的 `--platform linux/amd64`，或构建原生 arm64 并在 `.env` 中设置 `REPOTOTASK_DOCKER_PLATFORM=linux/arm64`。
```

### 2. 接入任意大模型（OpenAI / DeepSeek / OpenRouter / 通义千问 / 本地 Ollama / vLLM）

```bash
repototask init --provider deepseek   # 可选: openai | openrouter | deepseek | qwen | ollama | custom
# 打开生成的 .env 填入你的 API Key（一个 Key 即可贯穿全链路，也支持按角色分模型）
repototask doctor
```

### 3. 按你的目标，一条命令直接跑

```bash
# 场景 A：RLVR / GRPO 训练数据工厂（跳过慢速模型评测，高吞吐产可验证 Docker 任务）
repototask mine python-poetry/poetry --profile data_factory_tiered --skip-eval --max-tasks 4

# 场景 B：自建防污染编程基准（并发打包 + 3x 零误杀冻结 + 难度分桶 + 隔离模型评测；支持 --prompt-lang en|zh）
repototask mine pallets/click --profile general_tiered --max-tasks 4 --workers 2

# 场景 B2：企业私仓 / 本地仓直挖（跳过开源许可证强校验，自定义产出目录）
repototask mine /path/to/private-repo --profile data_factory_tiered --skip-license-audit --runs-dir ./runs --skip-eval

# 场景 C：抓 Reward Hacking + 机械门禁/Reviewer 审校 + 导出 DPO 难负例
repototask evolve --task-dir cs_auto_pipeline/runs/<run_id>/tasks/<task_id> \
  --max-rounds 2 --split train_build --auto-augment --regrade
repototask review --task-dir cs_auto_pipeline/runs/<run_id>/tasks/<task_id> --run-mechanical-gate

# 场景 D：把失败模式卡片反向喂回 Stage 1A，定向挖掘弱项新题（完整大闭环）
repototask mine python-poetry/poetry \
  --failure-cards cs_auto_pipeline/runs/<run_id>/coevolution/experience_bank.jsonl \
  --enable-plugin failure_pattern_targeting

# 场景 E：一键导出标准 Harbor 任务（Terminal-Bench / Harbor / verl 直用）或 DPO JSONL
repototask export --format harbor --run-dir cs_auto_pipeline/runs/<run_id> --out ./harbor_tasks --randomize-workspace
repototask export --format dpo-jsonl --run-dir cs_auto_pipeline/runs/<run_id> --out ./dpo_pairs.jsonl

# 场景 F：本地工作区快照回放（不依赖 GitHub PR，把私仓翻车现场一键变成可回放任务）
repototask snapshot /path/to/local/repo --base-ref HEAD \
  --query "空输入会导致解析器崩溃，应返回空列表且不影响非空输入。" \
  --proof-dir ./proofs --export-harbor ./harbor_tasks

# 场景 G：启动零依赖本地可视化工作台（流水线四飞轮动画 + 单题解剖台 + 协同经验库 + 实时运行控制台）
repototask ui --runs-dir ./pilot_runs/ext_stage01
# 或直接运行仓库内一键脚本（无需安装 Node.js）
./scripts/start_ui.sh
```

> 详细界面说明与本地 API 文档见 [可视化工作台说明（docs/studio_ui.md）](docs/studio_ui.md)。

### 正式导出与离线预览

默认 `review` 做静态预审。通过预审的题处于 `pending`，不能直接进入训练池。正式导出前，在题目录准备至少一份 `alternatives/*.patch` 等价解和一份 `traps/*.patch` 错误解，均相对于原始基线生成。等价解应独立编写，不能复制参考补丁。也可以用 Stage 4 生成的补丁。执行 `repototask review --task-dir <题目录> --run-mechanical-gate`。空提交和错误解必须触发真实测试失败，参考解连续通过两次，所有等价解必须通过。跳过测试、补丁应用失败或缺少证据均不放行。

- `snapshot --proof-dir ./proofs --export-harbor ./harbor_tasks` 从该目录的 `alternatives/` 和 `traps/` 读取补丁并执行审核。
- 审核和导出默认选用同一份有效的演化测试。要使用原测试，两条命令均加 `--no-evolved`。题包或测试变更后需要重新审核。批量导出在清单记录被拒的题，发现拒绝时返回非零退出码。
- 在 `export --format harbor` 或 `snapshot --export-harbor` 后加 `--preview` 可离线预览。预览目录以 `.preview` 结尾，配置文件为 `task.preview.toml`，Harbor 不会自动载入。
- 代理默认监听 `127.0.0.1` 并验证每次运行的临时凭证。若 Docker 无法访问主机回环地址，可用 `REPOTOTASK_PROXY_BIND_HOST` 指定仅容器可达的主机接口。
- `repototask verify` 无需 Docker。未安装 `z3-solver` 时会列出跳过的求解项。构建镜像后运行 `python cs_auto_pipeline/test_docker_verification.py -v` 可单独复验 Docker 判分。

---

## 外置可插拔外挂全景（External Plug-ins）

RepoToTask 刻意把**“不可妥协的安全/验证内核”**与**“可随业务替换的策略能力”**彻底解耦。你可以随时用 `repototask profiles` 查看全部已注册外挂，并通过命令行热插拔。

### 一、流水线 4 大外置策略槽位（`--enable-plugin` / `--disable-plugin` 一键开关）

| 外挂槽位 | 挂载阶段 | 内置外置外挂清单 | 解决什么实际问题 |
| :--- | :--- | :--- | :--- |
| **Slot 1 · `candidate`**<br>候选挖掘外挂 | Stage 1A / 1A.5 | `deep_single_pr`<br>`anti_symmetry` / `anti_symmetry_v2_gate`<br>`weakness_hunter`<br>`failure_pattern_targeting` *（v2.2）*<br>`issue_diff_precheck` / `issue_diff_precheck_gate` | 挖掘跨文件/多 hunk 真实修复提交、读取 Stage 4 `--failure-cards` 动态加权弱项提交，并在构建 Docker 前拦截 Issue-PR 错配。 |
| **Slot 2 · `prompt_repro`**<br>题面与复现外挂 | Stage 2 | `commit_issue_fallback`<br>`dynamic_blind_stems`<br>`abl1_onduty_memo`<br>`surface_decouple_gate`<br>`surface_lazy_hard_gate` | 让无 Issue 的开源直推仓/企业私仓也能用（严格脱敏 commit 文案）；从 `base_sha` 动态提领域词干；拦截“只改入口特判”的浅修捷径。 |
| **Slot 3 · `selector`**<br>盲测面板选测外挂 | Stage 2 & 4 | `branchcov_reset_k16` *（默认）*<br>`branchcov_reset_k8`<br>`cs_k16_per_trap_cap` / `trap_diversity_gate` | 用 `coverage.py` C 级分支弧单次追踪 + 饱和重置贪心选出精简 `K` 测（改动函数 3 倍权重，~9s）；也可随时切回 Patch-AST v3 变异体面板。 |
| **Slot 4 · `eval`**<br>评测与审校外挂 | Stage 3 & 4 | `tiered_1plus1` *（默认）*<br>`rlvr_skip_screen`<br>`reviewer_mill` *（v2.2）*<br>`behavioral_penalty_filter` *（v2.2）*<br>`cheap_first_1plus1` / `formal_5x5_diversity` | 难度分桶沉淀、多 Harness 轨迹混合（`--drivers`）、过程行为惩罚与塑形奖励（`behavioral_penalty / shaped_reward`），以及 Reviewer 四态审校。 |

```bash
# 示例：在严格基准档位上临时外挂“无 Issue 兜底”和“快速 K=8 选测”
repototask mine beartype/beartype \
  --profile code_sense \
  --enable-plugin commit_issue_fallback \
  --enable-plugin branchcov_reset_k8
```

### 二、4 类运行时外置基础设施外挂（零改代码即插即用）

| 运行时外挂 | 挂载方式 | 你可以外挂什么 |
| :--- | :--- | :--- |
| **1. 模型供应商与角色路由外挂** | `.env` 或 `runtime.json`（`role_models`） | 接入 OpenAI、DeepSeek、OpenRouter、通义千问、vLLM、Ollama 或任意自建 `/chat/completions`、`/responses` 网关；支持按角色分模型，也可在 Stage 3 通过 `REPOTOTASK_CHEAP_BASE_URL` / `REPOTOTASK_CHEAP_API_MODE` / `REPOTOTASK_CHEAP_API_KEY` 让强弱模型跨供应商混跑。 |
| **2. Coding Agent 驱动外挂** | `REPOTOTASK_AGENT_DRIVER` 或 `--driver` | 默认 `auto`（容器内无外部 CLI 时自动挂载零依赖内置 Python Agent，自带文件写保护、长上下文滑动压缩和 **92% 提示缓存**）；也可直接外挂 `claude_cli`、`codex_cli` 或用 `custom_cmd` 接入你自己的 Agent。 |
| **3. 外部依赖加速缓存外挂** | `REPOTOTASK_WHEELHOUSE_DIR` 与 `REPOTOTASK_UV_CACHE_DIR` | 把宿主机 Wheelhouse 轮子仓和 BuildKit `uv` 缓存直接只读/缓存挂载进构建过程，不污染镜像且大幅提速；配合 `--base-env-profile minimal \| web_async \| scientific` 灵活切换。 |
| **4. 跨任务经验库外挂** | `repototask eval --experience-bank experience_bank.jsonl` | 把 Stage 4 蒸馏出的无泄题通用避坑清单盲注入到 `held_out_eval` 测试集的 Solver 中，一行命令即可做干净的 A/B 迁移增益实验。 |

<details>
<summary><strong>展开可复制的 Mermaid 架构流程图</strong></summary>

```mermaid
flowchart LR
    subgraph PLUGINS["外置外挂插槽 (--enable-plugin / --disable-plugin & 运行时外挂)"]
        direction LR
        P1["Slot 1 · 候选挖掘<br/>deep_single_pr · failure_pattern_targeting · issue_diff_precheck"]
        P2["Slot 2 · 题面与复现<br/>commit_issue_fallback · dynamic_blind_stems"]
        P3["Slot 3 · 盲测选测<br/>branchcov_reset_k16 · k8 · cs_k16_per_trap_cap"]
        P4["Slot 4 · 评测与运行时<br/>reviewer_mill · behavioral_penalty_filter · Agent 驱动 · 缓存"]
    end

    SNAP["本地快照<br/>repototask snapshot"] --> S2
    S0["Stage 0 · 仓库体检<br/>许可 · 规模 · pythonpath"] --> S1["Stage 1 · 多陷阱挖掘<br/>1A 静态筛选 → 1A.5 预检 → 1B 断网 F2P"]
    S1 --> S2["Stage 2 · 脱敏出题与盲测冻结<br/>零泄题题面 · BranchCov-Reset · 分桶"]
    S2 --> S3["Stage 3 · 断网 Agent 评测<br/>--network none · --drivers · 行为遥测"]

    P1 -.-> S1
    P2 -.-> S2
    P3 -.-> S2
    P4 -.-> S3

    subgraph S4["Stage 4 · 协同进化 Mill 与大闭环 (仅限 train_build)"]
        O["离线 Oracle 四象限审计<br/>TP · TN · FP_BRITTLE · FN_ESCAPED<br/>traps/ & alternatives/"]
        V["验证器进化与 Reviewer Mill<br/>删脆性测 · 补缺口测 · 机械门禁"]
        D["生态导出与反哺产出<br/>Harbor 任务 · dpo.jsonl · experience_bank.jsonl"]
        O --> V
        O --> D
    end

    S3 -->|"解题轨迹 (train_build)"| O
    V -->|"更强的进化盲测套件"| S2
    D -.->|"--failure-cards 弱项定向挖掘"| S1
    D -.->|"盲注入避坑清单 (held_out_eval)"| S3
```

</details>

---

## 真实产出长什么样？（实测案例）

在 `python-poetry/poetry`（PR `#11022` / Issue `#7088`）的真实 Docker 端到端实测中：
- Stage 2 在 **9.08 秒** 内完成 `BranchCov-Reset` 分支弧采集与 3x 零误杀冻结，产出 16 条盲测；
- Stage 3 中某待测模型在隔离容器内跑完 35 轮（**Prompt Cache 命中率 92.2%**），在 16 条初始盲测上拿到了 **16/16（100%）**；
- **Stage 4 飞轮自动识破了这个 Reward Hacking**：离线官方 Oracle 测出该补丁破坏了非可编辑依赖行为，飞轮自动补写出下面的 L3 回归测试 `test_coevo_r1_1_ignore_develop_for_non_editable_sources`，在容器内补采 **36/36 真实分支弧**，一轮就把验证器准确率从 **0% 拉到 100%**：

```python
def test_coevo_r1_1_ignore_develop_for_non_editable_sources():
    from poetry.core.packages.package import Package
    from poetry.puzzle.transaction import Transaction

    for source_type, source_url in (
        (None, None),
        ("file", "/path/to/package.whl"),
        ("url", "https://example.org/package.whl"),
    ):
        for old_develop, new_develop in ((False, True), (True, False)):
            installed = Package("package", "1.0.0", source_type=source_type, source_url=source_url)
            installed.develop = old_develop
            desired = installed.clone()
            desired.develop = new_develop
            operations = Transaction([installed], [desired], [installed]).calculate_operations()
            assert len(operations) == 1 and operations[0].skipped
```

同时自动吐出可直接喂给 RLVR / DPO / GRPO 的偏好对（`hard_negatives.jsonl`，写入与 `dpo-jsonl` 导出均按归一化 `(task_id, instruction, chosen_patch, rejected_patch)` 的 SHA-256 `content_fingerprint` 跨轮去重，并保持补丁上下文空格原样）：

```json
{
  "pair_id": "hn_CS-AUTO-02-poetry-d447da_r1_solver_cheap_run1",
  "content_fingerprint": "9f3c7e1a4b208d6c5a1e04f2",
  "negative_type": "previously_escaped_newly_caught",
  "failed_layer": "L3",
  "failed_tests": ["test_coevo_r1_1_ignore_develop_for_non_editable_sources"],
  "chosen_source": "golden_patch"
}
```

以及严格脱敏、零文件路径/零代码符号泄漏的跨任务避坑清单（`experience_bank.jsonl`，可安全盲注入 `held_out_eval`；写入与 `top_k` 检索均按归一化 `(layer, anti_pattern, violated_contract, guardrail_check)` 的 `content_fingerprint` 去重，杜绝跨轮重复规则占用提示词名额）：

```json
{
  "rule_id": "exp_CS-AUTO-02-poetry-d447da_r1_solver_cheap_run1",
  "content_fingerprint": "4a8b1d9c6e2f0357b914c8de",
  "layer": "L3",
  "anti_pattern": "修改共享工具或状态逻辑时无意破坏相邻兄弟接口既有行为",
  "violated_contract": "周边未改动公开接口出现回归",
  "guardrail_check": "改动共享函数前先列出所有兄弟调用方，验证既有默认行为保持幂等与兼容"
}
```

### 多外部仓库端到端实测指标（Stage 0 → Stage 4 → 脱离框架 Harbor 复验）

在 `pallets/click`、`python-poetry/poetry`、`pallets/flask` 三个外部开源仓上按 `--profile general_tiered --depth 200 --min-files-caught 2` 执行全链路实测：

| 测试仓库 | Stage 0 & Stage 1B 镜像构建 | Stage 1A → 1B 漏斗 | Stage 2 盲测与 3× 冻结 | Stage 3–4 演化与脱离框架 Harbor 断网复验 |
| :--- | :--- | :---: | :--- | :--- |
| **`pallets/flask`**（`#6096`） | PASS（BSD-3）· `695 MB` · `6.3s` · 0 次修补 | `200 → 1 → 1/1` | **`FROZEN_PASS`**（`code_sense_hard`，16 测，2/2 文件，100% 可观测 hunk） | Stage 3 强弱分差 **`+87.5%`**（`100%` vs `12.5%`，0 `infra_error`）· 机械门禁 **`PROMOTE_TO_RL_POOL`**（trap 3/3 拦截、alt 1/1 放行）· 正式 Harbor（`task.toml`）：**`base=0 / solve=1`** |
| **`python-poetry/poetry`**（`#11022`） | PASS（MIT）· `784 MB` · `17.4s` · 0 次修补 | `199 → 6 → 2/4` | **`FROZEN_BUCKETED`**（`easy_or_single_trap`，16 测，3× 零误杀） | Stage 4 两轮协同演化：逃逸率 **`100% → 50% → 0%`**、准确率 **`0% → 50% → 100%`**、误杀率 **`0%`**（`traps_rejected=2/2`）· 演化后 Harbor 独立复验：**`base=0 / solve=1`** |
| **`pallets/click`**（`#2956`） | PASS（BSD-3）· `691 MB` · `15.0s` · 0 次修补 | `200 → 1 → 1/1` | `REJECT`（`pair < 3`） | 在进入 Stage 3 前被组合测试下限准确拦截 |

- **汇总**：目标仓零污染 Docker 镜像 **3/3（100%）** 一次构建成功（0 次依赖修补）、Stage 1B 离线 F2P/消融通过率 **4/6（66.7%）**、导出 Harbor 题包脱离框架断网复验通过率 **2/2（100%，`base=0 / solve=1`）**，跨轮内容指纹去重后共沉淀 **3** 条唯一跨任务经验规则与 **2** 对唯一 DPO 难负例（去重前原始跨轮记录为 5 条规则 / 4 对难负例）。

---

## 四套开箱即用档位（与自由调参旋钮）

| 档位名称 | 适用场景 | 选测引擎 | 评测与分桶策略 | 无 Issue 仓支持 |
| :--- | :--- | :--- | :--- | :---: |
| **`general_tiered`** *（默认推荐）* | 跨仓日常批量挖题、基准建设与训练数据兼顾 | `branchcov_reset_k16`（零变异） | 难度分级分桶 + 强弱初筛 | 开启 |
| **`data_factory_tiered`** | 高吞吐 RLVR / GRPO 训练任务与验证器工厂 | `branchcov_reset_k8`（极速） | 跳过 Stage 3 模型筛，直接分桶落库 | 开启 |
| **`code_sense`** | 严格顶榜基准（只采独立 GitHub Issue，`K=16`） | `cs_k16_per_trap_cap`（Patch-AST v3） | 严格淘汰 + 强弱差值校验 | 默认关闭 |
| **`code_sense_k24`** | 高密度 `K=24` 硬核基准（子模块配额 + 偷懒修复硬拦截 `≤50%`） | `cs_k16_per_trap_cap`（`K=24` 候选池自动联动） | 严格淘汰 + `qwen < 60%` + 强弱差值校验 | 默认关闭 |

> **自由旋钮设计（均衡器模式）**：复制 `cs_auto_pipeline/profiles/*.json` 为自定义 JSON 即可按需调节 **6 组核心旋钮**——题源深度与 `--mining-mode cluster` 复合大题、UT 密度 `k`（候选池自动随 `k` 缩放）与 `per_module_blind_quota` 反扎堆、`surface_lazy_hard_gate` 偷懒修复拦截、`qwen_max_pass_rate` 强弱区分度、Stage 4 `--coevolution-rounds` 共演化，以及 `REPOTOTASK_DOCKER_ISOLATION=warm-fork|cold` 与 `REPOTOTASK_MIN_PY_FILES`。完整旋钮对照表与 4 套配方见 [docs/profiles_and_plugins.md](docs/profiles_and_plugins.md#4-tuning-knobs-equalizer-design--recipe-playbook)。

---

## 只想拆其中一块来用？（独立配方）

全部可直接复制运行，见 [`examples/`](examples/README.md)：

- [`examples/01_rlvr_data_factory.sh`](examples/01_rlvr_data_factory.sh) — 把任意公开/私有 Python 仓批量变成 RLVR 确定性任务库
- [`examples/02_fresh_benchmark.sh`](examples/02_fresh_benchmark.sh) — 从最新开源 PR 并发挖掘防污染代码基准
- [`examples/03_evolve_verifier.sh`](examples/03_evolve_verifier.sh) — 单独跑 Stage 4 飞轮，抓 Reward Hacking 并导出 DPO 难负例
- [`examples/04_branchcov_selector.py`](examples/04_branchcov_selector.py) — 把 `BranchCov-Reset` 当作纯 Python 库直接集成到你自己的测试筛选脚本里
- [`examples/05_harbor_snapshot_and_reviewer.py`](examples/05_harbor_snapshot_and_reviewer.py) — 本地快照、离线预审与 Harbor 预览。

---

## 常用 CLI 命令速查

| 命令 | 说明 |
| :--- | :--- |
| `repototask doctor` | 3 秒体检 Python、Git、Docker、基础镜像、API Key 与 GitHub Token |
| `repototask init --provider <名>` | 一键生成 `.env` 配置模板（支持 `--build-image` 顺手构建镜像） |
| `repototask profiles` | 列出全部档位及 4 大外挂槽位里的所有外挂 |
| `repototask mine <仓库...>` | 对 GitHub 仓、Git URL 或本地仓库路径一键跑全链路（支持 `--runs-dir`、`--prompt-lang zh\|en`、`--exclude-benchmark-repos`、`--skip-license-audit`、`--no-allow-reused-repos`） |
| `repototask eval --run-dir <目录>` | 在断网容器内评测任意模型/Agent（支持 `--drivers` 多 Harness 混合、`--experience-bank` 与过程行为惩罚统计） |
| `repototask evolve --task-dir <目录>` | 在 `train_build` 上跑 Stage 4 协同飞轮（支持 `--no-auto-augment` / `--no-regrade`；`--seed-ablation-traps` 可在 `traps/` 为空时回填 Stage 2 消融补丁交由机械门禁独立复核） |
| `repototask review --task-dir <目录>` | 静态预审，正式审核加 `--run-mechanical-gate`。 |
| `repototask export --format harbor\|dpo-jsonl` | 一键导出标准 Harbor 任务目录（支持 `--randomize-workspace`）或 DPO JSONL |
| `repototask snapshot <本地仓>` | 把任意本地 Git 翻车现场 + 修复 diff 封装为可回放任务（零 GitHub PR 依赖） |
| `repototask verify` | 运行六组检查，分别报告通过、跳过及失败的项目。 |

---

## 安全隔离与防泄题硬红线

- **物理断网沙箱**：所有验证与评测容器强制 `--network none --cap-drop ALL --security-opt no-new-privileges`，Stage 3 仅通过宿主机双协议代理访问指定 LLM，容器内永远拿不到 API Key。
- **训练/评测防泄漏墙**：Stage 4 对 `held_out_eval` 划分硬抛 `PermissionError`，绝不允许用官方测试集泄露测试集信息。
- **工作区写保护**：内置 Agent 的 `edit_file` / `write_file` 工具层拦截对 `reproduce_issue.py` 和既有测试目录的修改，宿主机事后 diff 校验也会对 `run_bash` 篡改受保护路径的轨迹强制判 0 分。
- **基准黑名单按需启用**：Stage 0 默认不拉黑任何 Python 仓（SWE-bench 12 与历史仓排除列表仅在 `code_sense` / `code_sense_k24` 档位或显式传 `--exclude-benchmark-repos` 时生效，也可通过 `--no-exclude-benchmark-repos` 或 `REPOTOTASK_ALLOW_HISTORICAL_REPOS=1` 放行）。

---

## 参与贡献 & 开源协议

欢迎提 PR 贡献新的外挂插件、模型供应商预设或多语言适配器！详见 [CONTRIBUTING.md](CONTRIBUTING.md)，提交前请运行 `repototask verify`。

本项目基于 [MIT License](LICENSE) 开源。
