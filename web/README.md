# RepoToTask 工作台

用浏览器打开 [dist/index.html](dist/index.html) 即可使用。脚本、字体、图标和经过筛选的实测快照全部内联，可离线打开。页面初始展示全部流程，底部检视 Stage 4。右上角的时间来自 2026-12-15 的历史报告，按 UTC 轮播。

## 读图与操作

- 从输入源沿 Stage 0–4 查看任务构建过程和标准化交付物。验证器抗作弊进化、DPO 难负例沉淀已实测跑通，用实线展示。弱项定向挖题待 30 仓压测。跨任务经验迁移已完成脱敏入库，收益待 held_out_eval A/B 量化。这两项用虚线展示。
- 鼠标悬停可临时聚焦。点击阶段、飞轮或上方筛选可查看机制、状态和证据。按左右方向键切换，Esc 退出全屏或查看全部流程。
- 自动巡检每 6 秒切换一项。暂停控制轨道动效、事件播报与巡检，页面空白处可按空格切换。放大后可拖移或用触控滚动。系统启用减少动态效果时初始暂停。
- 小于 840 像素时流水线纵排，飞轮图标与顶部筛选对应。点按后弹出检视区。
- 点击证据中的仓库名称可进入单题解剖。Poetry 可切换 Round 0–2。Flask 提供正式 Harbor 包元数据，Poetry 提供演化预览包元数据。Click 在 Stage 2 被拒绝。
- 经验库可按层级、文本和唯一规则筛选。原始记录含跨轮重复。

## 配色

浅色和暗色模式均保留五种流程颜色。靛蓝表示任务构建，紫色表示验证器抗作弊进化，青绿表示 DPO 难负例沉淀，琥珀色表示弱项定向挖题，天蓝表示跨任务经验迁移。名称、图标和虚实线提供独立的读图依据。

颜色设计参考 [GitHub Primer 的图表规则](https://primer.style/product/ui-patterns/data-visualization/)、[IBM Carbon 的分类色板](https://www.carbondesignsystem.com/building-blocks/data-visualization/color-palettes) 和 [Radix Colors 的中性底色搭配](https://www.radix-ui.com/colors/docs/palette-composition/composing-a-palette)，选色根据本项目的双主题背景调整。

## 本地开发

在 Node.js 24 和 npm 11 下验证。先安装锁文件中的依赖，再启动开发服务。

```sh
npm ci
npm run dev
```

以下命令执行 TypeScript 检查、生成离线 HTML 并在本机 Chrome 中做自动化验证。可用 CHROME_PATH 指定浏览器可执行文件。

```sh
npm run build
npm test
```

## 数据与边界

本版为独立 React、TypeScript、Tailwind CSS 前端，SVG 绘制流程，Canvas 按折线弧长绘制光束。没有修改 RepoForge 的 Python CLI、运行目录或测试夹具。浏览器不访问后端，不发送网络请求。

随包的 src/snapshot.json 足够运行、构建和测试。若要从原始文件复现，需将本目录和 pilot_runs/ 放在同一父目录，再运行以下命令。

```sh
npm run snapshot
npm run build
npm test
```

scripts/snapshot.mjs 只读取 pilot_runs/ext_stage01/。脚本校验批次、候选、冻结校准、试验结果、轮次指标和去重计数，仅保留前端需要的字段。任务描述和汇总展示文案在 src/network.ts 中按本批次编写。此脚本针对该批次做一致性检查，不能直接替换为其他跑次。

| 数据 | 来源与口径 |
| --- | --- |
| 仓库与消融 | stage0_report.json、stage1_report.json。599 次提交中 8 次静态通过，入队 6 个，离线通过 4 个。矩阵按消融操作展示通过、失败的 F2P 测试数。 |
| 冻结 | stage2_report.json 的 3 个已跑任务中，正式冻结与分桶冻结各 1 个。未跑完的第 4 个候选不进分母。 |
| 分差 | stage3_report.json 与 stage3_report_qwen.json 按 task_id 对齐。Flask 的 16/16 减去 2/16 得 87.5 个百分点，沿用规格中的 +87.5% 记法。0 报错指 4 次模型试验的 infra_error 均为 false，部分试验达到超时限制。 |
| 协同进化 | Poetry 两份 coevolution_report.json 的首轮前与每轮后指标。2 份缺陷补丁分别逃逸 2、1、0 份。误杀率沿用报告值，正例轨迹数为 0，正解另行验证。 |
| 偏好对与经验 | coevolution/*.jsonl 中原始 4 对、5 条。按项目指纹口径，跨轮去重后为 2 对、3 条。页面不含 chosen_patch、rejected_patch 或原始提示词。 |
| 构建用时、断网复验 | 来自 RepoForge/README_CN.md 的外部仓实测表。Harbor 预览摘录正式 task.toml 与演化 task.preview.toml 的部分元数据。 |

预览图见 [亮色](preview/light.png)、[暗色](preview/dark.png)、[手机](preview/mobile.png)、[单题解剖台](preview/task.png) 和 [协同经验库](preview/bank.png)。
