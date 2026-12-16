import {
  ShieldCheck,
  Files,
  SearchCheck,
  BookOpenCheck,
  Box,
  GitFork,
  Pickaxe,
  ScanEye,
  Terminal,
  RefreshCw,
  PackageCheck,
} from 'lucide-react'
import run from './snapshot.json'

export const stationIds = ['IN', 'S0', 'S1', 'S2', 'S3', 'S4', 'OUT'] as const
export const loopIds = ['verifier', 'preference', 'mining', 'transfer'] as const
export const lines = ['pipeline', ...loopIds] as const
export type Station = (typeof stationIds)[number]
export type Loop = (typeof loopIds)[number]
export type Line = (typeof lines)[number]
export type Target = Station | Line
export type View = 'network' | 'task' | 'bank' | 'run'
export type Inspect = (view: View, issue?: string) => void

export const symbols = {
  IN: GitFork,
  S0: Box,
  S1: Pickaxe,
  S2: ScanEye,
  S3: Terminal,
  S4: RefreshCw,
  OUT: PackageCheck,
}
export const ends: Record<Loop, [Station, Station]> = {
  verifier: ['S4', 'S2'],
  preference: ['S4', 'OUT'],
  mining: ['S4', 'S1'],
  transfer: ['OUT', 'S3'],
}
export const isLoop = (id: Target): id is Loop => loopIds.some((l) => l === id)
export const isStation = (id: Target): id is Station => id !== 'pipeline' && !isLoop(id)
export const pending = (id: Target) => id === 'mining' || id === 'transfer'
export const colorOf = (id: Target) => 'var(--' + (isLoop(id) ? id : 'pipeline') + ')'
export const loopIcons = {
  verifier: ShieldCheck,
  preference: Files,
  mining: SearchCheck,
  transfer: BookOpenCheck,
}
export const stageName = (id: Target) => (/^S\d$/.test(id) ? 'Stage ' + id.slice(1) : '')
export function targetName(id: Target) {
  return [stageName(id), specs[id].name].filter(Boolean).join(' · ')
}
export const issueLabel = (issue: string) =>
  run.tasks.find((t) => t.issue === issue)!.repo + ' #' + issue
const flask = '6096',
  poetry = '11022',
  click = '2956'
const trend = (key: 'escape' | 'accuracy') => run.rounds.map((r) => r[key] + '%').join(' → ')

interface Spec {
  name: string
  metric: string
  mechanism: string
  status?: string
  kpis: [string, string][]
  evidence: string
  issue?: string
  bank?: boolean
}

export const specs: Record<Target, Spec> = {
  pipeline: {
    name: '任务构建',
    metric: '7 个环节',
    mechanism:
      '从 Git 快照构建最小化镜像，挖掘跨文件任务，冻结盲测套件。断网评测后，仅训练集进入协同进化，最后导出 Harbor 任务包。',
    kpis: [
      ['镜像建通', '3/3'],
      ['候选通过', '4/6'],
      ['已跑题目冻结', '2/3'],
    ],
    evidence: 'Flask 正式包与 Poetry 演化预览包均通过断网复验，base=0 / solve=1。',
    issue: flask,
  },
  IN: {
    name: '输入源',
    metric: '3 个外部真仓',
    mechanism:
      '支持开源仓、企业私仓与本地 Git 快照。本次从三个外部开源仓提取历史提交，按仓库隔离构建与测试。',
    kpis: [
      ['pallets/click', '200 次提交'],
      ['python-poetry/poetry', '199 次提交'],
      ['pallets/flask', '200 次提交'],
    ],
    evidence: 'general_tiered 配置下，每仓最多回溯 200 次提交，共扫描 599 次。',
    issue: click,
  },
  S0: {
    name: '仓库体检',
    metric: '3/3 建通',
    mechanism:
      '检查仓库许可与 Python 源码，自动解析依赖并构建最小化 Docker 镜像。三仓均一次建通，无需修补依赖。',
    kpis: [
      ['pallets/flask', '6.3s'],
      ['pallets/click', '15.0s'],
      ['python-poetry/poetry', '17.4s'],
    ],
    evidence: '单仓构建步骤用时 6.3–17.4s，镜像体积 691–784 MB，依赖修补 0 次。',
    issue: flask,
  },
  S1: {
    name: '挖掘与消融',
    metric: '4/6 · 66.7%',
    mechanism:
      '1A 静态筛选跨文件提交，1B 在断网环境验证 F2P，再逐一回退单个文件与 hunk，检查测试能否捕获局部缺陷。',
    kpis: [
      ['扫描 → 静态通过', '599 → 8'],
      ['入队 → 消融通过', '6 → 4'],
      ['离线通过率', '66.7%'],
    ],
    evidence: 'Flask 回退 app.py 或 testing.py 均导致 1 条 F2P 测试失败。',
    issue: flask,
  },
  S2: {
    name: '脱敏与冻结',
    metric: '2/3 冻结',
    mechanism: '生成防泄题题面与 L1/L2/L3 盲测，使用 BranchCov-Reset 选测。正解连续 3 次零误杀后冻结。',
    kpis: [
      ['flask #6096', '16 测 · 正式冻结'],
      ['poetry #11022', '16 测 · 分桶冻结'],
      ['click #2956', 'pair < 3 · 淘汰'],
    ],
    evidence: '已跑 3 题。Click 仅有 1 个组合候选，未达到 3 个的下限，未进入断网评测。',
    issue: click,
  },
  S3: {
    name: '断网评测',
    metric: '分差 +87.5%',
    mechanism:
      '在 --network none 沙箱中运行 Agent，由宿主机双协议代理转发模型请求。按强弱模型的盲测通过率分差筛选任务。',
    kpis: [
      ['强模型', '16/16 · 100%'],
      ['弱模型', '2/16 · 12.5%'],
      ['强弱分差', '+87.5%'],
    ],
    evidence: 'Flask 强模型用时 128s，共 15 轮。两题四次试验的 infra_error 均为 0。',
    issue: flask,
  },
  S4: {
    name: '协同进化',
    metric: '逃逸率 100%→0%',
    mechanism: '离线 Oracle 四象限审计，删去脆弱测试、补齐缺口测试，再由 Agent-Free 机械门禁复核。',
    kpis: [
      ['逃逸率', trend('escape')],
      ['验证器准确率', trend('accuracy')],
      ['误杀率', '0%'],
    ],
    evidence: '两轮拦截 2/2 份缺陷补丁，正解仍通过 16/16 项盲测。',
    issue: poetry,
  },
  OUT: {
    name: '标准化交付物',
    metric: '2/2 断网复验',
    mechanism:
      '交付 Harbor 任务包、DPO 难负例与脱敏经验库。脱离流水线，在独立断网环境对基线和正解分别复验。',
    kpis: [
      ['Harbor 复验', '2/2'],
      ['DPO 难负例', '4 条 · 去重 2 对'],
      ['经验规则', '5 条 · 去重 3 条'],
    ],
    evidence: 'Flask 正式导出 task.toml，Poetry 为演化后预览包。两者均满足 base=0 / solve=1。',
    issue: flask,
  },
  verifier: {
    name: '验证器抗作弊进化',
    metric: 'Stage 4 → Stage 2',
    mechanism: '抓取逃逸补丁，离线执行 Oracle 审计，针对缺口补写单测，再回写升级 Stage 2 盲测套件。',
    kpis: [
      ['逃逸率', trend('escape')],
      ['验证器准确率', trend('accuracy')],
      ['误杀率', '0%'],
    ],
    evidence: 'Poetry 两份缺陷补丁分别仅通过 13/16、15/16 项盲测，整题均判 0 分。',
    issue: poetry,
  },
  preference: {
    name: 'DPO 难负例沉淀',
    metric: 'Stage 4 → 标准化交付物',
    mechanism:
      '将逃逸补丁 rejected 与正解 chosen 配对，按 SHA-256 内容指纹跨轮去重，沉淀 DPO 偏好对。通过机械门禁的任务进入 Harbor RL 池。',
    kpis: [
      ['原始跨轮记录', run.pairs + ' 条'],
      ['唯一偏好对', run.uniquePairs + ' 对'],
      ['指纹算法', 'SHA-256'],
    ],
    evidence: 'hard_negatives.jsonl 保存两轮记录。同一对补丁在两轮中重复出现，去重后保留 2 对。',
    issue: poetry,
  },
  mining: {
    name: '弱项定向挖题',
    metric: 'Stage 4 → Stage 1',
    status: '机制已合入 · 待压测',
    mechanism:
      '将失败模式导出为卡片，回流 Stage 1A。对命中薄弱模式的 commit 动态加权，优先挖掘同类难题。',
    kpis: [
      ['回流目标', 'Stage 1A'],
      ['待压测规模', '30 仓'],
      ['挖掘增益', '待量化'],
    ],
    evidence: '本批次仅有 3 个外部仓。4/6 是 Stage 1B 消融通过数，无法据此判断定向加权的增益。',
    issue: flask,
  },
  transfer: {
    name: '跨任务经验迁移',
    metric: '标准化交付物 → Stage 3',
    status: '脱敏入库已跑通 · 待量化',
    mechanism:
      '把不含路径、符号名的通用检查项写入 experience_bank.jsonl，盲注入 Stage 3 新任务 Solver。',
    kpis: [
      ['L1–L3 入库', run.rules.length + ' 条'],
      ['唯一规则', run.uniqueRules + ' 条'],
      ['迁移增益', '待 A/B 量化'],
    ],
    evidence: '脱敏规则已入库。需在 held_out_eval 比较有无经验注入的结果，量化跨任务迁移增益。',
    bank: true,
  },
}

export const events = [
  'Stage 0 · 3 个外部仓全部建通',
  'Stage 1 · 4/6 通过断网消融',
  'Stage 2 · flask #6096 盲测冻结',
  'Stage 3 · flask #6096 分差 +87.5%',
  'Stage 4 · poetry #11022 逃逸率降至 50%',
  'Stage 4 · poetry #11022 逃逸率降至 0%',
]
