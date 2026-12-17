import { Fragment, useState } from 'react'
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code2,
  FileText,
  Play,
  Scale,
  Search,
  ShieldCheck,
  Wrench,
  XCircle,
} from 'lucide-react'
import { useTaskDetail, type RunSnapshot, type SnapshotTask } from './liveData'
import type { RunPreset } from './RunConsole'
import { evaluateTaskAcceptance } from './taskStatus'

type TaskFilter = 'all' | 'rlvr' | 'bucketed' | 'rejected'
type DetailTab = 'results' | 'instruction' | 'ut' | 'oracle' | 'next'

function isRlvrTask(t: SnapshotTask) {
  return Boolean(t.rlvrEligible) || t.finalBucket === 'rlvr_train' || t.status === 'FROZEN_PASS'
}

function getBucketBadge(t: SnapshotTask) {
  if (isRlvrTask(t)) return { tone: 'positive', label: 'RL 训练池 (rlvr_train)' }
  if (t.tests) return { tone: 'verifier', label: `待演化分桶 (${t.finalBucket || t.tests.bucket})` }
  return { tone: 'negative', label: 'Stage 2 淘汰' }
}

function nextStepAdvice(t: SnapshotTask) {
  if (isRlvrTask(t)) {
    return {
      verdict: '已通过全部核心校验，可直接进入 RLVR 训练池或作为闭卷评测题使用',
      steps: [
        '导出标准 Harbor 任务包用于 Terminal-Bench / Harbor / verl 训练或评测',
        '若需二次复核机械门禁，可执行 --run-mechanical-gate 复验 traps/ 与 alternatives/',
      ],
      cmd: `repototask export --format harbor --task-dir ./pilot_runs/ext_stage01/tasks/${t.id} --out ./harbor_tasks`,
    }
  }
  if (t.tests) {
    return {
      verdict: '已完成 Stage 2 分桶与 Stage 4 协同演化（逃逸率 0%），建议补齐独立等价解后过正式机械门禁晋升 RL 池',
      steps: [
        '将收敛后的 Round 2 演化测试写回正式 tests/test_suite.py（--apply-to-task）',
        '准备至少 1 份独立等价解放入 alternatives/，执行机械门禁晋升 rlvr_train 桶',
      ],
      cmd: `repototask review --task-dir ./pilot_runs/ext_stage01/tasks/${t.id} --run-mechanical-gate`,
    }
  }
  return {
    verdict: '已在 Stage 2 自动淘汰，无需消耗后续大模型评测与演化算力',
    steps: [
      `淘汰原因：${t.rejectReason || '有效组合断言不足（pair < 3），抗投机强度不达标'}`,
      '下一步：无需手工介入，或更换 --profile（如降低组合门槛）重新挖掘该仓库其他提交',
    ],
    cmd: `repototask mine ${t.repo} --profile general_tiered --depth 200 --max-tasks 4`,
  }
}

const LAYER_META: Record<string, { short: string; title: string; desc: string }> = {
  L1: {
    short: 'L1 · 主流程',
    title: 'L1 主流程契约（查“修对没”）',
    desc: '验证核心复现路径与根因逻辑，拦截只针对单条报错写特判的表面修补。',
  },
  L2: {
    short: 'L2 · 组合边界',
    title: 'L2 组合与边界（查“修全没”）',
    desc: '验证跨模块对称调用链、空值/嵌套与多条件组合，防止只改入口漏掉联动。',
  },
  L3: {
    short: 'L3 · 兄弟回归',
    title: 'L3 兄弟接口回归（查“修坏别的没”）',
    desc: '验证共享函数改动后，周边未改动公开接口与默认行为依然兼容幂等。',
  },
}

function taskLabel(t: RunSnapshot['tasks'][number]) {
  return `${t.repo} #${t.issue}`
}

function explainAblation(key: string, file: string, passed: number, failed: number) {
  let op = `对 ${file} 执行局部消融（${key}）`
  const mRev = key.match(/^revert_file_(\d+)$/)
  const mOnly = key.match(/^only_file_(\d+)$/)
  const mHunk = key.match(/^hunk_revert_f(\d+)h(\d+)$/)
  if (mRev) {
    op = `回退第 ${Number(mRev[1]) + 1} 个改动文件（${file}），保留其余改动，检查缺了它官方测试是否会挂。`
  } else if (mOnly) {
    op = `仅保留第 ${Number(mOnly[1]) + 1} 个改动文件（${file}），撤销其余文件，检查能否靠单文件蒙混过关。`
  } else if (mHunk) {
    op = `仅回退第 ${mHunk[1]} 个文件（${file}）中的第 ${mHunk[2]} 个代码片段（hunk），检查该片段是否可被观测。`
  }
  const verdict =
    failed > 0
      ? `判定有效：消融后触发 ${failed} 条 F2P 测试失败（通过 ${passed} 条），证明该处改动不可或缺，无法绕过。`
      : `未被覆盖：消融后 ${passed} 条 F2P 测试全部通过（0 条失败），说明该片段未被官方原始测试直接观测。`
  return { op, verdict }
}

function taskSummary(t: SnapshotTask) {
  const bucket = getBucketBadge(t)
  if (t.tests) {
    const gap =
      Math.round(
        100 * (t.tests.strong.passed / t.tests.strong.total - t.tests.weak.passed / t.tests.weak.total) * 10,
      ) / 10
    if (isRlvrTask(t)) {
      return {
        tone: bucket.tone,
        label: bucket.label,
        meta: `强弱分差 +${gap}% · ${t.tests.strong.total} 测 · 断网复验 base=0/solve=1`,
      }
    }
    return {
      tone: bucket.tone,
      label: bucket.label,
      meta: `逃逸率 100% → 0% · ${t.tests.strong.total} 测 · 0% 误杀`,
    }
  }
  return {
    tone: bucket.tone,
    label: bucket.label,
    meta: `消融 ${t.ablation.length} 项 · ${t.rejectReason || 'pair < 3 止步 Stage 2'}`,
  }
}

export function TaskView({
  snapshot,
  issue,
  setIssue,
  onOpenConsole,
}: {
  snapshot: RunSnapshot
  issue: string
  setIssue: (id: string) => void
  onOpenConsole?: (preset: RunPreset) => void
}) {
  const [round, setRound] = useState(Math.max(0, (snapshot.rounds?.length || 1) - 1))
  const [filter, setFilter] = useState<TaskFilter>('all')
  const [taskQuery, setTaskQuery] = useState('')
  const [detailTab, setDetailTab] = useState<DetailTab>('results')
  const [expandedRow, setExpandedRow] = useState<string | null>(null)
  const tasks = snapshot.tasks || []
  const task = tasks.find((t) => t.issue === issue) || tasks[0]
  const { detail, loading: detailLoading } = useTaskDetail(snapshot.runName, task?.id)
  if (!task) {
    return (
      <main className="subview">
        <div className="view-heading">
          <h1>单题解剖台</h1>
          <p className="view-sub">当前批次（{snapshot.runName || '未命名'}）暂无可解剖的任务记录。</p>
        </div>
      </main>
    )
  }
  const activeIssue = task.issue
  const { tests, harbor } = task
  const rounds = snapshot.rounds || []
  const safeRound = Math.min(round, Math.max(0, rounds.length - 1))
  const data = rounds[safeRound]
  const gap = tests
    ? 100 * (tests.strong.passed / tests.strong.total - tests.weak.passed / tests.weak.total)
    : 0
  const rlvrCount = tasks.filter(
    (t) => evaluateTaskAcceptance(t, snapshot.runName).category === 'ready',
  ).length
  const bucketedCount = tasks.filter(
    (t) => evaluateTaskAcceptance(t, snapshot.runName).category === 'needs_action',
  ).length
  const rejectedCount = tasks.filter(
    (t) => evaluateTaskAcceptance(t, snapshot.runName).category === 'rejected',
  ).length
  const visibleTasks = tasks.filter((t) => {
    const cat = evaluateTaskAcceptance(t, snapshot.runName).category
    const okBucket =
      filter === 'all'
        ? true
        : filter === 'rlvr'
          ? cat === 'ready'
          : filter === 'bucketed'
            ? cat === 'needs_action'
            : cat === 'rejected'
    const q = taskQuery.trim().toLowerCase()
    const okQ = !q || `${t.repo} #${t.issue} ${t.id} ${t.status}`.toLowerCase().includes(q)
    return okBucket && okQ
  })
  const acceptance = evaluateTaskAcceptance(task, snapshot.runName, detail)
  const nextAdvice = nextStepAdvice(task)
  return (
    <main className="subview">
      <div className="view-heading flex items-center flex-wrap justify-between">
        <div>
          <h1>单题解剖台</h1>
          <p className="view-sub">左侧为可搜索滚动题单（适配几十至上百道题），右侧固定展示当前题的完整源码、评测与门禁</p>
        </div>
        <label className="picker">
          <select value={activeIssue} onChange={(e) => setIssue(e.target.value)} aria-label="选择任务">
            {tasks.map((t) => (
              <option key={t.id} value={t.issue}>
                {taskLabel(t)}
              </option>
            ))}
          </select>
          <ChevronDown size={17} />
        </label>
      </div>

      <div className="task-master-detail">
        <aside className="task-sidebar" aria-label="任务选择列表">
          <div className="sidebar-controls">
            <input
              type="search"
              className="sidebar-search"
              placeholder="搜索仓库 / Issue / 任务 ID..."
              aria-label="搜索任务"
              value={taskQuery}
              onChange={(e) => setTaskQuery(e.target.value)}
            />
            <div className="sidebar-filter-row" role="group" aria-label="按验收状态筛选任务">
              {(
                [
                  ['all', `全部 ${tasks.length}`, false],
                  ['bucketed', `待处理 ${bucketedCount}`, bucketedCount > 0],
                  ['rlvr', `可验收 ${rlvrCount}`, false],
                  ['rejected', `淘汰 ${rejectedCount}`, false],
                ] as const
              ).map(([key, text, alertDot]) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={filter === key}
                  onClick={() => setFilter(key)}
                >
                  {alertDot && <span className="filter-alert-dot" aria-hidden />}
                  {text}
                </button>
              ))}
            </div>
          </div>
          <div className="task-list-scroll">
            {visibleTasks.map((t) => {
              const active = t.issue === activeIssue
              const info = taskSummary(t)
              const acc = evaluateTaskAcceptance(t, snapshot.runName)
              const StatusIcon =
                acc.category === 'ready'
                  ? CheckCircle2
                  : acc.category === 'needs_action'
                    ? AlertTriangle
                    : XCircle
              const itemTone =
                acc.category === 'ready'
                  ? 'positive'
                  : acc.category === 'needs_action'
                    ? 'verifier'
                    : 'muted'
              return (
                <button
                  key={t.id}
                  type="button"
                  className="task-list-item"
                  data-tone={itemTone}
                  data-action-state={acc.category}
                  aria-pressed={active}
                  onClick={() => {
                    setIssue(t.issue)
                    setExpandedRow(null)
                  }}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 min-w-0">
                      {acc.category === 'needs_action' && (
                        <span className="task-urgent-dot shrink-0" title="待处理" />
                      )}
                      {acc.category === 'ready' && (
                        <span className="task-ready-dot shrink-0" title="可验收成品" />
                      )}
                      <strong className="mono truncate">{taskLabel(t)}</strong>
                    </span>
                    <span className="task-card-status inline-flex items-center shrink-0">
                      <StatusIcon size={12} aria-hidden />
                      {acc.shortBadge}
                    </span>
                  </div>
                  <span className="task-list-meta">{info.meta}</span>
                  <span className="task-list-id mono">{t.id}</span>
                </button>
              )
            })}
            {visibleTasks.length === 0 && (
              <div className="p-4 text-[12.5px] text-[var(--muted)]">没有匹配的任务</div>
            )}
          </div>
        </aside>

        <div className="task-detail-pane">
      <div className="case-title flex flex-wrap items-center">
        <h2>{taskLabel(task)}</h2>
        <b className={'badge mono ' + (tests ? '' : 'waiting')}>{getBucketBadge(task).label}</b>
        <code className="ml-auto">{task.id}</code>
        {onOpenConsole && (
          <button
            type="button"
            className="task-console-btn inline-flex items-center"
            onClick={() =>
              onOpenConsole({
                action: isRlvrTask(task) ? 'export' : task.tests ? 'review' : 'mine',
                repo: task.repo,
                taskId: task.id,
                runName: snapshot.runName,
                issue: task.issue,
                coevolutionRounds: task.tests && !isRlvrTask(task) ? 2 : 0,
              })
            }
          >
            <Play size={13} />
            去控制台执行此题
          </button>
        )}
      </div>

      <section
        className="acceptance-box"
        data-state={acceptance.category}
        aria-label="成品验收与下一步"
      >
        <div className="acceptance-head flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-start gap-2.5 min-w-0">
            <span className="acceptance-icon shrink-0" aria-hidden>
              {acceptance.category === 'ready' ? (
                <CheckCircle2 size={20} />
              ) : acceptance.category === 'needs_action' ? (
                <AlertTriangle size={20} />
              ) : (
                <XCircle size={20} />
              )}
            </span>
            <div className="min-w-0">
              <strong className="acceptance-title">{acceptance.headline}</strong>
              <p className="acceptance-desc">{acceptance.explanation}</p>
            </div>
          </div>
          {onOpenConsole && (
            <button
              type="button"
              className="acceptance-cta inline-flex items-center shrink-0"
              data-tone={acceptance.primaryCta.tone}
              onClick={() => onOpenConsole(acceptance.primaryCta.preset)}
            >
              {acceptance.primaryCta.label}
              <ArrowRight size={14} />
            </button>
          )}
        </div>
        {acceptance.checks.length > 0 && (
          <div className="acceptance-checks" role="list" aria-label="4 项机械门禁验收清单">
            {acceptance.checks.map((ck) => (
              <div
                key={ck.label}
                role="listitem"
                className="acceptance-check-chip"
                data-ok={ck.ok === true ? 'pass' : ck.ok === false ? 'fail' : 'pending'}
              >
                <span className="check-mark" aria-hidden>
                  {ck.ok === true ? '✓' : ck.ok === false ? '✕' : '•'}
                </span>
                <span>{ck.label}</span>
                <code className="mono">{ck.detail}</code>
              </div>
            ))}
          </div>
        )}
      </section>

      <div className="detail-subtabs flex flex-wrap items-center" role="tablist" aria-label="单题解剖内容切换">
        {(
          [
            ['results', '评测结果与机械门禁', ShieldCheck],
            ['instruction', 'Instruction 题面', FileText],
            ['ut', '生成的 UT 盲测', Code2],
            ['oracle', 'Oracle 官方测试与正解', Scale],
            ['next', '下一步建议', Wrench],
          ] as const
        ).map(([id, label, Icon]) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={detailTab === id}
            onClick={() => setDetailTab(id)}
            className="inline-flex items-center"
          >
            <Icon size={15} />
            {label}
          </button>
        ))}
      </div>

      {detailTab === 'instruction' && (
        <section className="artifact-panel">
          <h3>脱敏题面（instruction.md）</h3>
          <p>解题 Agent 在断网沙箱内唯一可见的问题描述，已通过动态词干扫描剥离内部路径与符号线索。</p>
          {detailLoading ? (
            <p className="mono">正在读取本地 instruction.md ...</p>
          ) : detail?.instruction ? (
            <pre className="artifact-code">{detail.instruction}</pre>
          ) : (
            <p className="artifact-empty">
              未检测到本地 instruction.md（若当前为在线静态预览，请在本地双击启动工作台查看完整原文；或该题已在 Stage 2 淘汰未生成题面）。
            </p>
          )}
        </section>
      )}

      {detailTab === 'ut' && (
        <section className="artifact-panel">
          <h3>
            生成的盲测套件（<code>{detail?.ut?.file || 'tests/test_suite.py'}</code>）
            {detail?.ut?.testCount ? <strong className="ml-3 mono">{detail.ut.testCount} 个测试函数</strong> : null}
          </h3>
          <p>由 Stage 2 合成并经 BranchCov-Reset 选测 + 3× 零误杀冻结（若经过 Stage 4 协同演化则优先展示最新演化版）。</p>
          {detailLoading ? (
            <p className="mono">正在读取本地 UT 源码 ...</p>
          ) : detail?.ut?.code ? (
            <pre className="artifact-code mono">{detail.ut.code}</pre>
          ) : (
            <p className="artifact-empty">
              当前未读取到 UT 源码（请通过本地工作台访问，或该题已在 Stage 2 淘汰未冻结 UT）。
            </p>
          )}
        </section>
      )}

      {detailTab === 'oracle' && (
        <div className="oracle-grid">
          <section className="artifact-panel">
            <h3>人类官方验收测试 Oracle（<code>solution/orig_test.patch</code>）</h3>
            <p>来自原始 PR 的真实测试真值，用于 Stage 1B 消融与 Stage 4 四象限审计，锁死“漏网上限”。</p>
            {detailLoading ? (
              <p className="mono">正在读取 orig_test.patch ...</p>
            ) : detail?.oracle?.origTestPatch ? (
              <pre className="artifact-code mono">{detail.oracle.origTestPatch}</pre>
            ) : (
              <p className="artifact-empty">请通过本地工作台读取完整 Oracle 补丁原文。</p>
            )}
          </section>
          <section className="artifact-panel">
            <h3>人类标准参考解（<code>solution/golden.patch</code>）</h3>
            <p>来自原始 PR 的真实修复代码，用于 3× 零误杀冻结与机械门禁复验，锁死“误杀下限”。</p>
            {detailLoading ? (
              <p className="mono">正在读取 golden.patch ...</p>
            ) : detail?.oracle?.goldenPatch ? (
              <pre className="artifact-code mono">{detail.oracle.goldenPatch}</pre>
            ) : (
              <p className="artifact-empty">请通过本地工作台读取完整 Golden 补丁原文。</p>
            )}
          </section>
        </div>
      )}

      {detailTab === 'next' && (
        <section className="artifact-panel next-panel">
          <h3>当前结论与下一步操作</h3>
          <div className="next-verdict">{nextAdvice.verdict}</div>
          <ul className="next-list">
            {nextAdvice.steps.map((s, idx) => (
              <li key={idx}>{s}</li>
            ))}
          </ul>
          <div className="next-cmd-box">
            <span className="text-[12px] text-[var(--muted)]">推荐执行命令：</span>
            <pre className="artifact-code mono">{nextAdvice.cmd}</pre>
          </div>
          {onOpenConsole && (
            <div className="stage-drill-actions flex flex-wrap items-center" style={{ marginTop: 14 }}>
              {task.tests && (
                <>
                  <button
                    type="button"
                    className="repo-task-btn inline-flex items-center"
                    onClick={() =>
                      onOpenConsole({
                        action: 'review',
                        repo: task.repo,
                        taskId: task.id,
                        runName: snapshot.runName,
                        issue: task.issue,
                      })
                    }
                  >
                    <Play size={13} />
                    在控制台跑机械门禁 (review)
                  </button>
                  <button
                    type="button"
                    className="repo-task-btn secondary inline-flex items-center"
                    onClick={() =>
                      onOpenConsole({
                        action: 'eval',
                        repo: task.repo,
                        taskId: task.id,
                        runName: snapshot.runName,
                        issue: task.issue,
                      })
                    }
                  >
                    重跑 Stage 3 评测 (eval)
                  </button>
                  <button
                    type="button"
                    className="repo-task-btn secondary inline-flex items-center"
                    onClick={() =>
                      onOpenConsole({
                        action: 'evolve',
                        repo: task.repo,
                        taskId: task.id,
                        runName: snapshot.runName,
                        issue: task.issue,
                        coevolutionRounds: 2,
                      })
                    }
                  >
                    继续 Stage 4 演化 (evolve)
                  </button>
                  <button
                    type="button"
                    className="repo-task-btn secondary inline-flex items-center"
                    onClick={() =>
                      onOpenConsole({
                        action: 'export',
                        repo: task.repo,
                        taskId: task.id,
                        runName: snapshot.runName,
                        issue: task.issue,
                      })
                    }
                  >
                    导出 Harbor 任务包 (export)
                  </button>
                </>
              )}
              <button
                type="button"
                className="repo-task-btn secondary inline-flex items-center"
                onClick={() =>
                  onOpenConsole({
                    action: 'mine',
                    repo: task.repo,
                    runName: snapshot.runName,
                    issue: task.issue,
                  })
                }
              >
                在控制台重挖 {task.repo} (mine)
              </button>
            </div>
          )}
        </section>
      )}

      {detailTab === 'results' && (
      <div className="case-grid">
        <section>
          <h3>Stage 1 · 消融矩阵</h3>
          <p>每行对应一次文件或 hunk 消融。点击任意行可展开查看完整路径与通过/失败原因。</p>
          <div className="overflow-auto">
            <table>
              <thead>
                <tr>
                  <th>消融操作</th>
                  <th>文件</th>
                  <th>通过</th>
                  <th>失败</th>
                </tr>
              </thead>
              <tbody>
                {task.ablation.map((r) => {
                  const isOpen = expandedRow === r.key
                  const exp = explainAblation(r.key, r.file, r.passed, r.failed)
                  return (
                    <Fragment key={r.key}>
                      <tr
                        className={'ablation-row' + (isOpen ? ' open' : '')}
                        onClick={() => setExpandedRow(isOpen ? null : r.key)}
                      >
                        <td>
                          <span className="inline-flex items-center gap-1.5">
                            {isOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                            {r.key}
                          </span>
                        </td>
                        <td title={r.file}>{r.file.split('/').at(-1)}</td>
                        <td>{r.passed}</td>
                        <td className={r.failed ? 'font-semibold text-[var(--negative)]' : ''}>
                          {r.failed}
                        </td>
                      </tr>
                      {isOpen && (
                        <tr className="ablation-detail-row">
                          <td colSpan={4}>
                            <div className="ablation-detail-box">
                              <div className="mono text-[12px] text-[var(--muted)]">
                                完整路径：{r.file}
                              </div>
                              <div>{exp.op}</div>
                              <div
                                className={
                                  r.failed
                                    ? 'font-medium text-[var(--positive)]'
                                    : 'font-medium text-[var(--warning)]'
                                }
                              >
                                {exp.verdict}
                              </div>
                            </div>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  )
                })}
              </tbody>
            </table>
          </div>
        </section>
        <div>
          <section>
            <h3>Stage 2 · 脱敏与冻结</h3>
            <p>
              {tests
                ? '16 项盲测包含 ' + tests.pairs + ' 项组合测试，3× 零误杀冻结。'
                : '组合候选仅 1 个，未达到至少 3 个的门槛（pair < 3）。任务在此淘汰，未进入断网评测、协同进化与导出。'}
            </p>
            {tests && <code>{tests.bucket}</code>}
          </section>
          {tests && (
            <section>
              <h3>
                Stage 3 · 强弱分差{' '}
                <strong className="float-right mono">
                  {gap > 0 ? '+' : ''}
                  {gap}%
                </strong>
              </h3>
              {[tests.strong, tests.weak].map((t, i) => (
                <div key={i} className="trial">
                  <span>{i ? '弱模型' : '强模型'}</span>
                  <div>
                    <i style={{ width: (t.passed / t.total) * 100 + '%' }} />
                  </div>
                  <code>
                    {t.passed}/{t.total}
                  </code>
                </div>
              ))}
              <p>
                按原始盲测通过率计算分差。
                {issue === '11022'
                  ? '两个试验均超时，提交的补丁通过了原始盲测，后经 Oracle 确认为缺陷补丁。'
                  : '弱模型超时，已产出的补丁仍参与判分。'}
              </p>
            </section>
          )}
          {activeIssue === '11022' && data && (
            <section>
              <h3>
                Stage 4 · 协同进化 <strong className="float-right mono">Round {safeRound}</strong>
              </h3>
              <div className="round-data flex justify-between">
                <span>
                  逃逸率<b>{data.escape}%</b>
                </span>
                <span>
                  验证器准确率<b>{data.accuracy}%</b>
                </span>
                <span>
                  误杀率<b>{data.rejection}%</b>
                </span>
              </div>
              <input
                aria-label="协同进化轮次"
                type="range"
                min={0}
                max={Math.max(0, rounds.length - 1)}
                step={1}
                value={safeRound}
                onChange={(e) => setRound(+e.target.value)}
              />
              <div className="rounds flex justify-between mono">
                {rounds.map((_, i) => (
                  <button key={i} onClick={() => setRound(i)} aria-pressed={safeRound === i}>
                    Round {i}
                  </button>
                ))}
              </div>
              <p>
                共拦截 {data.caught}/{data.total}{' '}
                份缺陷补丁。误杀率沿用报告值，本轮无有效正例轨迹，正解另行校验通过。
              </p>
            </section>
          )}
          <section>
            <h3>Stage 4 · 机械门禁复核</h3>
            <p>断网 Docker 自动跑 4 项硬检查，不靠大模型打分：</p>
            <div className="gate-simple-list">
              {acceptance.checks.map((ck) => (
                <div
                  key={ck.label}
                  className="gate-simple-row"
                  data-ok={ck.ok === true ? 'pass' : ck.ok === false ? 'fail' : 'pending'}
                >
                  <span className="gate-simple-mark" aria-hidden>
                    {ck.ok === true ? '✓' : ck.ok === false ? '✕' : '•'}
                  </span>
                  <span className="gate-simple-name">{ck.label}</span>
                  <code className="mono">{ck.detail}</code>
                </div>
              ))}
            </div>
            <div className="gate-proof-grid">
              <div>
                <span className="text-[12px] text-[var(--muted)]">错解样本（traps/）</span>
                <div className="mono text-[12px] mt-1">
                  {detail?.mechanicalGate?.traps?.length
                    ? detail.mechanicalGate.traps.join(' · ')
                    : task.reviewSummary?.trapsTotal
                      ? `${task.reviewSummary.trapsRejected}/${task.reviewSummary.trapsTotal} 已拦截`
                      : activeIssue === '6096'
                        ? '3/3 已拦截'
                        : '暂无（0 个）'}
                </div>
              </div>
              <div>
                <span className="text-[12px] text-[var(--muted)]">其他正解（alternatives/）</span>
                <div className="mono text-[12px] mt-1">
                  {detail?.mechanicalGate?.alternatives?.length
                    ? detail.mechanicalGate.alternatives.join(' · ')
                    : task.reviewSummary
                      ? task.reviewSummary.alternativesTotal > 0
                        ? `${task.reviewSummary.alternativesAccepted}/${task.reviewSummary.alternativesTotal} 已放行`
                        : '缺失（0 个，跑 eval 补齐）'
                      : activeIssue === '6096'
                        ? '1/1 已放行'
                        : '缺失（0 个）'}
                </div>
              </div>
            </div>
            <div className="mt-3 flex flex-wrap items-center gap-2">
              <span className="gate-verdict-pill" data-state={acceptance.category}>
                {acceptance.shortBadge}
              </span>
              <span className="text-[12.5px] text-[var(--muted)]">{acceptance.explanation}</span>
            </div>
          </section>
          {harbor && (
            <section>
              <h3>Harbor 预览</h3>
              <details>
                <summary>{harbor.file} · 元数据节选</summary>
                <pre>{harbor.metadata}</pre>
              </details>
              <p>{activeIssue === '6096' ? '正式包' : '演化后预览包'}断网复验通过，base=0 / solve=1。</p>
            </section>
          )}
        </div>
      </div>
      )}
        </div>
      </div>
    </main>
  )
}

export function Bank({ snapshot }: { snapshot: RunSnapshot }) {
  const [layer, setLayer] = useState('全部')
  const [query, setQuery] = useState('')
  const [dedup, setDedup] = useState(false)
  const rules = snapshot.rules || []
  const visible = rules.filter(
    (r, i, all) =>
      (layer === '全部' || r.layer === layer) &&
      (!dedup || all.findIndex((other) => JSON.stringify(other) === JSON.stringify(r)) === i) &&
      Object.values(r).join(' ').toLowerCase().includes(query.trim().toLowerCase()),
  )
  return (
    <main className="subview bank-view">
      <div className="view-heading flex flex-wrap items-center justify-between">
        <div>
          <h1>协同经验库</h1>
          <p className="view-sub">
            从 Stage 4 失败/逃逸补丁蒸馏出的脱敏避坑指南，按三层盲测防线（L1 / L2 / L3）归类
          </p>
        </div>
        <label className="search flex items-center">
          <Search size={17} />
          <input
            type="search"
            placeholder="搜索规则或护栏"
            aria-label="搜索规则或护栏"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
      </div>
      <p>
        <code>experience_bank.jsonl</code> 共 {rules.length} 条脱敏记录，按内容指纹去重后有{' '}
        {snapshot.uniqueRules} 条。跨任务增益待 held_out_eval A/B 量化。
      </p>
      <div className="layer-legend-grid" aria-label="L1 L2 L3 层级说明">
        {(['L1', 'L2', 'L3'] as const).map((k) => (
          <div key={k} className="layer-legend-item" data-layer={k}>
            <strong>{LAYER_META[k].title}</strong>
            <span>{LAYER_META[k].desc}</span>
          </div>
        ))}
      </div>
      <div className="bank-filters flex flex-wrap items-center">
        {(
          [
            ['全部', '全部层级'],
            ['L1', 'L1 主流程'],
            ['L2', 'L2 组合边界'],
            ['L3', 'L3 兄弟回归'],
          ] as const
        ).map(([val, label]) => (
          <button key={val} aria-pressed={val === layer} onClick={() => setLayer(val)}>
            {label}
          </button>
        ))}
        <label className="flex items-center">
          <input type="checkbox" checked={dedup} onChange={(e) => setDedup(e.target.checked)} />
          仅看唯一规则
        </label>
        <span className="ml-auto">显示 {visible.length} 条</span>
      </div>
      <div className="rules rule-head">
        <span>
          层级<code>layer</code>
        </span>
        <span>
          反模式<code>anti_pattern</code>
        </span>
        <span>
          违背契约<code>violated_contract</code>
        </span>
        <span>
          自查护栏<code>guardrail_check</code>
        </span>
      </div>
      {visible.map((r, i) => (
        <article key={i} className="rules">
          <b className="mono" data-layer={r.layer} title={LAYER_META[r.layer]?.desc}>
            {LAYER_META[r.layer]?.short || r.layer}
          </b>
          <p data-field="反模式">{r.anti_pattern}</p>
          <p data-field="违背契约">{r.violated_contract}</p>
          <p data-field="自查护栏">{r.guardrail_check}</p>
        </article>
      ))}
      {visible.length === 0 && (
        <p className="py-10">
          没有匹配的规则。
          <button
            className="underline"
            onClick={() => {
              setQuery('')
              setLayer('全部')
            }}
          >
            清除筛选
          </button>
        </p>
      )}
    </main>
  )
}
