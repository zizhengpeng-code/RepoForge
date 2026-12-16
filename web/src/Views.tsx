import { useState } from 'react'
import { CheckCircle2, ChevronDown, Search, Sparkles, XCircle } from 'lucide-react'
import run from './snapshot.json'
import { issueLabel } from './network'

type TaskFilter = 'all' | 'frozen' | 'rejected'

function taskSummary(t: (typeof run.tasks)[number]) {
  if (t.issue === '6096') {
    const gap = t.tests
      ? 100 * (t.tests.strong.passed / t.tests.strong.total - t.tests.weak.passed / t.tests.weak.total)
      : 0
    return {
      tone: 'positive',
      label: '晋升 RL 池',
      meta: `强弱分差 +${gap}% · ${t.tests?.strong.total ?? 16} 测 · 断网复验`,
    }
  }
  if (t.issue === '11022') {
    return {
      tone: 'verifier',
      label: '演化收敛 R2',
      meta: `逃逸率 100% → 0% · ${t.tests?.strong.total ?? 16} 测 · 0% 误杀`,
    }
  }
  return {
    tone: 'negative',
    label: '门禁淘汰',
    meta: `消融 ${t.ablation.length} 项 · pair < 3 止步 Stage 2`,
  }
}

export function TaskView({ issue, setIssue }: { issue: string; setIssue: (id: string) => void }) {
  const [round, setRound] = useState(2)
  const [filter, setFilter] = useState<TaskFilter>('all')
  const task = run.tasks.find((t) => t.issue === issue)!
  const { tests, harbor } = task
  const data = run.rounds[round]
  const gap = tests
    ? 100 * (tests.strong.passed / tests.strong.total - tests.weak.passed / tests.weak.total)
    : 0
  const frozenCount = run.tasks.filter((t) => Boolean(t.tests)).length
  const rejectedCount = run.tasks.length - frozenCount
  const visibleTasks = run.tasks.filter((t) =>
    filter === 'all' ? true : filter === 'frozen' ? Boolean(t.tests) : !t.tests,
  )
  return (
    <main className="subview">
      <div className="view-heading flex items-center flex-wrap justify-between">
        <div>
          <h1>单题解剖台</h1>
          <p className="view-sub">点击下方任意任务卡片切换解剖对象，支持按冻结状态筛选</p>
        </div>
        <div className="task-heading-controls flex flex-wrap items-center">
          <div className="task-filter-pills flex items-center" role="group" aria-label="按状态筛选任务">
            {(
              [
                ['all', `全部 (${run.tasks.length})`],
                ['frozen', `已冻结 (${frozenCount})`],
                ['rejected', `已淘汰 (${rejectedCount})`],
              ] as const
            ).map(([key, text]) => (
              <button
                key={key}
                type="button"
                aria-pressed={filter === key}
                onClick={() => setFilter(key)}
              >
                {text}
              </button>
            ))}
          </div>
          <label className="picker">
            <select value={issue} onChange={(e) => setIssue(e.target.value)} aria-label="选择任务">
              {run.tasks.map((t) => (
                <option key={t.id} value={t.issue}>
                  {issueLabel(t.issue)}
                </option>
              ))}
            </select>
            <ChevronDown size={17} />
          </label>
        </div>
      </div>

      <section className="task-selector-rail" aria-label="任务选择列表">
        {visibleTasks.map((t) => {
          const active = t.issue === issue
          const info = taskSummary(t)
          const StatusIcon =
            info.tone === 'positive'
              ? CheckCircle2
              : info.tone === 'verifier'
                ? Sparkles
                : XCircle
          return (
            <button
              key={t.id}
              type="button"
              className="task-card"
              data-tone={info.tone}
              aria-pressed={active}
              onClick={() => setIssue(t.issue)}
            >
              <div className="task-card-top flex items-center justify-between">
                <span className="task-card-status inline-flex items-center">
                  <StatusIcon size={14} aria-hidden />
                  {info.label}
                </span>
                {active && <span className="task-card-current">当前检视</span>}
              </div>
              <strong className="task-card-title mono">{issueLabel(t.issue)}</strong>
              <span className="task-card-meta">{info.meta}</span>
              <div className="task-card-foot flex items-center justify-between mono">
                <span>{t.id}</span>
                <span>{t.status}</span>
              </div>
            </button>
          )
        })}
      </section>

      <div className="case-title flex flex-wrap items-center">
        <h2>{issueLabel(issue)}</h2>
        <b className={'badge mono ' + (tests ? '' : 'waiting')}>{task.status}</b>
        <code className="ml-auto">{task.id}</code>
      </div>
      <div className="case-grid">
        <section>
          <h3>Stage 1 · 消融矩阵</h3>
          <p>每行对应一次文件或 hunk 消融，列出 F2P 测试的通过和失败数。</p>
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
                {task.ablation.map((r) => (
                  <tr key={r.key}>
                    <td>{r.key}</td>
                    <td title={r.file}>{r.file.split('/').at(-1)}</td>
                    <td>{r.passed}</td>
                    <td className={r.failed ? 'font-semibold text-[var(--negative)]' : ''}>
                      {r.failed}
                    </td>
                  </tr>
                ))}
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
          {issue === '11022' && (
            <section>
              <h3>
                Stage 4 · 协同进化 <strong className="float-right mono">Round {round}</strong>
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
                max={2}
                step={1}
                value={round}
                onChange={(e) => setRound(+e.target.value)}
              />
              <div className="rounds flex justify-between mono">
                {run.rounds.map((_, i) => (
                  <button key={i} onClick={() => setRound(i)} aria-pressed={round === i}>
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
          {issue === '6096' && (
            <section>
              <h3>Stage 4 · 机械门禁</h3>
              <p>3/3 个陷阱补丁被拦截，1/1 个等价正解放行。</p>
              <code>PROMOTE_TO_RL_POOL</code>
            </section>
          )}
          {harbor && (
            <section>
              <h3>Harbor 预览</h3>
              <details>
                <summary>{harbor.file} · 元数据节选</summary>
                <pre>{harbor.metadata}</pre>
              </details>
              <p>{issue === '6096' ? '正式包' : '演化后预览包'}断网复验通过，base=0 / solve=1。</p>
            </section>
          )}
        </div>
      </div>
    </main>
  )
}

export function Bank() {
  const [layer, setLayer] = useState('全部')
  const [query, setQuery] = useState('')
  const [dedup, setDedup] = useState(false)
  const visible = run.rules.filter(
    (r, i, all) =>
      (layer === '全部' || r.layer === layer) &&
      (!dedup || all.findIndex((other) => JSON.stringify(other) === JSON.stringify(r)) === i) &&
      Object.values(r).join(' ').toLowerCase().includes(query.trim().toLowerCase()),
  )
  return (
    <main className="subview bank-view">
      <div className="view-heading flex flex-wrap items-center justify-between">
        <h1>协同经验库</h1>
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
        <code>experience_bank.jsonl</code> 共 {run.rules.length} 条脱敏记录，按内容指纹去重后有{' '}
        {run.uniqueRules} 条。跨任务增益待 held_out_eval A/B 量化。
      </p>
      <div className="bank-filters flex flex-wrap items-center">
        {['全部', 'L1', 'L2', 'L3'].map((l) => (
          <button key={l} aria-pressed={l === layer} onClick={() => setLayer(l)}>
            {l}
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
          <b className="mono" data-layer={r.layer}>
            {r.layer}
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
