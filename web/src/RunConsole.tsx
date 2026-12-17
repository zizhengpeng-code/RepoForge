import { useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  KeyRound,
  Play,
  RefreshCw,
  Square,
  Terminal,
  XCircle,
} from 'lucide-react'
import { parseRunReceipt } from './taskStatus'

interface DoctorData {
  python: { ok: boolean; version: string }
  docker: { ok: boolean; baseImageReady: boolean }
  githubToken: { configured: boolean }
  llmGateway: { configured: boolean; baseUrl: string }
  profiles: { name: string; description: string }[]
}

const isHttpMode = () => typeof window !== 'undefined' && window.location.protocol.startsWith('http')

export type RunAction = 'mine' | 'snapshot' | 'eval' | 'evolve' | 'review' | 'export'

const RECOMMENDED_REPOS = [
  'encode/httpx',
  'marshmallow-code/marshmallow',
  'beartype/beartype',
  'narwhals-dev/narwhals',
  'textualize/rich',
  'python-attrs/attrs',
]

export interface RunPreset {
  action?: RunAction
  repo?: string
  taskId?: string
  runName?: string
  issue?: string
  skipEval?: boolean
  coevolutionRounds?: number
}

export function RunConsole({
  preset,
  onRefreshSnapshot,
  onJobStarted,
  onViewPipeline,
  onInspectTask,
  onOpenEnv,
  doctorRefreshKey,
}: {
  preset?: RunPreset | null
  onRefreshSnapshot?: () => void
  onJobStarted?: () => void
  onViewPipeline?: () => void
  onInspectTask?: (taskId?: string) => void
  onOpenEnv?: () => void
  doctorRefreshKey?: number
}) {
  const [doctor, setDoctor] = useState<DoctorData | null>(null)
  const [online, setOnline] = useState(false)
  const [action, setAction] = useState<RunAction>(preset?.action || 'mine')
  const [repo, setRepo] = useState(preset?.repo || 'pallets/flask')
  const [taskId, setTaskId] = useState(preset?.taskId || '')
  const [runName, setRunName] = useState(preset?.runName || '')
  const [profile, setProfile] = useState('general_tiered')
  const [depth, setDepth] = useState(200)
  const [maxTasks, setMaxTasks] = useState(2)
  const [promptLang, setPromptLang] = useState<'zh' | 'en'>('zh')
  const [skipEval, setSkipEval] = useState(Boolean(preset?.skipEval))
  const [coevoRounds, setCoevoRounds] = useState(preset?.coevolutionRounds ?? 0)
  const [baseRef, setBaseRef] = useState('HEAD')
  const [fixRef, setFixRef] = useState('')
  const [snapQuery, setSnapQuery] = useState('')
  const [deidentify, setDeidentify] = useState(true)
  const [driver, setDriver] = useState<'auto' | 'builtin_python' | 'claude_cli' | 'codex_cli'>('auto')
  const [maxTurns, setMaxTurns] = useState(55)
  const [useExperienceBank, setUseExperienceBank] = useState(true)
  const [includeBucketed, setIncludeBucketed] = useState(true)

  const [jobId, setJobId] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [status, setStatus] = useState<'idle' | 'running' | 'completed' | 'failed' | 'stopped'>('idle')
  const [logs, setLogs] = useState<string[]>([
    '# 选择执行模式并点击左侧「启动流水线」，此处实时推流终端输出。',
  ])
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const logRef = useRef<HTMLPreElement>(null)
  const esRef = useRef<EventSource | null>(null)

  function attachStream(id: string) {
    esRef.current?.close()
    setJobId(id)
    setLogs([])
    const es = new EventSource(`/api/jobs/${id}/stream`)
    esRef.current = es
    es.onmessage = (ev) => {
      try {
        const parsed = JSON.parse(ev.data)
        if (typeof parsed.line === 'string') {
          setLogs((prev) => [...prev, parsed.line])
        }
        if (parsed.status) setStatus(parsed.status)
      } catch {
        // ignore malformed event
      }
    }
    es.addEventListener('done', (ev) => {
      try {
        const parsed = JSON.parse((ev as MessageEvent).data)
        setStatus(parsed.status || 'completed')
      } catch {
        setStatus('completed')
      }
      es.close()
      onJobStarted?.()
      onRefreshSnapshot?.()
    })
    es.onerror = () => {
      es.close()
      setStatus((prev) => (prev === 'running' ? 'completed' : prev))
      onJobStarted?.()
    }
  }

  useEffect(() => {
    if (!preset) return
    if (preset.action) setAction(preset.action)
    if (preset.repo) setRepo(preset.repo)
    if (preset.taskId !== undefined) setTaskId(preset.taskId)
    if (preset.runName !== undefined) setRunName(preset.runName)
    if (typeof preset.skipEval === 'boolean') setSkipEval(preset.skipEval)
    if (typeof preset.coevolutionRounds === 'number') setCoevoRounds(preset.coevolutionRounds)
  }, [preset])

  async function loadDoctor() {
    if (!isHttpMode()) return
    try {
      const res = await fetch('/api/doctor', { cache: 'no-store' })
      if (!res.ok) return
      const data = (await res.json()) as DoctorData
      setDoctor(data)
      setOnline(true)
      const jRes = await fetch('/api/jobs', { cache: 'no-store' })
      if (jRes.ok) {
        const jData = await jRes.json()
        const latest = Array.isArray(jData.jobs) ? jData.jobs[0] : null
        if (latest && !esRef.current) {
          setStatus(latest.status)
          attachStream(latest.id)
        }
      }
    } catch {
      setOnline(false)
    }
  }

  useEffect(() => {
    loadDoctor()
    return () => {
      esRef.current?.close()
    }
  }, [doctorRefreshKey])

  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight
    }
  }, [logs])

  async function startRun() {
    setErrorMsg(null)
    if (!online) {
      setErrorMsg('当前处于离线静态预览模式，请先在终端运行 repototask ui 或双击 .command 脚本启动本地服务。')
      return
    }
    setSubmitting(true)
    setStatus('running')
    setLogs([`[UI] 正在提交 repototask ${action} 任务到本地后端...`])
    try {
      esRef.current?.close()
      const res = await fetch('/api/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action,
          repo,
          taskId,
          runName,
          profile,
          depth,
          maxTasks,
          promptLang,
          skipEval,
          coevolutionRounds: coevoRounds,
          baseRef,
          fixRef,
          query: snapQuery,
          deidentify,
          driver,
          maxTurns,
          useExperienceBank,
          includeBucketed,
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        setStatus('failed')
        setErrorMsg(data.error || '启动失败')
        setLogs((prev) => [...prev, `[错误] ${data.error || '启动失败'}`])
        return
      }
      onJobStarted?.()
      attachStream(data.id)
    } catch (err) {
      setStatus('failed')
      setErrorMsg(String(err))
      setLogs((prev) => [...prev, `[连接错误] ${String(err)}`])
    } finally {
      setSubmitting(false)
    }
  }

  async function stopRun() {
    if (!jobId) return
    try {
      await fetch(`/api/jobs/${jobId}/stop`, { method: 'POST' })
      setStatus('stopped')
    } catch {
      // ignore
    }
  }

  const receipt = parseRunReceipt(action, status, logs)

  const checks = doctor
    ? [
        { name: 'Python 运行时', ok: doctor.python.ok, value: doctor.python.version },
        {
          name: 'Docker 与基础镜像',
          ok: doctor.docker.ok && doctor.docker.baseImageReady,
          value: doctor.docker.baseImageReady ? '基础镜像就绪' : doctor.docker.ok ? '缺基础镜像' : '未检测到 Docker',
        },
        {
          name: 'GitHub 凭证（脱敏）',
          ok: doctor.githubToken.configured,
          value: doctor.githubToken.configured ? '已配置' : '未配置',
        },
        {
          name: 'LLM 网关（脱敏）',
          ok: doctor.llmGateway.configured,
          value: doctor.llmGateway.configured ? '已配置' : '未配置',
        },
      ]
    : []

  return (
    <main className="subview run-view">
      <div className="view-heading flex items-center flex-wrap justify-between">
        <div>
          <h1>运行控制台</h1>
          <p className="view-sub">
            {online
              ? '已连接本地零依赖 repototask ui 服务，可直接发起流水线并实时查看日志'
              : '离线预览模式 · 在终端执行 repototask ui --runs-dir ../pilot_runs/ext_stage01 即可启用实时运行'}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {onOpenEnv && (
            <button type="button" className="run-refresh-btn inline-flex items-center" onClick={onOpenEnv}>
              <KeyRound size={15} />
              配置环境 / 填 Key
            </button>
          )}
          <button type="button" className="run-refresh-btn inline-flex items-center" onClick={loadDoctor}>
            <RefreshCw size={15} />
            重新体检
          </button>
        </div>
      </div>

      {checks.length > 0 && (
        <section className="doctor-strip" aria-label="本机环境体检">
          {checks.map((c) => (
            <div key={c.name} className="doctor-item">
              <div className="flex items-center justify-between">
                <span>{c.name}</span>
                {c.ok ? (
                  <CheckCircle2 size={15} className="text-[var(--positive)]" />
                ) : (
                  <XCircle size={15} className="text-[var(--negative)]" />
                )}
              </div>
              <strong className="mono">{c.value}</strong>
            </div>
          ))}
        </section>
      )}

      <div className="run-grid">
        <section className="run-form-card">
          <h3>发起本地任务（repototask {action}）</h3>
          {preset?.taskId && (
            <div className="run-context-banner mono">
              已带入单题：{preset.repo} #{preset.issue} · {preset.taskId}
            </div>
          )}
          <div className="run-action-tabs six-cols" role="group" aria-label="选择执行子命令">
            {(
              [
                ['mine', '挖题 mine'],
                ['snapshot', '快照 snapshot'],
                ['eval', '评测 eval'],
                ['evolve', '演化 evolve'],
                ['review', '门禁 review'],
                ['export', '导出 export'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                aria-pressed={action === k}
                onClick={() => setAction(k)}
              >
                {lbl}
              </button>
            ))}
          </div>
          <div className="run-fields">
            {action === 'mine' ? (
              <>
                <label>
                  <span>GitHub 仓库或本地路径</span>
                  <input
                    type="text"
                    value={repo}
                    onChange={(e) => setRepo(e.target.value)}
                    placeholder="例如 encode/httpx 或本地路径"
                    className="mono"
                  />
                </label>
                <div className="repo-presets">
                  <span className="text-[11.5px] text-[var(--muted)]">推荐高产仓（点击即填）：</span>
                  <div className="repo-preset-chips">
                    {RECOMMENDED_REPOS.map((r) => (
                      <button
                        key={r}
                        type="button"
                        className="mono"
                        onClick={() => setRepo(r)}
                      >
                        {r}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="run-two-col">
                  <label>
                    <span>运行预设（Profile）</span>
                    <select value={profile} onChange={(e) => setProfile(e.target.value)} className="mono">
                      {(doctor?.profiles?.length
                        ? doctor.profiles
                        : [
                            { name: 'general_tiered', description: 'general_tiered' },
                            { name: 'code_sense', description: 'code_sense' },
                            { name: 'data_factory_tiered', description: 'data_factory_tiered' },
                          ]
                      ).map((p) => (
                        <option key={p.name} value={p.name}>
                          {p.name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    <span>提交扫描深度（Depth）</span>
                    <input
                      type="number"
                      min={1}
                      max={1000}
                      value={depth}
                      onChange={(e) => setDepth(Number(e.target.value) || 200)}
                      className="mono"
                    />
                  </label>
                </div>
                <div className="run-two-col">
                  <label>
                    <span>最大产出题数（--max-tasks）</span>
                    <input
                      type="number"
                      min={1}
                      max={50}
                      value={maxTasks}
                      onChange={(e) => setMaxTasks(Number(e.target.value) || 2)}
                      className="mono"
                    />
                  </label>
                  <label>
                    <span>提示词语言</span>
                    <select
                      value={promptLang}
                      onChange={(e) => setPromptLang(e.target.value === 'en' ? 'en' : 'zh')}
                    >
                      <option value="zh">中文 (zh)</option>
                      <option value="en">英文 (en)</option>
                    </select>
                  </label>
                </div>
                <div className="run-two-col">
                  <label>
                    <span>Stage 4 协同演化轮数</span>
                    <input
                      type="number"
                      min={0}
                      max={5}
                      value={coevoRounds}
                      onChange={(e) => setCoevoRounds(Number(e.target.value) || 0)}
                      className="mono"
                    />
                  </label>
                  <label className="run-checkbox flex items-center" style={{ alignSelf: 'end', height: 40 }}>
                    <input
                      type="checkbox"
                      checked={skipEval}
                      onChange={(e) => setSkipEval(e.target.checked)}
                    />
                    <span>冻结后停止（--skip-eval）</span>
                  </label>
                </div>
              </>
            ) : action === 'snapshot' ? (
              <>
                <label>
                  <span>本地 Git 仓库路径</span>
                  <input
                    type="text"
                    value={repo}
                    onChange={(e) => setRepo(e.target.value)}
                    placeholder="/path/to/your/local-repo"
                    className="mono"
                  />
                </label>
                <div className="run-two-col">
                  <label>
                    <span>修复前基线 Ref（--base-ref）</span>
                    <input
                      type="text"
                      value={baseRef}
                      onChange={(e) => setBaseRef(e.target.value)}
                      placeholder="HEAD"
                      className="mono"
                    />
                  </label>
                  <label>
                    <span>修复 Commit（留空抓工作区 diff）</span>
                    <input
                      type="text"
                      value={fixRef}
                      onChange={(e) => setFixRef(e.target.value)}
                      placeholder="可选，如 HEAD"
                      className="mono"
                    />
                  </label>
                </div>
                <label>
                  <span>Bug 问题描述（写入 instruction.md）</span>
                  <textarea
                    rows={3}
                    value={snapQuery}
                    onChange={(e) => setSnapQuery(e.target.value)}
                    placeholder="例如：空输入会导致解析器崩溃，应返回空列表且不影响非空输入。"
                    className="run-textarea"
                  />
                </label>
                <label className="run-checkbox flex items-center">
                  <input
                    type="checkbox"
                    checked={deidentify}
                    onChange={(e) => setDeidentify(e.target.checked)}
                  />
                  <span>自动脱敏问题文本（--deidentify-query）</span>
                </label>
              </>
            ) : action === 'eval' ? (
              <>
                <label>
                  <span>目标运行批次（--run-dir）</span>
                  <input
                    type="text"
                    value={runName}
                    onChange={(e) => setRunName(e.target.value)}
                    placeholder="例如 ext_stage01（留空使用当前默认批次）"
                    className="mono"
                  />
                </label>
                <div className="run-two-col">
                  <label>
                    <span>运行预设（Profile）</span>
                    <select value={profile} onChange={(e) => setProfile(e.target.value)} className="mono">
                      {(doctor?.profiles?.length
                        ? doctor.profiles
                        : [
                            { name: 'general_tiered', description: 'general_tiered' },
                            { name: 'code_sense', description: 'code_sense' },
                            { name: 'data_factory_tiered', description: 'data_factory_tiered' },
                          ]
                      ).map((p) => (
                        <option key={p.name} value={p.name}>
                          {p.name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    <span>Agent 驱动（--driver）</span>
                    <select
                      value={driver}
                      onChange={(e) =>
                        setDriver(e.target.value as 'auto' | 'builtin_python' | 'claude_cli' | 'codex_cli')
                      }
                      className="mono"
                    >
                      <option value="auto">auto（自动选择）</option>
                      <option value="builtin_python">builtin_python</option>
                      <option value="claude_cli">claude_cli</option>
                      <option value="codex_cli">codex_cli</option>
                    </select>
                  </label>
                </div>
                <div className="run-two-col">
                  <label>
                    <span>最大交互步数（--max-turns）</span>
                    <input
                      type="number"
                      min={5}
                      max={120}
                      value={maxTurns}
                      onChange={(e) => setMaxTurns(Number(e.target.value) || 55)}
                      className="mono"
                    />
                  </label>
                  <label className="run-checkbox flex items-center" style={{ alignSelf: 'end', height: 40 }}>
                    <input
                      type="checkbox"
                      checked={includeBucketed}
                      onChange={(e) => setIncludeBucketed(e.target.checked)}
                    />
                    <span>含全部分桶题目</span>
                  </label>
                </div>
                <label className="run-checkbox flex items-center">
                  <input
                    type="checkbox"
                    checked={useExperienceBank}
                    onChange={(e) => setUseExperienceBank(e.target.checked)}
                  />
                  <span>注入经验库（experience_bank.jsonl）辅助解题</span>
                </label>
                {doctor && !doctor.llmGateway.configured && (
                  <div className="env-inline-hint flex items-center justify-between gap-2">
                    <span>还没配大模型 API Key，跑评测前先填一下</span>
                    {onOpenEnv && (
                      <button type="button" className="env-detect-btn" onClick={onOpenEnv}>
                        去填 Key →
                      </button>
                    )}
                  </div>
                )}
              </>
            ) : (
              <>
                <label>
                  <span>目标任务 ID（--task-dir）</span>
                  <input
                    type="text"
                    value={taskId}
                    onChange={(e) => setTaskId(e.target.value)}
                    placeholder="例如 CS-AUTO-03-flask-05e9c6"
                    className="mono"
                  />
                </label>
                {action === 'evolve' && (
                  <div className="run-two-col">
                    <label>
                      <span>最大演化轮数（--max-rounds）</span>
                      <input
                        type="number"
                        min={1}
                        max={5}
                        value={coevoRounds || 2}
                        onChange={(e) => setCoevoRounds(Number(e.target.value) || 2)}
                        className="mono"
                      />
                    </label>
                    <label>
                      <span>经验规则语言</span>
                      <select
                        value={promptLang}
                        onChange={(e) => setPromptLang(e.target.value === 'en' ? 'en' : 'zh')}
                      >
                        <option value="zh">中文 (zh)</option>
                        <option value="en">英文 (en)</option>
                      </select>
                    </label>
                  </div>
                )}
              </>
            )}
          </div>
          {errorMsg && <p className="run-error">{errorMsg}</p>}
          <div className="run-actions flex items-center">
            <button
              type="button"
              className="run-primary-btn inline-flex items-center justify-center"
              disabled={submitting || status === 'running'}
              onClick={startRun}
            >
              <Play size={15} />
              {submitting ? '正在提交...' : status === 'running' ? '流水线运行中...' : '启动流水线'}
            </button>
            <button
              type="button"
              className="run-stop-btn inline-flex items-center justify-center"
              disabled={status !== 'running'}
              onClick={stopRun}
            >
              <Square size={14} />
              停止
            </button>
          </div>
        </section>

        <section className="run-log-card">
          <div className="run-log-head flex items-center justify-between">
            <span className="inline-flex items-center">
              <Terminal size={15} />
              实时终端输出（SSE · 无缓冲逐行推送）
            </span>
            <div className="flex items-center gap-2">
              {status === 'running' && onViewPipeline && (
                <button
                  type="button"
                  className="run-track-btn"
                  onClick={onViewPipeline}
                >
                  去流水线总览看实时进度 ↗
                </button>
              )}
              <code className="run-status-pill" data-status={status}>
                {status === 'idle'
                  ? '空闲'
                  : status === 'running'
                    ? '运行中'
                    : status === 'completed'
                      ? '已完成'
                      : status === 'stopped'
                        ? '已停止'
                        : '异常退出'}
              </code>
            </div>
          </div>
          {receipt && (
            <div className="run-receipt-card" data-tone={receipt.tone} role="status">
              <div className="flex flex-wrap items-start justify-between gap-2.5">
                <div className="flex items-start gap-2 min-w-0">
                  <span className="receipt-icon shrink-0" aria-hidden>
                    {receipt.tone === 'success' ? (
                      <CheckCircle2 size={18} />
                    ) : receipt.tone === 'warning' ? (
                      <AlertTriangle size={18} />
                    ) : (
                      <XCircle size={18} />
                    )}
                  </span>
                  <div className="min-w-0">
                    <strong className="receipt-title">{receipt.title}</strong>
                    <p className="receipt-summary">{receipt.summary}</p>
                    {receipt.artifactHint && (
                      <span className="receipt-hint mono">{receipt.artifactHint}</span>
                    )}
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2 shrink-0">
                  {receipt.nextAction && (
                    <button
                      type="button"
                      className="acceptance-cta inline-flex items-center"
                      data-tone={receipt.tone === 'success' ? 'positive' : 'primary'}
                      onClick={() => {
                        setAction(receipt.nextAction!.action)
                        setStatus('idle')
                        setErrorMsg(null)
                      }}
                    >
                      {receipt.nextAction.label}
                      <ArrowRight size={13} />
                    </button>
                  )}
                  {onInspectTask && (
                    <button
                      type="button"
                      className="run-track-btn"
                      onClick={() => {
                        onRefreshSnapshot?.()
                        onInspectTask(taskId || undefined)
                      }}
                    >
                      去单题解剖台验收 ↗
                    </button>
                  )}
                </div>
              </div>
              {receipt.checks && receipt.checks.length > 0 && (
                <div className="acceptance-checks" style={{ marginTop: 10 }}>
                  {receipt.checks.map((ck) => (
                    <div
                      key={ck.label}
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
            </div>
          )}
          <pre ref={logRef} className="run-log-body mono">
            {logs.join('\n')}
          </pre>
        </section>
      </div>
    </main>
  )
}
