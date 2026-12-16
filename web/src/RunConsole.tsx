import { useEffect, useRef, useState } from 'react'
import { CheckCircle2, Play, RefreshCw, Square, Terminal, XCircle } from 'lucide-react'

interface DoctorData {
  python: { ok: boolean; version: string }
  docker: { ok: boolean; baseImageReady: boolean }
  githubToken: { configured: boolean }
  llmGateway: { configured: boolean; baseUrl: string }
  profiles: { name: string; description: string }[]
}

const isHttpMode = () => typeof window !== 'undefined' && window.location.protocol.startsWith('http')

export interface RunPreset {
  skipEval?: boolean
  coevolutionRounds?: number
}

export function RunConsole({
  preset,
  onRefreshSnapshot,
}: {
  preset?: RunPreset | null
  onRefreshSnapshot?: () => void
}) {
  const [doctor, setDoctor] = useState<DoctorData | null>(null)
  const [online, setOnline] = useState(false)
  const [repo, setRepo] = useState('pallets/flask')
  const [profile, setProfile] = useState('general_tiered')
  const [depth, setDepth] = useState(200)
  const [maxTasks, setMaxTasks] = useState(2)
  const [promptLang, setPromptLang] = useState<'zh' | 'en'>('zh')
  const [skipEval, setSkipEval] = useState(Boolean(preset?.skipEval))
  const [coevoRounds, setCoevoRounds] = useState(preset?.coevolutionRounds ?? 0)

  const [jobId, setJobId] = useState<string | null>(null)
  const [status, setStatus] = useState<'idle' | 'running' | 'completed' | 'failed' | 'stopped'>('idle')
  const [logs, setLogs] = useState<string[]>([
    '# 点击左侧「启动流水线」调用本地 repototask mine，此处实时推流终端输出。',
  ])

  useEffect(() => {
    if (!preset) return
    if (typeof preset.skipEval === 'boolean') setSkipEval(preset.skipEval)
    if (typeof preset.coevolutionRounds === 'number') setCoevoRounds(preset.coevolutionRounds)
  }, [preset])
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const logRef = useRef<HTMLPreElement>(null)
  const esRef = useRef<EventSource | null>(null)

  async function loadDoctor() {
    if (!isHttpMode()) return
    try {
      const res = await fetch('/api/doctor', { cache: 'no-store' })
      if (!res.ok) return
      const data = (await res.json()) as DoctorData
      setDoctor(data)
      setOnline(true)
    } catch {
      setOnline(false)
    }
  }

  useEffect(() => {
    loadDoctor()
    return () => {
      esRef.current?.close()
    }
  }, [])

  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight
    }
  }, [logs])

  async function startRun() {
    setErrorMsg(null)
    if (!online) {
      setErrorMsg('当前处于离线静态预览模式，请先在终端运行 repototask ui 启动本地后端服务。')
      return
    }
    try {
      esRef.current?.close()
      const res = await fetch('/api/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          repo,
          profile,
          depth,
          maxTasks,
          promptLang,
          skipEval,
          coevolutionRounds: coevoRounds,
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        setErrorMsg(data.error || '启动失败')
        return
      }
      setJobId(data.id)
      setStatus('running')
      setLogs([])

      const es = new EventSource(`/api/jobs/${data.id}/stream`)
      esRef.current = es
      es.onmessage = (ev) => {
        try {
          const parsed = JSON.parse(ev.data)
          if (typeof parsed.line === 'string') {
            setLogs((prev) => [...prev, parsed.line])
          }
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
        onRefreshSnapshot?.()
      })
      es.onerror = () => {
        es.close()
        setStatus((prev) => (prev === 'running' ? 'completed' : prev))
      }
    } catch (err) {
      setErrorMsg(String(err))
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
        <button type="button" className="run-refresh-btn inline-flex items-center" onClick={loadDoctor}>
          <RefreshCw size={15} />
          重新体检
        </button>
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
          <h3>发起新任务（repototask mine）</h3>
          <div className="run-fields">
            <label>
              <span>GitHub 仓库或本地路径</span>
              <input
                type="text"
                value={repo}
                onChange={(e) => setRepo(e.target.value)}
                placeholder="例如 pallets/flask"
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
          </div>
          {errorMsg && <p className="run-error">{errorMsg}</p>}
          <div className="run-actions flex items-center">
            <button
              type="button"
              className="run-primary-btn inline-flex items-center justify-center"
              disabled={status === 'running'}
              onClick={startRun}
            >
              <Play size={15} />
              {status === 'running' ? '流水线运行中...' : '启动流水线'}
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
              实时终端输出（SSE）
            </span>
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
          <pre ref={logRef} className="run-log-body mono">
            {logs.join('\n')}
          </pre>
        </section>
      </div>
    </main>
  )
}
