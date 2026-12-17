import { useEffect, useRef, useState, type CSSProperties } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowRight,
  BookOpen,
  CircleHelp,
  Layers,
  Moon,
  Network,
  Pause,
  Play,
  ScanSearch,
  Settings,
  Sun,
  Terminal,
  X,
} from 'lucide-react'
import {
  colorOf,
  loopIcons,
  events,
  isLoop,
  lines,
  loopIds,
  specs,
  stationIds,
  type Target,
  type View,
} from './network'
import run from './snapshot.json'
import logoSvg from './icon.svg?raw'
import { Inspector } from './Inspector'
import { MetroMap } from './MetroMap'
import { TaskView, Bank } from './Views'
import { RunConsole, type RunPreset } from './RunConsole'
import { EnvModal } from './EnvModal'
import { evaluateTaskAcceptance } from './taskStatus'
import { useLiveJobs, useLiveSnapshot } from './liveData'
import './style.css'

const logo = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(logoSvg)
const tabs = [
  ['network', '流水线总览', Network],
  ['task', '单题解剖台', ScanSearch],
  ['bank', '协同经验库', BookOpen],
  ['run', '运行控制台', Terminal],
] as const
const tour: Target[] = [...stationIds, ...loopIds]

function Ticker({ paused }: { paused: boolean }) {
  const [idx, setIdx] = useState(events.length - 1)
  useEffect(() => {
    if (paused) return
    const id = setInterval(() => setIdx((i) => (i + 1) % events.length), 5400)
    return () => clearInterval(id)
  }, [paused])
  return (
    <div
      className="ticker flex items-center"
      title="ext_stage01 实测事件回放 · 2026-12-15 UTC"
      aria-label="实测事件回放"
    >
      <i className={paused ? 'idle' : ''} />
      <div key={idx} className="event">
        <time>{run.times[idx]}</time>
        <span>{events[idx]}</span>
        <span className="compact-event">{events[idx].replace('逃逸率降至', '逃逸率 ')}</span>
      </div>
    </div>
  )
}

function Guide({ close }: { close: () => void }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    ref.current?.showModal()
  }, [])
  return (
    <dialog ref={ref} onClose={close} className="guide">
      <div className="flex items-center justify-between">
        <h2>流水线说明</h2>
        <button onClick={close} aria-label="关闭">
          <X size={21} />
        </button>
      </div>
      <p>
        RepoToTask 为 AI Coding Agent 自动构建 Docker 任务。流水线从 Git 仓库开始，经过 Stage
        0–4，最终交付 Harbor 任务包、DPO 难负例和脱敏经验。实线表示已实测跑通，虚线表示仍待压测或量化。
      </p>
      <ul>
        {loopIds.map((id) => {
          const Icon = loopIcons[id]
          return (
            <li key={id} className="flex items-center">
              <span className="inline-flex items-center">
                <Icon size={16} color={colorOf(id)} aria-hidden />
                {specs[id].name}
              </span>
              <code className="ml-auto">{specs[id].metric}</code>
            </li>
          )
        })}
      </ul>
      <p>悬停可预览链路，点击流程环节或飞轮查看证据。自动巡检每 6 秒切换一项。放大后可拖动画布。</p>
      <p>
        <kbd>←</kbd> <kbd>→</kbd> 切换检视项　<kbd>空格</kbd> 暂停或继续　<kbd>Esc</kbd> 返回全部流程
      </p>
      <p className="source">
        数据取自 ext_stage01 实测快照。顶栏按 UTC 报告时间循环回放 2026-12-15 的事件。镜像耗时与 Harbor
        复验结论来自项目 README_CN.md。
      </p>
    </dialog>
  )
}

function InspectorSheet({ close, children }: { close: () => void; children: React.ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    ref.current?.showModal()
  }, [])
  return (
    <dialog
      className="sheet-detail"
      ref={ref}
      onClose={close}
      aria-label="规格检视"
      onClick={(e) => {
        if (e.target === ref.current) close()
      }}
    >
      <button className="icon-button" aria-label="收起详情" onClick={close}>
        <X size={18} />
      </button>
      {children}
    </dialog>
  )
}

function App() {
  const [dark, setDark] = useState(false)
  const [paused, setPaused] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [auto, setAuto] = useState(false)
  const [expanded, setExpanded] = useState(false)
  const [view, setView] = useState<View>('network')
  const [issue, setIssue] = useState('11022')
  const [runPreset, setRunPreset] = useState<RunPreset | null>(null)
  const [guide, setGuide] = useState(false)
  const [envOpen, setEnvOpen] = useState(false)
  const [doctorTick, setDoctorTick] = useState(0)
  const [peek, setPeek] = useState(false)
  const [hover, setHover] = useState<Target | null>(null)
  const [selected, setSelected] = useState<Target | null>(null)
  const { snapshot, runs, activeRun, selectRun, refresh, isLive, loading } = useLiveSnapshot()
  const { jobs, activeJob, pollJobs } = useLiveJobs()
  const runningJobs = jobs.filter((j) => j.status === 'running')
  const [dismissedJobId, setDismissedJobId] = useState<string | null>(null)
  const bannerJob =
    runningJobs[0] || (activeJob && activeJob.id !== dismissedJobId ? activeJob : null)
  const needsActionCount = (snapshot.tasks || []).filter(
    (t) => evaluateTaskAcceptance(t, snapshot.runName).category === 'needs_action',
  ).length
  const hasUnseenFinishedJob = Boolean(
    bannerJob && bannerJob.status !== 'running' && view !== 'run',
  )
  const target = selected ?? 'S4'
  function launchFromStage(stage: Target) {
    if (stage === 'S0' || stage === 'S1' || stage === 'S2') {
      setRunPreset({ action: 'mine', skipEval: true, coevolutionRounds: 0 })
    } else if (stage === 'S3' || stage === 'transfer') {
      setRunPreset({ action: 'eval', runName: activeRun || snapshot.runName })
    } else if (stage === 'S4' || stage === 'verifier' || stage === 'preference') {
      setRunPreset({ action: 'mine', skipEval: false, coevolutionRounds: 2 })
    } else {
      setRunPreset({ action: 'mine', skipEval: false, coevolutionRounds: 0 })
    }
    navigate('run')
  }
  function select(id: Target | null) {
    setAuto(false)
    setSelected(id)
    setHover(null)
  }
  function inspect(id: Target | null) {
    select(id)
    if (id && (expanded || window.innerWidth < 840)) setPeek(true)
  }
  function navigate(next: View, task?: string) {
    setPeek(false)
    if (task) setIssue(task)
    setView(next)
    setHover(null)
    setExpanded(false)
    setAuto(false)
    window.scrollTo(0, 0)
  }
  function step(direction: number) {
    const i = tour.indexOf(target)
    select(tour[(tour.length + (i < 0 && direction < 0 ? 0 : i) + direction) % tour.length])
  }
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  }, [dark])
  useEffect(() => {
    if (!auto || paused || hover || guide) return
    const timer = setInterval(
      () => setSelected((t) => tour[(tour.indexOf(t ?? 'pipeline') + 1) % tour.length]),
      6000,
    )
    return () => clearInterval(timer)
  }, [auto, paused, hover, guide])
  useEffect(() => {
    function keydown(e: KeyboardEvent) {
      if (guide || peek || e.altKey || e.ctrlKey || e.metaKey) return
      if (e.key === 'Escape') {
        if (expanded) setExpanded(false)
        else if (view !== 'network') navigate('network')
        else select(null)
      }
      if (view !== 'network') return
      if (e.code === 'Space' && !(e.target as Element).closest('button')) {
        e.preventDefault()
        setPaused((v) => !v)
      }
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        e.preventDefault()
        step(e.key === 'ArrowRight' ? 1 : -1)
      }
    }
    window.addEventListener('keydown', keydown)
    return () => window.removeEventListener('keydown', keydown)
  })

  const details = (
    <Inspector
      target={target}
      snapshot={snapshot}
      navigate={navigate}
      step={step}
      onLaunchStage={launchFromStage}
    />
  )
  return (
    <div className="app" data-theme={dark ? 'dark' : 'light'}>
      <link rel="icon" href={logo} />
      <header className="header">
        <div className="bar flex items-center">
          <button
            className="brand flex items-center"
            onClick={() => {
              navigate('network')
              select(null)
            }}
          >
            <img src={logo} width="38" height="38" alt="" />
            <span>RepoToTask 工作台</span>
          </button>
          <nav className="flex items-stretch" aria-label="视图">
            {tabs.map(([id, title, Icon]) => (
              <button
                key={id}
                aria-current={id === view ? 'page' : undefined}
                onClick={() => navigate(id)}
              >
                <Icon size={17} />
                {title}
                {id === 'task' && needsActionCount > 0 && (
                  <span
                    className="nav-badge mono"
                    title={`有 ${needsActionCount} 道题待处理验收`}
                  >
                    {needsActionCount}
                  </span>
                )}
                {id === 'run' && hasUnseenFinishedJob && (
                  <span
                    className="nav-dot"
                    data-status={bannerJob?.status}
                    title="有已完成的运行结果待验收"
                  />
                )}
              </button>
            ))}
          </nav>
          <div className="actions flex items-center ml-auto">
            {bannerJob && (
              <button
                type="button"
                className="header-live-pill inline-flex items-center mono"
                data-status={bannerJob.status}
                onClick={() => {
                  if (bannerJob.status === 'running' && view !== 'network') {
                    select(bannerJob.currentStage as Target)
                    navigate('network')
                  } else {
                    navigate('run')
                  }
                }}
                title={`${bannerJob.latestLine}（点击查看详情）`}
              >
                <span className="live-dot" data-status={bannerJob.status} />
                <span>
                  {runningJobs.length > 1
                    ? `并行运行 ×${runningJobs.length}`
                    : bannerJob.status === 'running'
                      ? `运行中 · ${bannerJob.currentStage}`
                      : bannerJob.status === 'completed'
                        ? `已完成 · ${bannerJob.action}`
                        : bannerJob.status === 'stopped'
                          ? `已停止 · ${bannerJob.action}`
                          : `失败 (码 ${bannerJob.returncode ?? '?'}) · 看原因`}
                </span>
              </button>
            )}
            <Ticker paused={paused || guide} />
            <span className="divider" />
            <button
              className="icon-button"
              aria-label="环境配置"
              title="环境与模型配置 (.env)"
              onClick={() => setEnvOpen(true)}
            >
              <Settings />
            </button>
            <button
              className="icon-button"
              aria-label={dark ? '切换亮色' : '切换暗色'}
              title={dark ? '切换亮色' : '切换暗色'}
              onClick={() => setDark((v) => !v)}
            >
              {dark ? <Sun /> : <Moon />}
            </button>
            <button
              className="icon-button"
              aria-label="流水线说明"
              title="流水线说明"
              onClick={() => setGuide(true)}
            >
              <CircleHelp />
            </button>
          </div>
        </div>
      </header>
      {view === 'network' ? (
        <main className="overview">
          <section className="toolbar">
            <div className="bar flex items-center justify-between">
              <div className="filters flex items-center" role="group" aria-label="流程筛选">
                <button aria-pressed={!selected} onClick={() => select(null)}>
                  <Layers size={16} />
                  全部流程
                </button>
                {lines.map((id) => {
                  const Icon = isLoop(id) ? loopIcons[id] : ArrowRight
                  return (
                    <button
                      key={id}
                      style={{ '--flow': colorOf(id) } as CSSProperties}
                      aria-pressed={id === selected}
                      onClick={() => inspect(id)}
                    >
                      <Icon size={16} />
                      {specs[id].name}
                    </button>
                  )
                })}
              </div>
              <div className="playback flex items-center">
                <button
                  role="switch"
                  aria-checked={auto}
                  aria-label="自动巡检"
                  onClick={() => {
                    if (!auto) {
                      setSelected('IN')
                      setPaused(false)
                      setHover(null)
                    }
                    setAuto(!auto)
                  }}
                >
                  <span className="switch" />
                  自动巡检
                </button>
                <button className="pause" onClick={() => setPaused((v) => !v)}>
                  {paused ? <Play /> : <Pause />}
                  {paused ? '继续' : '暂停'}
                </button>
              </div>
            </div>
          </section>
          {bannerJob && (
            <div className="live-strip" data-status={bannerJob.status}>
              <div className="bar flex items-center justify-between gap-3">
                <button
                  type="button"
                  className="live-strip-btn flex items-center min-w-0"
                  onClick={() => navigate('run')}
                >
                  <span className="live-dot" data-status={bannerJob.status} />
                  <strong className="mono shrink-0">
                    {bannerJob.status === 'running'
                      ? `正在执行 [${bannerJob.currentStage}]`
                      : bannerJob.status === 'completed'
                        ? '✓ 已完成'
                        : bannerJob.status === 'stopped'
                          ? '■ 已停止'
                          : `✕ 执行失败 (退出码 ${bannerJob.returncode ?? '?'})`}{' '}
                    {bannerJob.action} · {bannerJob.repo} · {Math.round(bannerJob.elapsedSec ?? 0)}s
                  </strong>
                  <span className="mono truncate text-[var(--muted)]">{bannerJob.latestLine}</span>
                </button>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    className="run-track-btn"
                    onClick={() => navigate('run')}
                  >
                    {bannerJob.status === 'failed' ? '查看报错日志 ↗' : '查看实时日志 ↗'}
                  </button>
                  {bannerJob.status !== 'running' && (
                    <button
                      type="button"
                      className="map-refresh-btn"
                      aria-label="关闭任务提示"
                      title="关闭提示"
                      onClick={() => setDismissedJobId(bannerJob.id)}
                    >
                      <X size={13} />
                    </button>
                  )}
                </div>
              </div>
            </div>
          )}
          <MetroMap
            dark={dark}
            paused={paused || guide}
            selected={target}
            focus={hover ?? selected}
            hover={setHover}
            select={inspect}
            expanded={expanded}
            expand={() => setExpanded((v) => !v)}
            snapshot={snapshot}
            runs={runs}
            activeRun={activeRun}
            selectRun={selectRun}
            refresh={refresh}
            isLive={isLive}
            loading={loading}
            runningJobs={runningJobs}
            onSelectJob={() => navigate('run')}
          />
          {peek ? <InspectorSheet close={() => setPeek(false)}>{details}</InspectorSheet> : details}
        </main>
      ) : view === 'task' ? (
        <TaskView
          snapshot={snapshot}
          issue={issue}
          setIssue={setIssue}
          onOpenConsole={(p) => {
            setRunPreset(p)
            navigate('run')
          }}
        />
      ) : view === 'run' ? (
        <RunConsole
          preset={runPreset}
          onRefreshSnapshot={refresh}
          onJobStarted={pollJobs}
          onViewPipeline={() => navigate('network')}
          onInspectTask={(tid) => {
            const found = (snapshot.tasks || []).find((t) => t.id === tid)
            if (found) setIssue(found.issue)
            navigate('task')
          }}
          onOpenEnv={() => setEnvOpen(true)}
          doctorRefreshKey={doctorTick}
        />
      ) : (
        <Bank snapshot={snapshot} />
      )}
      {guide && <Guide close={() => setGuide(false)} />}
      {envOpen && (
        <EnvModal
          close={() => setEnvOpen(false)}
          onSaved={() => {
            setDoctorTick((v) => v + 1)
            refresh()
          }}
        />
      )}
    </div>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
