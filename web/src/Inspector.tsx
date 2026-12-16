import {
  ArrowUpRight,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  ChartNoAxesCombined,
  GitPullRequest,
  Play,
  ScanLine,
} from 'lucide-react'
import {
  colorOf,
  isLoop,
  issueLabel,
  pending,
  targetName,
  specs,
  type Inspect,
  type Target,
} from './network'

interface Props {
  target: Target
  navigate: Inspect
  step: (direction: number) => void
  onLaunchStage?: (target: Target) => void
}

function Trend({ index }: { index: number }) {
  const values = [
    [5, 14, 23],
    [23, 14, 5],
    [23, 23, 23],
  ][index]
  const color = ['var(--mining)', 'var(--preference)', 'var(--muted)'][index]
  return (
    <svg width="56" height="28" viewBox="0 0 56 28" aria-hidden="true">
      <polyline
        fill="none"
        stroke={color}
        strokeWidth="1.8"
        points={values.map((y, i) => [4 + i * 24, y].join(',')).join(' ')}
      />
      {values.map((y, i) => (
        <circle key={i} cx={4 + i * 24} cy={y} r="2.8" fill={color} />
      ))}
    </svg>
  )
}

export function Inspector({ target, navigate, step, onLaunchStage }: Props) {
  const item = specs[target]
  const loop = isLoop(target)
  const title = targetName(target)
  const trend = target === 'S4' || target === 'verifier'
  return (
    <section className="inspector" aria-label="规格检视" aria-live="polite">
      <div className="inspection-inner">
        <div className="intro">
          <div className="inspect-title flex items-center flex-wrap">
            <h2>{title}</h2>
            <span className={'badge ' + (pending(target) ? 'waiting' : '')}>
              <i />
              {item.status || '已实测跑通'}
            </span>
          </div>
          <p className="mechanism" aria-label="流转机制">
            {item.mechanism}
          </p>
          {target === 'S4' && (
            <span className="scope">
              仅限 <code>train_build</code>
            </span>
          )}
          {loop && (
            <span className="scope mono inline-flex items-center gap-2">
              <span
                aria-hidden
                className="inline-block w-6 border-t-[3px]"
                style={{
                  borderColor: colorOf(target),
                  borderStyle: pending(target) ? 'dashed' : 'solid',
                }}
              />
              {item.metric}
            </span>
          )}
        </div>
        <div className="kpis">
          <h3 className="flex items-center">
            <ChartNoAxesCombined size={16} />
            核心指标
          </h3>
          <dl>
            {item.kpis.map(([label, value], i) => (
              <div key={label} className="kpi-row flex items-center">
                <dt>{label}</dt>
                {trend && <Trend index={i} />}
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
        </div>
        <div className="evidence">
          <h3 className="flex items-center">
            <ScanLine size={16} />
            实测证据
            <span className="steps ml-auto flex">
              <button aria-label="上一项" title="上一项" onClick={() => step(-1)}>
                <ArrowLeft />
              </button>
              <button aria-label="下一项" title="下一项" onClick={() => step(1)}>
                <ArrowRight />
              </button>
            </span>
          </h3>
          <button
            className="evidence-link inline-flex items-center"
            onClick={() => navigate(item.bank ? 'bank' : 'task', item.issue)}
          >
            {item.issue ? (
              <>
                <GitPullRequest size={16} />
                {issueLabel(item.issue)}
              </>
            ) : (
              <>
                <BookOpen size={16} />
                experience_bank.jsonl
              </>
            )}
            <ArrowUpRight size={16} />
          </button>
          <p>{item.evidence}</p>
          {onLaunchStage && (
            <button
              type="button"
              className="launch-stage-btn inline-flex items-center"
              onClick={() => onLaunchStage(target)}
            >
              <Play size={13} />
              在运行控制台执行此阶段
            </button>
          )}
        </div>
      </div>
    </section>
  )
}
