import { useLayoutEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import { Database, Maximize, Minimize, Minus, Plus, RefreshCw, Scan } from 'lucide-react'
import { layout, pathData, type Point } from './geometry'
import { Beams } from './Beams'
import type { LiveJob, RunOption, RunSnapshot } from './liveData'
import {
  colorOf,
  ends,
  isLoop,
  lines,
  loopIds,
  pending,
  targetName,
  stageName,
  loopIcons,
  specs,
  stationIds,
  symbols,
  type Line,
  type Target,
} from './network'

type Props = {
  dark: boolean
  paused: boolean
  selected: Target
  focus: Target | null
  hover: (id: Target | null) => void
  select: (id: Target | null) => void
  expanded: boolean
  expand: () => void
  snapshot: RunSnapshot
  runs: RunOption[]
  activeRun: string
  selectRun: (id: string) => void
  refresh: () => void
  isLive: boolean
  loading: boolean
  runningJobs?: LiveJob[]
  onSelectJob?: (jobId: string) => void
}

function activeLines(target: Target | null) {
  if (!target) return [...lines]
  return lines.filter((id) =>
    id === 'pipeline'
      ? !isLoop(target)
      : isLoop(target)
        ? id === target
        : target !== 'pipeline' && ends[id].includes(target),
  )
}

function arrows(id: Line, points: Point[], mobile: boolean) {
  if (id === 'pipeline') {
    return points
      .slice(1)
      .map(([x, y], i) => (
        <path
          key={i}
          d="M-3 -4 L1 0 -3 4"
          transform={
            'translate(' +
            (x + points[i][0]) / 2 +
            ' ' +
            (y + points[i][1]) / 2 +
            ') rotate(' +
            (mobile ? 90 : 0) +
            ')'
          }
          stroke="var(--paper)"
          strokeWidth="2.2"
          strokeLinejoin="round"
          strokeLinecap="round"
          fill="none"
        />
      ))
  }
  const [a, b] = points[3],
    [c, d] = points[4]
  const r = (Math.atan2(d - b, c - a) * 180) / Math.PI
  return (mobile ? [0.24] : [0.5]).map((t) => (
    <path
      key={t}
      d="M-7 -7 L6 0 -7 7Z"
      transform={
        'translate(' +
        (a + (c - a) * t) +
        ' ' +
        (b + (d - b) * t) +
        ') rotate(' +
        r +
        ') scale(' +
        (mobile ? 0.7 : 1) +
        ')'
      }
      fill={colorOf(id)}
    />
  ))
}

export function MetroMap({
  dark,
  paused,
  selected,
  focus,
  hover,
  select,
  expanded,
  expand,
  snapshot,
  runs,
  activeRun,
  selectRun,
  refresh,
  isLive,
  loading,
  runningJobs = [],
  onSelectJob,
}: Props) {
  const box = useRef<HTMLDivElement>(null)
  const viewport = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 1400, h: 515 })
  const [zoom, setZoom] = useState(1)
  const drag = useRef<{ x: number; y: number; top: number; left: number } | null>(null)
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([e]) => {
      const { width: w, height: h } = e.contentRect
      if (w && h) setSize({ w, h })
    })
    observer.observe(box.current!)
    return () => observer.disconnect()
  }, [])
  const map = useMemo(() => layout(size.w, size.h), [size])
  const { mobile, width, height, paths, stops, labels } = map
  const active = activeLines(focus)
  function position([x, y]: Point): CSSProperties {
    return { left: (x / width) * 100 + '%', top: (y / height) * 100 + '%' }
  }
  function bind(id: Target) {
    return {
      onMouseEnter: () => {
        if (matchMedia('(hover:hover)').matches) hover(id)
      },
      onMouseLeave: () => hover(null),
      onClick: () => select(id),
      'aria-label': targetName(id),
      'aria-pressed': selected === id,
    }
  }
  function changeZoom(to: number) {
    const el = viewport.current!
    const x = (el.scrollLeft + el.clientWidth / 2) / zoom
    const y = (el.scrollTop + el.clientHeight / 2) / zoom
    setZoom(to)
    requestAnimationFrame(() => el.scrollTo(x * to - el.clientWidth / 2, y * to - el.clientHeight / 2))
  }
  function reset() {
    changeZoom(1)
    hover(null)
  }
  return (
    <section className={'map' + (expanded ? ' expanded' : '')} aria-label="任务构建与协同进化流程图">
      <div className="map-content" ref={box}>
        <div
          className="viewport"
          ref={viewport}
          style={{ cursor: zoom > 1 ? 'grab' : undefined }}
          onPointerDown={(e) => {
            if (zoom === 1 || e.pointerType === 'touch' || (e.target as Element).closest('button,path'))
              return
            const el = e.currentTarget
            drag.current = { x: e.clientX, y: e.clientY, top: el.scrollTop, left: el.scrollLeft }
            el.setPointerCapture(e.pointerId)
          }}
          onPointerMove={(e) => {
            const from = drag.current
            if (from)
              e.currentTarget.scrollTo(from.left + from.x - e.clientX, from.top + from.y - e.clientY)
          }}
          onLostPointerCapture={() => {
            drag.current = null
          }}
        >
          <div className="sheet" style={{ width: zoom * 100 + '%', height: zoom * 100 + '%' }}>
            <div
              className="drawing"
              style={{
                transform: 'scale(' + zoom + ')',
                width: 100 / zoom + '%',
                height: 100 / zoom + '%',
              }}
            >
              <div className="map-title">
                <h1>任务构建与协同进化</h1>
                <div className="map-run-bar flex items-center">
                  <Database size={15} />
                  {isLive && runs.length > 0 ? (
                    <select
                      className="map-run-select mono"
                      aria-label="切换本地实验批次"
                      value={activeRun}
                      onChange={(e) => selectRun(e.target.value)}
                    >
                      {runs.map((r) => (
                        <option key={r.id} value={r.id}>
                          {r.name}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <span className="mono">{snapshot.runName || 'ext_stage01'}</span>
                  )}
                  <span className="divider" />
                  <span>{isLive ? '实时本地数据' : '静态快照'}</span>
                  {isLive && (
                    <button
                      type="button"
                      className="map-refresh-btn"
                      title="刷新当前批次数据"
                      aria-label="刷新当前批次数据"
                      onClick={refresh}
                    >
                      <RefreshCw size={13} className={loading ? 'animate-spin' : ''} />
                    </button>
                  )}
                </div>
              </div>
              <svg
                className="tracks"
                viewBox={'0 0 ' + width + ' ' + height}
                preserveAspectRatio="none"
                aria-hidden
              >
                {lines.map((id) => {
                  const stroke = (id === 'pipeline' ? 8 : 5.5) * (mobile ? 0.7 : 1)
                  return (
                    <g
                      key={id}
                      style={{ color: colorOf(id), opacity: active.includes(id) ? 1 : 0.15 }}
                      className="route"
                    >
                      {id === 'transfer' && (
                        <path
                          d={pathData(paths[id])}
                          fill="none"
                          stroke="var(--paper)"
                          strokeWidth={stroke + 9}
                        />
                      )}
                      <path
                        d={pathData(paths[id])}
                        stroke={colorOf(id)}
                        strokeWidth={stroke}
                        strokeLinejoin="round"
                        strokeDasharray={pending(id) ? (mobile ? '9 6' : '15 10') : undefined}
                        fill="none"
                      />
                      {arrows(id, paths[id], mobile)}
                    </g>
                  )
                })}
                {lines.map((id) => (
                  <path
                    key={id}
                    className="hit"
                    d={pathData(paths[id])}
                    strokeWidth={mobile ? 16 : 25}
                    fill="none"
                    stroke="transparent"
                    {...bind(id)}
                  />
                ))}
              </svg>
              <Beams map={map} dark={dark} paused={paused} active={active} />
              {stationIds.map((id, i) => {
                const Icon = symbols[id]
                const loopFocus = focus && isLoop(focus) ? focus : null
                const dim = loopFocus && !ends[loopFocus].includes(id)
                const stageJobs = runningJobs.filter((j) => j.currentStage === id)
                const isRunningHere = stageJobs.length > 0
                const maxRunningIdx = runningJobs.reduce(
                  (acc, j) => Math.max(acc, stationIds.indexOf(j.currentStage as (typeof stationIds)[number])),
                  -1,
                )
                const isPassedBefore = maxRunningIdx > 0 && i < maxRunningIdx && !isRunningHere
                return (
                  <button
                    key={id}
                    {...bind(id)}
                    data-station={id}
                    className={[
                      'station',
                      i > 1 ? 'transfer' : '',
                      id === 'S4' ? 'hub' : '',
                      selected === id ? 'selected' : '',
                      isRunningHere ? 'live-running' : '',
                      isPassedBefore ? 'live-done' : '',
                      dim ? 'dim' : '',
                    ].join(' ')}
                    style={
                      {
                        ...position(stops[id]),
                        '--node': isRunningHere
                          ? 'var(--positive)'
                          : colorOf(loopFocus && !dim ? loopFocus : id),
                      } as CSSProperties
                    }
                  >
                    {isRunningHere && (
                      <span className="live-stage-tag mono">
                        <i />
                        {stageJobs.length > 1
                          ? `并行 ×${stageJobs.length}`
                          : `执行中 · ${Math.round(stageJobs[0].elapsedSec ?? 0)}s`}
                      </span>
                    )}
                    {isRunningHere && (
                      <div className="stage-hover-popover" role="tooltip">
                        <div className="popover-head mono">
                          <span>{stageName(id) || specs[id].name} · 并行任务 ({stageJobs.length})</span>
                        </div>
                        {stageJobs.map((j) => (
                          <div
                            key={j.id}
                            className="popover-job-row"
                            onClick={(ev) => {
                              ev.stopPropagation()
                              onSelectJob?.(j.id)
                            }}
                          >
                            <div className="flex items-center justify-between gap-2 mono">
                              <strong>
                                {j.action} · {j.repo}
                              </strong>
                              <span>{Math.round(j.elapsedSec ?? 0)}s</span>
                            </div>
                            <div className="popover-job-line mono">{j.latestLine}</div>
                          </div>
                        ))}
                      </div>
                    )}
                    <span className="stage-name mono">{stageName(id)}</span>
                    <span className="stop">
                      {isRunningHere && <span className="radar-ring" aria-hidden />}
                      <Icon aria-hidden size={21} strokeWidth={1.85} />
                    </span>
                    <span className="stop-copy">
                      <strong data-stage={stageName(id)}>{specs[id].name}</strong>
                      <span className="reading">{specs[id].metric}</span>
                    </span>
                  </button>
                )
              })}
              {loopIds.map((id) => {
                const Icon = loopIcons[id]
                return (
                  <button
                    key={id}
                    {...bind(id)}
                    data-loop={id}
                    className="route-label flex items-center"
                    style={{
                      ...position(labels[id]),
                      color: colorOf(id),
                      opacity: active.includes(id) ? 1 : 0.24,
                    }}
                  >
                    <Icon aria-hidden size={18} />
                    <span>{specs[id].name}</span>
                  </button>
                )
              })}
              <div className="legend flex items-center">
                <span>
                  <i />
                  已实测跑通
                </span>
                <span>
                  <i />
                  待压测或量化
                </span>
              </div>
            </div>
          </div>
        </div>
        <div className="map-tools flex items-center">
          <button
            aria-label="缩小"
            title="缩小"
            disabled={zoom === 1}
            onClick={() => changeZoom(zoom - 0.25)}
          >
            <Minus />
          </button>
          <button className="scale mono" title="重置视图" aria-label="重置视图" onClick={reset}>
            {zoom === 1 ? <Scan /> : Math.round(zoom * 100) + '%'}
          </button>
          <button
            aria-label="放大"
            title="放大"
            disabled={zoom === 2}
            onClick={() => changeZoom(zoom + 0.25)}
          >
            <Plus />
          </button>
          <button
            aria-label={expanded ? '退出全屏' : '全屏流程图'}
            title={expanded ? '退出全屏' : '全屏流程图'}
            onClick={expand}
          >
            {expanded ? <Minimize /> : <Maximize />}
          </button>
        </div>
      </div>
    </section>
  )
}
