import { useEffect, useRef } from 'react'
import { measure, type Geometry, type Point } from './geometry'
import { ends, lines, stationIds, type Line } from './network'

type Props = {
  map: Geometry
  dark: boolean
  paused: boolean
  active: Line[]
}

export function Beams({ map, dark, paused, active }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const time = useRef(0)
  const visible = active.join(' ')
  const opacity = useRef([1, 1, 1, 1, 1])

  useEffect(() => {
    const el = canvas.current
    const ctx = el?.getContext('2d')
    if (!el || !ctx) return
    const { width, height, mobile } = map
    const dpr = Math.min(3, window.devicePixelRatio || 1)
    el.width = Math.round(width * dpr)
    el.height = Math.round(height * dpr)
    ctx.scale(dpr, dpr)
    ctx.lineCap = 'round'
    const styles = getComputedStyle(el)
    const tracks = lines.map((id) => ({
      id,
      ...measure(map.paths[id]),
      color: styles.getPropertyValue('--' + id).trim(),
      stops: (id === 'pipeline' ? stationIds : ends[id]).map((key) => map.stops[key]),
    }))
    const dot = ([x, y]: Point, r: number) => {
      ctx.beginPath()
      ctx.arc(x, y, r, 0, Math.PI * 2)
      ctx.fill()
    }
    let frame = 0,
      last = performance.now()
    const draw = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000)
      last = now
      if (!paused) time.current += dt
      ctx.clearRect(0, 0, width, height)
      ctx.globalCompositeOperation = dark ? 'lighter' : 'source-over'
      tracks.forEach(({ id, color, length, lengths, at, stops }, index) => {
        const goal = visible.includes(id) ? 1 : 0.15
        const alpha = (opacity.current[index] +=
          (goal - opacity.current[index]) * (paused ? 1 : Math.min(1, dt * 13)))
        const main = id === 'pipeline'
        const speed = (mobile ? 56 : 104) * (main ? 1.22 : 0.88)
        const period = length / (main ? 2 : 1)
        const phase = (speed * time.current + [0.32, 0.68, 0.43, 0.26, 0.8][index] * period) % period
        const tail = mobile ? 32 : 64
        for (let head = phase; head < length + tail; head += period) {
          const radius = (main ? 3.1 : 2.2) * (mobile ? 0.68 : 1)
          ctx.shadowColor = dark ? color : '#fff'
          ctx.fillStyle = '#fff'
          // 以轨道弧长裁切拖尾，只在折点分段，避免在弯道切角。
          const start = Math.max(0, head - tail),
            end = Math.min(head, length)
          const cuts = [start, ...lengths.filter((l) => l > start && l < end), end]
          ctx.globalAlpha = alpha
          ctx.shadowBlur = dark ? 5 : 0
          for (let i = 1; i < cuts.length; i++) {
            const t0 = cuts[i - 1],
              t1 = cuts[i]
            if (t1 <= t0) continue
            const [x, y] = at(t0),
              [u, v] = at(t1)
            const gradient = ctx.createLinearGradient(x, y, u, v)
            for (const fraction of [0, 0.4, 0.7, 1]) {
              const power = 1 - (head - t0 - (t1 - t0) * fraction) / tail
              gradient.addColorStop(fraction, 'rgba(255,255,255,' + power ** 2 + ')')
            }
            ctx.strokeStyle = gradient
            ctx.lineWidth = radius * 1.56
            ctx.beginPath()
            ctx.moveTo(x, y)
            ctx.lineTo(u, v)
            ctx.stroke()
          }
          if (head <= length) {
            ctx.shadowBlur = dark ? 9 : 4
            ctx.globalAlpha = alpha
            dot(at(head), radius * 1.52)
          }
        }
        ctx.shadowBlur = 0
        stops.forEach(([x, y], i) => {
          const dist = main ? lengths[i] : i * length
          const age = ((phase - dist + period * 2) % period) / speed
          if (age > 0.65) return
          const f = age / 0.65
          ctx.globalAlpha = alpha * (1 - f) * 0.36
          ctx.strokeStyle = color
          ctx.lineWidth = 1.7
          ctx.beginPath()
          ctx.arc(x, y, (mobile ? 16 : 22) + f * 24, 0, 2 * Math.PI)
          ctx.stroke()
        })
      })
      if (!paused) frame = requestAnimationFrame(draw)
    }
    draw(last)
    return () => cancelAnimationFrame(frame)
  }, [dark, map, paused, visible])

  return <canvas ref={canvas} aria-hidden className="beams" />
}
