import { type Line, type Loop, type Station, stationIds } from './network'

export type Point = [number, number]
export type Geometry = {
  width: number
  height: number
  paths: Record<Line, Point[]>
  stops: Record<Station, Point>
  labels: Record<Loop, Point>
  mobile: boolean
}

function stopsAt(points: Point[]) {
  return Object.fromEntries(stationIds.map((id, i) => [id, points[i]])) as Record<Station, Point>
}

export function layout(w: number, h: number): Geometry {
  if (w < 840) return vertical(w, h)
  const width = Math.min(1680, Math.max(1180, w))
  const height = Math.max(454, (h * width) / w)
  const mid = Math.round(height * 0.484)
  const span = Math.min(width * 0.071, (mid - 72) * 0.69)
  const x = [0.074, 0.212, 0.35, 0.488, 0.626, 0.766, 0.906].map((p) => Math.round(p * width))
  const pipeline: Point[] = x.map((a) => [a, mid])
  const top = Math.round(Math.max(78, mid - 184))
  const low = Math.round(Math.min(height - 71, mid + 187))
  const corner = Math.min(42, Math.round((mid - top) * 0.245))
  // 依次连接斜线、竖线和水平线，各折角都落在 45° 网格上。
  function branch(start: number, end: number, a: number, b: number, y: number): Point[] {
    const v = Math.sign(y - mid)
    const d = Math.sign(b - a)
    const side = (i: number, p: number) => x[i] + Math.sign(p - x[i]) * 18
    const p1 = side(start, a),
      p2 = side(end, b)
    return [
      [p1, mid],
      [a, mid + v * Math.abs(a - p1)],
      [a, y - v * corner],
      [a + d * corner, y],
      [b - d * corner, y],
      [b, y - v * corner],
      [b, mid + v * Math.abs(b - p2)],
      [p2, mid],
    ]
  }
  const verifier = branch(5, 3, x[5] - span, x[3] - span, top)
  const preference = branch(5, 6, x[5] + span, x[6] + Math.min(span, width * 0.068), top)
  const cross = (x[4] + x[5]) / 2
  const mining = branch(5, 2, cross - 20, x[2] - span, low)
  const transfer = branch(6, 4, x[6] + Math.min(span, width * 0.068), cross + 20, low)
  function label(points: Point[], offset: number): Point {
    return [(points[3][0] + points[4][0]) / 2, points[3][1] + offset]
  }
  return {
    width,
    height,
    mobile: false,
    paths: { pipeline, verifier, preference, mining, transfer },
    stops: stopsAt(pipeline),
    labels: {
      verifier: label(verifier, -31),
      preference: label(preference, -31),
      mining: label(mining, -28),
      transfer: label(transfer, -28),
    },
  }
}

// 窄屏按阅读方向竖排，把换乘线分布在标签两侧，保留全部七站。
function vertical(w: number, h: number): Geometry {
  const width = Math.max(w, 320),
    height = Math.max(h, 648)
  const x = Math.round(width / 2) - 62
  const ys = stationIds.map((_, i) => 100 + (i * (height - 180)) / 6)
  const pipeline: Point[] = ys.map((y) => [x, y])
  const left = Math.max(x - 90, 36),
    right = Math.min(width - 30, width - x + 64)
  function branch(start: number, end: number, edge: number): Point[] {
    const a = ys[start],
      b = ys[end],
      turn = Math.sign(b - a)
    const dir = Math.sign(edge - x)
    const r = Math.min(28, Math.abs(b - a) * 0.3)
    return [
      [x, a],
      [x + dir * r, a + turn * r],
      [edge - dir * 15, a + turn * r],
      [edge, a + turn * (r + 15)],
      [edge, b - turn * (r + 15)],
      [edge - dir * 15, b - turn * r],
      [x + dir * r, b - turn * r],
      [x, b],
    ]
  }
  const verifier = branch(5, 3, left),
    preference = branch(5, 6, left)
  const mining = branch(5, 2, right),
    transfer = branch(6, 4, right - 24)
  return {
    width,
    height,
    mobile: true,
    paths: { pipeline, verifier, preference, mining, transfer },
    stops: stopsAt(pipeline),
    labels: {
      verifier: [left, ys[4]],
      preference: [left, (ys[5] + ys[6]) / 2],
      mining: [right, ys[3]],
      transfer: [right - 24, ys[5] + 6],
    },
  }
}

export const pathData = (points: Point[]) => 'M' + points.map((p) => p.join(',')).join(' L')

// 光束与站点共用折线坐标，按沿线实际距离插值，转角处保持匀速。
export function measure(points: Point[]) {
  const lengths = [0]
  points
    .slice(1)
    .forEach(([x, y], i) => lengths.push(lengths[i] + Math.hypot(x - points[i][0], y - points[i][1])))
  const length = lengths.at(-1)!
  function at(t: number): Point {
    if (t <= 0) return points[0]
    if (t >= length) return points.at(-1)!
    const i = lengths.findIndex((n) => n > t)
    const [x, y] = points[i - 1],
      [u, v] = points[i]
    const f = (t - lengths[i - 1]) / (lengths[i] - lengths[i - 1])
    return [x + (u - x) * f, y + (v - y) * f]
  }
  return { length, lengths, at }
}
