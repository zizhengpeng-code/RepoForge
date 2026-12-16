import { useCallback, useEffect, useState } from 'react'
import fallbackSnapshot from './snapshot.json'

export type SnapshotTask = (typeof fallbackSnapshot)['tasks'][number] & {
  rejectReason?: string
  finalBucket?: string
  rlvrEligible?: boolean
}

export interface RepoCandidate {
  candidateId: string
  commitSha: string
  subject: string
  status: string
  rejectReason?: string
  f2pCount: number
}

export interface RepoDetail {
  repo: string
  status: string
  rejectReason?: string
  license: string
  totalPy: number
  corePy: number
  headSha: string
  stage0ElapsedSec: number
  docker: {
    image: string
    note: string
    depRepairAttempts: number
  }
  funnel: Record<string, number>
  candidates: RepoCandidate[]
  tasks: {
    id: string
    issue: string
    status: string
    finalBucket?: string
    rlvrEligible?: boolean
  }[]
}

export type RunSnapshot = Omit<typeof fallbackSnapshot, 'tasks'> & {
  tasks: SnapshotTask[]
  repoDetails?: RepoDetail[]
  runName?: string
  availableRuns?: string[]
}

export interface TaskDetailData {
  taskId: string
  exists: boolean
  instruction?: string
  reproduceScript?: string
  ut?: { file: string; code: string; testCount: number }
  oracle?: { origTestPatch: string; goldenPatch: string }
  mechanicalGate?: {
    traps: string[]
    alternatives: string[]
    millState: string
    millVerdict: string
    promoteToRlPool: boolean
    recommendedActions: string[]
    rules: string[]
  }
}

export interface RunOption {
  id: string
  name: string
  path: string
}

const isHttp = () => typeof window !== 'undefined' && window.location.protocol.startsWith('http')

export function useTaskDetail(runName: string | undefined, taskId: string | undefined) {
  const [detail, setDetail] = useState<TaskDetailData | null>(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (!isHttp() || !taskId) {
      setDetail(null)
      return
    }
    let cancelled = false
    setLoading(true)
    const params = new URLSearchParams({ task_id: taskId })
    if (runName) params.set('run', runName)
    fetch(`/api/task-detail?${params.toString()}`, { cache: 'no-store' })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!cancelled) setDetail(data)
      })
      .catch(() => {
        if (!cancelled) setDetail(null)
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [runName, taskId])

  return { detail, loading }
}

export function useLiveSnapshot() {
  const [snapshot, setSnapshot] = useState<RunSnapshot>({
    ...fallbackSnapshot,
    runName: 'ext_stage01',
    availableRuns: ['ext_stage01'],
  })
  const [runs, setRuns] = useState<RunOption[]>([{ id: 'ext_stage01', name: 'ext_stage01', path: '' }])
  const [activeRun, setActiveRun] = useState<string>('ext_stage01')
  const [isLive, setIsLive] = useState(false)
  const [loading, setLoading] = useState(false)

  const fetchSnapshot = useCallback(async (runId?: string) => {
    if (!isHttp()) return
    setLoading(true)
    try {
      const runsRes = await fetch('/api/runs', { cache: 'no-store' })
      if (runsRes.ok) {
        const runsJson = await runsRes.json()
        if (Array.isArray(runsJson.runs) && runsJson.runs.length > 0) {
          setRuns(runsJson.runs)
        }
      }
      const query = runId ? `?run=${encodeURIComponent(runId)}` : ''
      const snapRes = await fetch(`/api/snapshot${query}`, { cache: 'no-store' })
      if (snapRes.ok) {
        const snapJson = (await snapRes.json()) as RunSnapshot
        setSnapshot(snapJson)
        if (snapJson.runName) setActiveRun(snapJson.runName)
        setIsLive(true)
      }
    } catch {
      setIsLive(false)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    fetchSnapshot()
  }, [fetchSnapshot])

  const selectRun = useCallback(
    (runId: string) => {
      setActiveRun(runId)
      fetchSnapshot(runId)
    },
    [fetchSnapshot],
  )

  const refresh = useCallback(() => {
    fetchSnapshot(activeRun)
  }, [activeRun, fetchSnapshot])

  return { snapshot, runs, activeRun, selectRun, refresh, isLive, loading }
}
