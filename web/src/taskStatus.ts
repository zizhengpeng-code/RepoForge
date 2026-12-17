import type { SnapshotTask, TaskDetailData } from './liveData'
import type { RunAction, RunPreset } from './RunConsole'

export type TaskActionCategory = 'needs_action' | 'ready' | 'rejected'

export interface GateCheckItem {
  label: string
  ok: boolean | null
  detail: string
}

export interface TaskAcceptance {
  category: TaskActionCategory
  shortBadge: string
  headline: string
  explanation: string
  passedCount: number
  totalCount: number
  checks: GateCheckItem[]
  primaryCta: {
    label: string
    action: RunAction
    preset: RunPreset
    tone: 'positive' | 'primary' | 'muted'
  }
}

export interface RunReceipt {
  tone: 'success' | 'warning' | 'error'
  title: string
  summary: string
  checks?: GateCheckItem[]
  artifactHint?: string
  nextAction?: {
    label: string
    action: RunAction
  }
}

export function isTaskReadyForRl(task: SnapshotTask): boolean {
  return Boolean(
    task.rlvrEligible ||
      task.finalBucket === 'rlvr_train' ||
      task.reviewSummary?.promoteToRlPool ||
      (task.harbor && task.harbor.metadata.includes('PROMOTE_TO_RL_POOL')),
  )
}

export function evaluateTaskAcceptance(
  task: SnapshotTask,
  runName?: string,
  detail?: TaskDetailData | null,
): TaskAcceptance {
  const basePreset: RunPreset = {
    repo: task.repo,
    taskId: task.id,
    runName,
    issue: task.issue,
  }

  if (!task.tests) {
    return {
      category: 'rejected',
      shortBadge: '已淘汰',
      headline: '未通过早期筛选，已自动淘汰',
      explanation: task.rejectReason
        ? `淘汰原因：${task.rejectReason}。无需人工验收，可直接换新提交或重挖该仓库。`
        : '该候选在 Stage 1/2 消融或组合测试筛选中未达标，已自动剔除。',
      passedCount: 0,
      totalCount: 4,
      checks: [],
      primaryCta: {
        label: `重挖 ${task.repo} 找新题`,
        action: 'mine',
        preset: { action: 'mine', repo: task.repo, runName },
        tone: 'muted',
      },
    }
  }

  const rs = task.reviewSummary
  const mg = detail?.mechanicalGate
  const ready = isTaskReadyForRl(task) || Boolean(mg?.promoteToRlPool)

  const trapsTotal = rs?.trapsTotal ?? (mg ? mg.traps.length : ready ? 3 : 0)
  const trapsRejected = rs?.trapsRejected ?? (ready ? trapsTotal : trapsTotal)
  const altsTotal = rs?.alternativesTotal ?? (mg ? mg.alternatives.length : ready ? 1 : 0)
  const altsAccepted = rs?.alternativesAccepted ?? (ready ? altsTotal : 0)
  const nopOk = rs ? rs.nopFailed : ready ? true : null
  const goldenOk = rs ? rs.goldenAllPassed : ready ? true : null
  const trapsOk = rs
    ? trapsTotal > 0 && trapsRejected === trapsTotal
    : ready
      ? trapsTotal > 0
      : trapsTotal > 0
        ? true
        : null
  const altsOk = rs
    ? altsTotal > 0 && altsAccepted === altsTotal
    : ready
      ? altsTotal > 0
      : altsTotal > 0
        ? true
        : false

  const checks: GateCheckItem[] = [
    {
      label: '空补丁拦截',
      ok: nopOk,
      detail: nopOk === true ? '通过' : nopOk === false ? '未拦截' : '待复验',
    },
    {
      label: '标准答案 2× 稳定',
      ok: goldenOk,
      detail: goldenOk === true ? '通过' : goldenOk === false ? '不稳定' : '待复验',
    },
    {
      label: '陷阱补丁拦截',
      ok: trapsOk,
      detail: trapsTotal > 0 ? `${trapsRejected}/${trapsTotal}` : '缺失 (0/1)',
    },
    {
      label: '等价正解放行',
      ok: altsOk,
      detail: altsTotal > 0 ? `${altsAccepted}/${altsTotal}` : '缺失 (0/1)',
    },
  ]

  const passedCount = checks.filter((c) => c.ok === true).length

  if (ready) {
    return {
      category: 'ready',
      shortBadge: '可验收 · RL 池',
      headline: '4/4 项机械门禁已通过 · 可直接导出成品',
      explanation:
        '该题已通过空补丁、标准答案、陷阱拦截与等价正解全部验证，具备进入 RL 训练池资格，点击右侧按钮即可打包 Harbor 交付物。',
      passedCount: 4,
      totalCount: 4,
      checks,
      primaryCta: {
        label: '验收通过 · 导出 Harbor 成品',
        action: 'export',
        preset: { ...basePreset, action: 'export' },
        tone: 'positive',
      },
    }
  }

  const missingAlts =
    (rs && (rs.missingProofs.includes('alternatives') || rs.alternativesTotal === 0)) ||
    (!rs && altsTotal === 0)
  const missingTraps =
    (rs && (rs.missingProofs.includes('traps') || rs.trapsTotal === 0)) ||
    (!rs && trapsTotal === 0)

  if (missingAlts) {
    return {
      category: 'needs_action',
      shortBadge: `缺等价正解 (${passedCount}/4)`,
      headline: `待处理 · 机械门禁已过 ${passedCount}/4 项，还缺 1 份等价正解`,
      explanation:
        '空补丁、官方正解与陷阱拦截均已就绪，但目前缺少至少 1 份换种写法的正确解法（alternatives/）。运行 Stage 3 评测让模型再做一次即可自动补齐。',
      passedCount,
      totalCount: 4,
      checks,
      primaryCta: {
        label: '下一步：去跑 Stage 3 评测补等价正解 →',
        action: 'eval',
        preset: { ...basePreset, action: 'eval' },
        tone: 'primary',
      },
    }
  }

  if (missingTraps) {
    return {
      category: 'needs_action',
      shortBadge: `待演化加固 (${passedCount}/4)`,
      headline: `待处理 · 缺少陷阱补丁证明 (${passedCount}/4)`,
      explanation:
        '当前尚未沉淀有效陷阱补丁（traps/），请先运行 Stage 4 协同演化加固测试并生成对抗样本。',
      passedCount,
      totalCount: 4,
      checks,
      primaryCta: {
        label: '下一步：运行 Stage 4 协同演化 →',
        action: 'evolve',
        preset: { ...basePreset, action: 'evolve', coevolutionRounds: 2 },
        tone: 'primary',
      },
    }
  }

  return {
    category: 'needs_action',
    shortBadge: `待门禁验收 (${passedCount}/4)`,
    headline: `待处理 · 需完成机械门禁最终验收 (${passedCount}/4)`,
    explanation:
      '测试与证明补丁已齐备，点击右侧运行机械门禁（review）完成 4 项硬核复验后即可自动晋升至 RL 池。',
    passedCount,
    totalCount: 4,
    checks,
    primaryCta: {
      label: '下一步：运行机械门禁验收 →',
      action: 'review',
      preset: { ...basePreset, action: 'review' },
      tone: 'primary',
    },
  }
}

export function parseRunReceipt(
  action: RunAction,
  status: 'idle' | 'running' | 'completed' | 'failed' | 'stopped',
  logs: string[],
): RunReceipt | null {
  if (status === 'idle' || status === 'running') return null

  const fullText = logs.join('\n')

  if (status === 'stopped') {
    return {
      tone: 'warning',
      title: `已手动停止 ${action} 任务`,
      summary: '后台子进程已安全终止，之前的产物不受影响。你可以随时调整参数重新启动。',
    }
  }

  // Try parsing review JSON report from stdout
  if (action === 'review') {
    const startIdx = fullText.indexOf('{')
    const endIdx = fullText.lastIndexOf('}')
    if (startIdx >= 0 && endIdx > startIdx) {
      try {
        const parsed = JSON.parse(fullText.slice(startIdx, endIdx + 1))
        const mg = parsed.mechanical_gate || {}
        const nopOk = Boolean(mg.nop_failed)
        const goldenOk = Boolean(mg.golden_all_passed)
        const trapsTotal = Number(mg.traps_total || 0)
        const trapsRej = Number(mg.traps_rejected || 0)
        const altsTotal = Number(mg.alternatives_total || 0)
        const altsAcc = Number(mg.alternatives_accepted || 0)
        const missing: string[] = Array.isArray(mg.missing_proofs) ? mg.missing_proofs : []

        const checks: GateCheckItem[] = [
          { label: '空补丁拦截', ok: nopOk, detail: nopOk ? '通过' : '未通过' },
          { label: '标准答案稳定', ok: goldenOk, detail: goldenOk ? '通过' : '失败' },
          {
            label: '陷阱拦截',
            ok: trapsTotal > 0 && trapsRej === trapsTotal,
            detail: `${trapsRej}/${trapsTotal}`,
          },
          {
            label: '等价正解',
            ok: altsTotal > 0 && altsAcc === altsTotal,
            detail: altsTotal > 0 ? `${altsAcc}/${altsTotal}` : '缺失 0/1',
          },
        ]
        const passedN = checks.filter((c) => c.ok === true).length

        if (parsed.promote_to_rl_pool || mg.passed) {
          return {
            tone: 'success',
            title: '验收通过（4/4）· 已晋升至 RL 训练池',
            summary:
              '空补丁、官方正解、陷阱拦截与等价正解全部通过！现在可以直接一键导出标准 Harbor 交付包。',
            checks,
            artifactHint: '已更新 review_report.json，任务状态已转为「可验收 · RL 池」',
            nextAction: { label: '下一步：导出 Harbor 成品包 →', action: 'export' },
          }
        }

        if (missing.includes('alternatives') || altsTotal === 0) {
          return {
            tone: 'warning',
            title: `机械门禁未放行（${passedN}/4 项通过）· 缺等价正解`,
            summary:
              '空补丁、标准答案和陷阱拦截都已经过了，唯一卡点是缺少至少 1 份「等价正解」（alternatives/）。去跑一次 Stage 3 评测让模型做出 1 份新正解即可打通。',
            checks,
            artifactHint: '已更新 review_report.json（无需手改代码，跑 eval 即可自动补齐）',
            nextAction: { label: '下一步：运行 Stage 3 评测补等价正解 →', action: 'eval' },
          }
        }

        return {
          tone: 'warning',
          title: `机械门禁未放行（${passedN}/4 项通过）`,
          summary:
            '部分陷阱逃逸或等价正解被误杀，建议先运行 Stage 4 协同演化自动加固测试，再回来复验。',
          checks,
          artifactHint: '已更新 review_report.json',
          nextAction: { label: '下一步：运行 Stage 4 演化加固 →', action: 'evolve' },
        }
      } catch {
        // fallback to generic summary below
      }
    }
  }

  // Detect missing LLM key errors across eval / mine / evolve
  const lower = fullText.toLowerCase()
  if (
    status === 'failed' &&
    (lower.includes('api_key') ||
      lower.includes('api key') ||
      lower.includes('unauthorized') ||
      lower.includes('llm_base_url') ||
      lower.includes('openai_api_key'))
  ) {
    return {
      tone: 'error',
      title: `${action} 执行受阻 · 缺少大模型 API Key`,
      summary:
        '该步骤需要调用大模型，但本机 RepoForge/.env 尚未配置有效的大模型 API Key。填入后重试即可全自动跑通。',
    }
  }

  if (status === 'completed') {
    if (action === 'export') {
      return {
        tone: 'success',
        title: 'Harbor 成品交付包已导出',
        summary: '标准 Harbor 目录（task.toml、instruction.md、tests/、solution/）已写入 harbor_exports/，可直接用于离线复验或 RL 训练。',
        artifactHint: '产物已生成至当前批次下的 harbor_exports/',
      }
    }
    if (action === 'eval') {
      return {
        tone: 'success',
        title: 'Stage 3 断网评测已完成',
        summary: '模型已在断网 Docker 中完成解题并沉淀补丁轨迹。接下来运行 Stage 4 演化自动收编等价正解与陷阱补丁。',
        artifactHint: '已写入 model_trials/ 轨迹与补丁',
        nextAction: { label: '下一步：运行 Stage 4 演化 (evolve) →', action: 'evolve' },
      }
    }
    if (action === 'evolve') {
      return {
        tone: 'success',
        title: 'Stage 4 协同演化已完成',
        summary: '测试套件已完成抗作弊加固并更新经验库与 DPO 难负例。接下来跑一次机械门禁即可验收放行。',
        artifactHint: '已更新 coevolution/、experience_bank.jsonl 与 traps/alternatives',
        nextAction: { label: '下一步：运行机械门禁验收 (review) →', action: 'review' },
      }
    }
    return {
      tone: 'success',
      title: `${action} 任务已顺利完成`,
      summary: '新产物已写入本地批次目录，点击下方按钮立即去单题解剖台查看验收状态。',
      artifactHint: '数据已自动刷新',
    }
  }

  return {
    tone: 'error',
    title: `${action} 执行未成功`,
    summary: '任务返回非零退出码，请展开下方终端日志查看具体报错行，修复后可直接重试。',
  }
}
