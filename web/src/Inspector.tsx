import { useEffect, useState } from 'react'
import {
  ArrowUpRight,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  ChartNoAxesCombined,
  GitFork,
  GitPullRequest,
  Play,
  ScanLine,
} from 'lucide-react'
import type { RepoDetail, RunSnapshot } from './liveData'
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
  snapshot: RunSnapshot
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

export function Inspector({ target, snapshot, navigate, step, onLaunchStage }: Props) {
  const item = specs[target]
  const loop = isLoop(target)
  const title = targetName(target)
  const trend = target === 'S4' || target === 'verifier'
  const showRepoBrowser = target === 'IN' || target === 'S0' || target === 'S1'
  const showTaskDrilldown =
    target === 'S2' ||
    target === 'S3' ||
    target === 'S4' ||
    target === 'OUT' ||
    target === 'pipeline' ||
    target === 'verifier' ||
    target === 'preference'
  const showBankDrilldown = target === 'transfer' || target === 'mining'
  const [expandedCand, setExpandedCand] = useState<string | null>(null)
  const [expandedHarbor, setExpandedHarbor] = useState<string | null>(null)
  const repoDetails: RepoDetail[] =
    snapshot.repoDetails && snapshot.repoDetails.length > 0
      ? snapshot.repoDetails
      : (snapshot.repos || []).map((r) => ({
          repo: r,
          status: 'PASS',
          license: 'OSI',
          totalPy: 0,
          corePy: 0,
          headSha: '',
          stage0ElapsedSec: 0,
          docker: { image: '', note: '', depRepairAttempts: 0 },
          funnel: {},
          candidates: [],
          tasks: (snapshot.tasks || [])
            .filter((t) => t.repo === r)
            .map((t) => ({
              id: t.id,
              issue: t.issue,
              status: t.status,
              finalBucket: t.finalBucket,
              rlvrEligible: t.rlvrEligible,
            })),
        }))
  const [activeRepo, setActiveRepo] = useState<string>(repoDetails[0]?.repo || '')
  const [repoQuery, setRepoQuery] = useState('')
  const [repoFilter, setRepoFilter] = useState<'all' | 'pass' | 'fail'>('all')
  const filteredRepos = repoDetails.filter((rd) => {
    const okStatus =
      repoFilter === 'all' ? true : repoFilter === 'pass' ? rd.status === 'PASS' : rd.status !== 'PASS'
    const q = repoQuery.trim().toLowerCase()
    const okQuery = !q || `${rd.repo} ${rd.license} ${rd.headSha}`.toLowerCase().includes(q)
    return okStatus && okQuery
  })
  useEffect(() => {
    if (filteredRepos.length > 0 && !filteredRepos.some((r) => r.repo === activeRepo)) {
      setActiveRepo(filteredRepos[0].repo)
    }
  }, [filteredRepos, activeRepo])
  const selectedRepo = filteredRepos.find((r) => r.repo === activeRepo) || filteredRepos[0] || repoDetails[0]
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

      {showRepoBrowser && repoDetails.length > 0 && (
        <div className="repo-browser">
          <div className="repo-browser-head flex items-center justify-between flex-wrap">
            <h3 className="flex items-center">
              <GitFork size={16} />
              所有输入源仓库（{filteredRepos.length} / {repoDetails.length}）
            </h3>
            <span className="text-[12.5px] text-[var(--muted)]">
              左侧支持搜索与状态筛选（几十个仓库也不撑高页面），右侧实时检视所选仓库档案
            </span>
          </div>

          <div className="repo-master-detail">
            <aside className="repo-sidebar">
              <div className="sidebar-controls">
                <input
                  type="search"
                  className="sidebar-search"
                  placeholder="搜索仓库名 / 许可..."
                  aria-label="搜索输入源仓库"
                  value={repoQuery}
                  onChange={(e) => setRepoQuery(e.target.value)}
                />
                <div className="sidebar-filter-row" role="group" aria-label="按准入状态筛选仓库">
                  {(
                    [
                      ['all', `全部 ${repoDetails.length}`],
                      ['pass', `通过 ${repoDetails.filter((r) => r.status === 'PASS').length}`],
                      ['fail', `淘汰 ${repoDetails.filter((r) => r.status !== 'PASS').length}`],
                    ] as const
                  ).map(([k, lbl]) => (
                    <button
                      key={k}
                      type="button"
                      aria-pressed={repoFilter === k}
                      onClick={() => setRepoFilter(k)}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>
              <div className="repo-list-scroll" role="tablist" aria-label="输入源仓库列表">
                {filteredRepos.map((rd) => {
                  const active = rd.repo === selectedRepo?.repo
                  const scanned = rd.funnel?.commits_scanned ?? 0
                  const passed = rd.funnel?.static_passed ?? 0
                  return (
                    <button
                      key={rd.repo}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      className="repo-list-item"
                      onClick={() => setActiveRepo(rd.repo)}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <strong className="mono truncate">{rd.repo}</strong>
                        <span className={'repo-pill-status ' + (rd.status === 'PASS' ? 'pass' : 'fail')}>
                          {rd.status}
                        </span>
                      </div>
                      <div className="repo-pill-meta mono">
                        {rd.license} · {scanned ? `${scanned}→${passed} 静态` : `${rd.tasks.length} 题`} · {rd.tasks.length} 任务
                      </div>
                    </button>
                  )
                })}
                {filteredRepos.length === 0 && (
                  <div className="p-4 text-[12.5px] text-[var(--muted)]">没有匹配的仓库</div>
                )}
              </div>
            </aside>

            {selectedRepo && (
              <div className="repo-detail-card">
              <div className="repo-detail-grid">
                <div className="repo-detail-col">
                  <h4>Stage 0 准入与 Docker 镜像</h4>
                  <dl className="repo-kv mono">
                    <div>
                      <dt>仓库 / HEAD</dt>
                      <dd>
                        {selectedRepo.repo} {selectedRepo.headSha ? `@ ${selectedRepo.headSha}` : ''}
                      </dd>
                    </div>
                    <div>
                      <dt>开源许可 / 耗时</dt>
                      <dd>
                        {selectedRepo.license}
                        {selectedRepo.stage0ElapsedSec ? ` · ${selectedRepo.stage0ElapsedSec}s` : ''}
                      </dd>
                    </div>
                    {selectedRepo.totalPy > 0 && (
                      <div>
                        <dt>Python 文件规模</dt>
                        <dd>
                          总计 {selectedRepo.totalPy} 个（核心 {selectedRepo.corePy} 个）
                        </dd>
                      </div>
                    )}
                    {selectedRepo.docker.image && (
                      <div>
                        <dt>构建镜像</dt>
                        <dd>{selectedRepo.docker.image}</dd>
                      </div>
                    )}
                    {selectedRepo.docker.note && (
                      <div>
                        <dt>构建记录</dt>
                        <dd>
                          {selectedRepo.docker.note} · 修补 {selectedRepo.docker.depRepairAttempts} 次
                        </dd>
                      </div>
                    )}
                  </dl>
                </div>

                <div className="repo-detail-col">
                  <h4>Stage 1A 静态筛选漏斗明细</h4>
                  {Object.keys(selectedRepo.funnel || {}).length > 0 ? (
                    <dl className="repo-kv mono">
                      <div>
                        <dt>扫描提交总数</dt>
                        <dd>{selectedRepo.funnel.commits_scanned ?? 0}</dd>
                      </div>
                      <div>
                        <dt>过滤：标题噪声</dt>
                        <dd>{selectedRepo.funnel.reject_subject_noise ?? 0}</dd>
                      </div>
                      <div>
                        <dt>过滤：文件形态不符</dt>
                        <dd>{selectedRepo.funnel.reject_file_shape ?? 0}</dd>
                      </div>
                      <div>
                        <dt>过滤：改动量 / Hunk / 新特性</dt>
                        <dd>
                          {(selectedRepo.funnel.reject_churn_bounds ?? 0) +
                            (selectedRepo.funnel.reject_hunk_count ?? 0) +
                            (selectedRepo.funnel.reject_new_api_feature ?? 0)}
                        </dd>
                      </div>
                      <div>
                        <dt>静态初筛通过</dt>
                        <dd className="font-bold text-[var(--positive)]">
                          {selectedRepo.funnel.static_passed ?? 0}
                        </dd>
                      </div>
                    </dl>
                  ) : (
                    <p className="text-[13px] text-[var(--muted)]">
                      请在本地工作台查看完整 Stage 1A 漏斗明细。
                    </p>
                  )}
                </div>

                <div className="repo-detail-col">
                  <h4>探测候选与产出任务（点击直接解剖）</h4>
                  <div className="repo-item-list">
                    {selectedRepo.tasks.map((tk) => (
                      <button
                        key={tk.id}
                        type="button"
                        className="repo-task-jump"
                        onClick={() => navigate('task', tk.issue)}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <strong className="mono">#{tk.issue} · {tk.id}</strong>
                          <span className="inline-flex items-center gap-1 text-[var(--accent)]">
                            解剖此题 <ArrowUpRight size={14} />
                          </span>
                        </div>
                        <div className="text-[12px] text-[var(--muted)] mono">
                          状态：{tk.status}
                          {tk.rlvrEligible ? ' · RL 训练池 (rlvr_train)' : tk.finalBucket ? ` · ${tk.finalBucket}` : ''}
                        </div>
                      </button>
                    ))}
                    {selectedRepo.candidates.length > 0 && (
                      <div className="repo-cand-list">
                        <span className="text-[12px] text-[var(--muted)]">
                          Stage 1B 探测记录（{selectedRepo.candidates.length} 条 · 点击展开）：
                        </span>
                        {selectedRepo.candidates.map((c) => {
                          const open = expandedCand === c.candidateId
                          return (
                            <button
                              key={c.candidateId}
                              type="button"
                              className={'repo-cand-row' + (open ? ' open' : '')}
                              onClick={() => setExpandedCand(open ? null : c.candidateId)}
                            >
                              <div className="flex items-center justify-between gap-2 mono text-[12px] w-full">
                                <span>{c.commitSha}</span>
                                <span
                                  className={
                                    c.status === 'PASS_STAGE1'
                                      ? 'text-[var(--positive)] font-semibold'
                                      : 'text-[var(--negative)]'
                                  }
                                >
                                  {c.status} · F2P {c.f2pCount}
                                </span>
                              </div>
                              <div className="text-[12px] text-[var(--copy)] truncate w-full" title={c.subject}>
                                {c.subject}
                              </div>
                              {open && (
                                <div className="repo-cand-extra">
                                  <div className="mono text-[11.5px] text-[var(--muted)]">
                                    候选 ID：{c.candidateId}
                                  </div>
                                  <div className="text-[12px] text-[var(--copy)]">{c.subject}</div>
                                  {c.rejectReason && (
                                    <div className="text-[11.5px] text-[var(--negative)] mono">
                                      淘汰原因：{c.rejectReason}
                                    </div>
                                  )}
                                </div>
                              )}
                            </button>
                          )
                        })}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
            )}
          </div>
        </div>
      )}

      {showTaskDrilldown && (snapshot.tasks || []).length > 0 && (
        <div className="repo-browser">
          <div className="repo-browser-head flex items-center justify-between flex-wrap">
            <h3 className="flex items-center">
              <GitPullRequest size={16} />
              {target === 'S2'
                ? 'Stage 2 · 全部题目冻结与淘汰清单（点击任意题进入单题解剖台）'
                : target === 'S3'
                  ? 'Stage 3 · 强弱模型断网实测对比（点击任意题进入单题解剖台）'
                  : target === 'S4' || target === 'verifier'
                    ? 'Stage 4 · 协同演化与机械门禁清单（点击任意题查看 UT / Oracle / 门禁）'
                    : target === 'OUT' || target === 'preference'
                      ? `标准化交付物 · Harbor 任务包与 DPO 难负例（共 ${snapshot.pairs} 条，去重 ${snapshot.uniquePairs} 条）`
                      : '全链路任务产出总览（点击任意题直达单题解剖台）'}
            </h3>
            <span className="text-[12.5px] text-[var(--muted)]">
              共 {snapshot.tasks.length} 道任务 · 每项均可直接点开检视
            </span>
          </div>
          <div className="stage-drill-grid">
            {snapshot.tasks.map((tk) => {
              const gap = tk.tests
                ? Math.round(
                    100 *
                      (tk.tests.strong.passed / tk.tests.strong.total -
                        tk.tests.weak.passed / tk.tests.weak.total) *
                      10,
                  ) / 10
                : null
              const isHarborOpen = expandedHarbor === tk.id
              return (
                <div key={tk.id} className="stage-drill-card">
                  <div className="flex items-center justify-between gap-2">
                    <strong className="mono text-[14px]">
                      {tk.repo} #{tk.issue}
                    </strong>
                    <span
                      className={
                        'repo-pill-status ' +
                        (tk.rlvrEligible || tk.status === 'FROZEN_PASS'
                          ? 'pass'
                          : tk.tests
                            ? 'mid'
                            : 'fail')
                      }
                    >
                      {tk.rlvrEligible || tk.status === 'FROZEN_PASS'
                        ? 'RL 训练池'
                        : tk.tests
                          ? tk.finalBucket || tk.tests.bucket
                          : 'Stage 2 淘汰'}
                    </span>
                  </div>
                  <div className="mono text-[12px] text-[var(--muted)]">{tk.id}</div>
                  {tk.tests ? (
                    <div className="text-[12.5px] text-[var(--copy)] mono">
                      强模型 {tk.tests.strong.passed}/{tk.tests.strong.total} · 弱模型{' '}
                      {tk.tests.weak.passed}/{tk.tests.weak.total} · 分差 {gap! > 0 ? `+${gap}%` : `${gap}%`}
                    </div>
                  ) : (
                    <div className="text-[12.5px] text-[var(--negative)]">
                      淘汰原因：{tk.rejectReason || 'pair < 3，未进入 Stage 3/4'}
                    </div>
                  )}
                  <div className="stage-drill-actions flex flex-wrap items-center">
                    <button
                      type="button"
                      className="repo-task-btn inline-flex items-center"
                      onClick={() => navigate('task', tk.issue)}
                    >
                      打开单题解剖台 <ArrowUpRight size={14} />
                    </button>
                    {tk.harbor && (
                      <button
                        type="button"
                        className="repo-task-btn secondary inline-flex items-center"
                        onClick={() => setExpandedHarbor(isHarborOpen ? null : tk.id)}
                      >
                        {isHarborOpen ? '收起' : '查看'} {tk.harbor.file}
                      </button>
                    )}
                  </div>
                  {isHarborOpen && tk.harbor && (
                    <pre className="stage-harbor-pre mono">{tk.harbor.metadata}</pre>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      )}

      {showBankDrilldown && (
        <div className="repo-browser">
          <div className="repo-browser-head flex items-center justify-between flex-wrap">
            <h3 className="flex items-center">
              <BookOpen size={16} />
              {target === 'transfer'
                ? `飞轮 ④ · 可回灌的脱敏避坑经验（共 ${snapshot.rules.length} 条，点击任意项前往完整经验库）`
                : '飞轮 ③ · 失败模式定向挖题卡片（基于已沉淀失败模式加权 Stage 1A 挖掘）'}
            </h3>
            <button
              type="button"
              className="repo-task-btn inline-flex items-center"
              onClick={() => navigate('bank')}
            >
              打开完整协同经验库 <ArrowUpRight size={14} />
            </button>
          </div>
          <div className="stage-drill-grid">
            {(snapshot.rules || []).map((r, idx) => (
              <button
                key={idx}
                type="button"
                className="stage-drill-card clickable"
                onClick={() => navigate('bank')}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="repo-pill-status mid">{r.layer}</span>
                  <span className="text-[12px] text-[var(--accent)] inline-flex items-center gap-1">
                    去经验库查看 <ArrowUpRight size={13} />
                  </span>
                </div>
                <div className="text-[13px] font-semibold text-[var(--ink)]">{r.anti_pattern}</div>
                <div className="text-[12px] text-[var(--muted)]">护栏：{r.guardrail_check}</div>
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  )
}
