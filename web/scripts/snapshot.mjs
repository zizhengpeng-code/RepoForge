import assert from 'node:assert/strict'
import { readFileSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'

// 限定实测批次，只导出界面需要的字段。补丁、提示词和运行目录均不进入前端。
const root = new URL('../../pilot_runs/ext_stage01/', import.meta.url)
const read = (path) => readFileSync(new URL(path, root), 'utf8').trim()
const stage = (n) => JSON.parse(read('stage' + n + '_report.json'))
const lines = (file) =>
  read('coevolution/' + file + '.jsonl')
    .split(/\r?\n/)
    .map((row) => JSON.parse(row))
const hash = (fields) => createHash('sha256').update(JSON.stringify(fields)).digest('hex').slice(0, 24)
const norm = (s) => s.trim().replace(/\s+/g, ' ').toLowerCase()
const patch = (s) => s.replace(/\r\n?/g, '\n').trim()
const unique = (items) => new Set(items).size

const s0 = stage(0),
  s1 = stage(1),
  s2 = stage(2),
  s3 = stage(3)
assert.equal(Object.keys(s1.docker_builds).length, 3)
assert(
  Object.values(s1.docker_builds).every(
    (b) => b.dep_repair_attempts === 0 && b.note.startsWith('built_fresh'),
  ),
)
assert.equal(unique(s1.exec_results.map((r) => r.candidate_id)), s1.probed_count)
assert.equal(unique(s2.tasks.map((r) => r.task_id)), s2.attempted_count)
const weak = JSON.parse(read('stage3_report_qwen.json'))
const trial = ({ ut_passed, ut_total, elapsed_sec, turns_used, infra_error, timed_out }) => {
  assert.equal(infra_error, false)
  assert(ut_passed >= 0 && ut_passed <= ut_total && ut_total > 0)
  return {
    passed: ut_passed,
    total: ut_total,
    seconds: elapsed_sec,
    turns: turns_used,
    timedOut: timed_out,
  }
}
const tasks = s2.tasks.map((t) => {
  const candidate = s1.exec_results.find((r) => r.candidate_id === t.candidate_id)
  const ablation = Object.entries(candidate.ablation_summary).map(([key, row]) => ({
    key,
    file: row.target,
    passed: row.passed_f2p_count,
    failed: row.failed_f2p_count,
  }))
  const issue = t.subject.match(/#(\d+)/)[1]
  const result = { repo: t.repo, issue, id: t.task_id, status: t.status, ablation }
  if (t.status === 'REJECT') {
    assert.match(t.reject_reason, /pair candidates \(1<3\)/)
    return { ...result, tests: null, harbor: null }
  }
  for (const key of ['golden_1', 'golden_2', 'golden_3']) {
    const check = t.calibration_3x[key]
    assert(check.applied && check.passed === 16 && check.total === 16)
  }
  assert(ablation.every((x) => x.failed >= 0 && x.passed >= 0 && x.failed + x.passed > 0))
  const strongTrial = trial(s3.decisions.find((d) => d.task_id === t.task_id).astra)
  const weakTrial = trial(weak.decisions.find((d) => d.task_id === t.task_id).qwen)
  const preview = issue === '11022'
  const file = preview ? 'task.preview.toml' : 'task.toml'
  const dir = preview ? 'harbor_evolved_preview/' + t.task_id + '.preview' : 'harbor_formal/' + t.task_id
  const metadata = read(dir + '/' + file)
    .split('\n')
    .filter((line) =>
      /^(task_id|difficulty|source_repository|commit_sha|bucket|reward_mode|exported_at|proof_traps_count|proof_alternatives_count|allow_internet) = /.test(
        line,
      ),
    )
    .join('\n')
  assert.match(metadata, /allow_internet = false/)
  return {
    ...result,
    tests: { strong: strongTrial, weak: weakTrial, pairs: t.n_pair_uts, bucket: t.bucket },
    harbor: { file, metadata },
  }
})
const poetry = tasks.find((t) => t.issue === '11022')
const reports = [1, 2].map((n) =>
  JSON.parse(read('tasks/' + poetry.id + '/coevolution/round_' + n + '/coevolution_report.json')),
)
const rounds = [reports[0].verifier_metrics, ...reports.map((r) => r.after_verifier_metrics)].map(
  (m) => ({
    escape: m.escape_rate * 100,
    accuracy: m.verifier_accuracy * 100,
    rejection: m.false_rejection_rate * 100,
    caught: m.counts.TN_CAUGHT,
    total: m.buggy_rollouts,
  }),
)
assert.equal(reports[0].after_verifier_metrics.escape_rate, reports[1].verifier_metrics.escape_rate)
assert.deepEqual(reports[1].after_rollout_outcomes.map((r) => r.comp_ut_pass_rate * 16).sort(), [13, 15])
const rules = lines('experience_bank').map(
  ({ layer, anti_pattern, violated_contract, guardrail_check }) => {
    assert.match(layer, /^L[123]$/)
    assert([anti_pattern, violated_contract, guardrail_check].every((s) => s.trim().length > 0))
    return { layer, anti_pattern, violated_contract, guardrail_check }
  },
)
const uniqueRules = unique(
  rules.map((r) =>
    hash([r.layer, norm(r.anti_pattern), norm(r.violated_contract), norm(r.guardrail_check)]),
  ),
)
const pairs = lines('hard_negatives')
const uniquePairs = unique(
  pairs.map((p) =>
    hash([p.task_id, norm(p.instruction), patch(p.chosen_patch), patch(p.rejected_patch)]),
  ),
)
const sum = (key) => s1.static_reports.reduce((n, x) => n + x.funnel[key], 0)
const funnel = [sum('commits_scanned'), sum('static_passed'), s1.probed_count, s1.passed_stage1_count]
const repos = s0.repos.map((r) => r.repo)
const times = [s0, s1, s2, s3, ...reports].map((r) => r.generated_at.slice(11, 19))

// 本页文案针对这一批次。快照变化时拒绝把其他跑次的数字与本批次混用。
assert.deepEqual(
  [unique(repos), s0.passed_count, ...funnel, s2.attempted_count, s2.archived_total_count],
  [3, 3, 599, 8, 6, 4, 3, 2],
)
assert.equal(unique(pairs.map((p) => p.pair_id)), pairs.length)
assert.equal(unique(lines('experience_bank').map((r) => r.rule_id)), rules.length)
assert.deepEqual([pairs.length, uniquePairs, rules.length, uniqueRules], [4, 2, 5, 3])
assert.deepEqual(
  rounds.map((r) => [r.escape, r.accuracy, r.rejection]),
  [
    [100, 0, 0],
    [50, 50, 0],
    [0, 100, 0],
  ],
)
assert.deepEqual(
  tasks.map((t) => [t.issue, t.tests?.strong.passed, t.tests?.weak.passed]),
  [
    ['2956', undefined, undefined],
    ['6096', 16, 2],
    ['11022', 16, 16],
  ],
)
assert(reports.every((r) => r.split === 'train_build' && r.after_golden_passed))
const output = {
  repos,
  funnel,
  times,
  tasks,
  rounds,
  rules,
  uniqueRules,
  pairs: pairs.length,
  uniquePairs,
}
writeFileSync(new URL('../src/snapshot.json', import.meta.url), JSON.stringify(output, null, 2) + '\n')
console.log({
  repos,
  funnel,
  times,
  rounds,
  pairs: pairs.length,
  uniquePairs,
  rules: rules.length,
  uniqueRules,
})
