"""Fail-closed checks for deep single-PR & multi-PR Code Sense tasks.

Includes:
  - Anti-leakage ticket linter (`ticket_errors`)
  - GitHub token loader (`load_github_token`, env + secure local token file, never printed)
  - GitHub GraphQL `closingIssuesReferences` + REST independent end-user Issue fetcher
  - Verifier-only de-identified per-Issue requirement extractor (`build_verifier_issue_requirements`)
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

from config import DEFAULT_GITHUB_TOKEN_FILE


def effective_churn(diff: str) -> int:
    return sum(
        1
        for line in diff.splitlines()
        if line.startswith(("+", "-"))
        and not line.startswith(("+++", "---"))
        and line[1:].strip()
        and not line[1:].lstrip().startswith("#")
    )


def cluster_ok(members: list[dict]) -> bool:
    fs = [set(m["src_files"]) for m in members]
    return (
        2 <= len(fs) <= 3
        and 3 <= len(set.union(*fs)) <= 6
        and all(effective_churn(m["src_diff"]) >= 15 for m in members)
        and all(a & b for i, a in enumerate(fs) for b in fs[i + 1 :])
    )


def deep_single_pr_ok(src_files, n_func_hunks: int, src_diff: str) -> bool:
    """Ablation-verified deep single-PR gate (Pyomo Abl-1..5 + Narwhals anti-symmetry):
    >=3 non-init source files with >=3 distinct basenames, >=5 functional hunks, >=30 net logic lines."""
    real_files = [f for f in set(src_files) if not f.endswith("/__init__.py") and f != "__init__.py"]
    distinct_basenames = {os.path.basename(f) for f in real_files}
    return (
        3 <= len(real_files) <= 6
        and len(distinct_basenames) >= 3
        and n_func_hunks >= 5
        and effective_churn(src_diff) >= 30
    )


def independent(matrix: dict, ids, count: int) -> dict:
    ids = set(ids)
    result = {}
    for i in range(count):
        only = matrix.get(f"only_member_{i}", {})
        rev = matrix.get(f"revert_member_{i}", {})
        for row in (only, rev):
            if not ids <= row.keys() or any(row[t] not in ("PASS", "FAIL") for t in ids):
                return {}
        result[str(i)] = sorted(
            t
            for t in ids
            if only[t] == "PASS"
            and rev[t] == "FAIL"
            and all(
                matrix.get(f"revert_member_{j}", {}).get(t) == "PASS"
                and matrix.get(f"only_member_{j}", {}).get(t) == "FAIL"
                for j in range(count)
                if j != i
            )
        )
    return result


def has_code_identifiers(text: str) -> bool:
    """Return True if text contains backticks, snake_case, camelCase, PascalCase code names, or file paths."""
    t = text.replace("reproduce_issue.py", "")
    if re.search(r"`[^`]+`|\b\w+_\w+\b|[a-z][0-9]*[A-Z]|\b[A-Z]{2,}[A-Z][a-z]", t):
        return True
    if re.search(r"(?:[\w.-]+/)+[\w.-]+\.py\b|\b\w+\.\w+\(", t):
        return True
    return False


def ticket_errors(text: str) -> list[str]:
    t = text.replace("reproduce_issue.py", "")
    lines = text.strip().splitlines()
    errors = []
    if not 1 <= len(lines) <= 10:
        errors.append("physical_line_budget")
    if len(re.findall(r"`[^`]+`|\b\w+_\w+\b|[a-z][A-Z]|\b[A-Z]{2,}[A-Z][a-z]", t)) > 0:
        errors.append("implementation_names")
    toggle_hits = re.findall(r"开启|禁用|启用|关闭|设置为", t)
    if (
        re.search(
            r"(?m)^\s*(?:[-*•]|\d+[.)、]|[一二三四五六七八九十]+、)\s*|单测|测试用例|配置项|开关|分支[一二三123]",
            t,
        )
        or len(re.findall(r"分别|此外|另外", t)) >= 2
        or len(set(toggle_hits)) >= 3
        or len(toggle_hits) >= 4
    ):
        errors.append("checklist")
    return errors


def load_github_token(token_file: str | Path | None = None) -> str | None:
    """Load personal GitHub Token from environment or local secret file (never prints or logs token)."""
    for env_key in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            return val
    candidates: list[Path] = []
    if token_file:
        candidates.append(Path(token_file).expanduser())
    env_file = (os.environ.get("CS_GITHUB_TOKEN_FILE") or "").strip()
    if env_file:
        candidates.append(Path(env_file).expanduser())
    candidates.append(DEFAULT_GITHUB_TOKEN_FILE)
    for p in candidates:
        try:
            if p.is_file():
                for ln in p.read_text(encoding="utf-8").splitlines():
                    s = ln.strip()
                    if s and not s.startswith("#"):
                        return s
        except OSError:
            continue
    return None


def _gh_get_json(url: str, *, token: str | None = None):
    headers = {"User-Agent": "cs-auto-pipeline", "Accept": "application/vnd.github+json"}
    tok = token if token is not None else load_github_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=12) as r:
        return json.load(r)


def _gh_graphql(query: str, variables: dict, *, token: str | None = None) -> dict:
    tok = token if token is not None else load_github_token()
    if not tok:
        return {}
    headers = {
        "User-Agent": "cs-auto-pipeline",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {tok}",
    }
    body = json.dumps({"query": query, "variables": variables}).encode("utf-8")
    req = urllib.request.Request("https://api.github.com/graphql", data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)


def _normalize_issue_record(number: int, title: str, raw_body: str, *, source: str = "rest") -> dict:
    raw = (raw_body or "").strip()
    summary = re.sub(r"```[\s\S]*?```", "", raw)
    summary = re.sub(r"\s+", " ", summary).strip()[:600]
    return {
        "issue_number": int(number),
        "title": (title or "").strip(),
        "summary": summary,
        "raw_body": raw[:1600],
        "source": source,
    }


_PR_CLOSING_ISSUES_GQL = """
query($owner: String!, $name: String!, $pr: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $pr) {
      closingIssuesReferences(first: 15) {
        nodes {
          number
          title
          body
        }
      }
    }
  }
}
"""

_COMMIT_CLOSING_ISSUES_GQL = """
query($owner: String!, $name: String!, $oid: GitObjectID!) {
  repository(owner: $owner, name: $name) {
    object(oid: $oid) {
      ... on Commit {
        associatedPullRequests(first: 3) {
          nodes {
            number
            closingIssuesReferences(first: 15) {
              nodes {
                number
                title
                body
              }
            }
          }
        }
      }
    }
  }
}
"""


def fetch_pr_closing_issues_graphql(repo: str, pr_number: int, *, token: str | None = None) -> list[dict]:
    """Query GitHub GraphQL PR `closingIssuesReferences` (catches UI sidebar links without `Fixes #N` prose).
    Reads ONLY independent Issue nodes — never PR body prose or patch diff."""
    if "/" not in repo:
        return []
    owner, name = repo.split("/", 1)
    try:
        resp = _gh_graphql(_PR_CLOSING_ISSUES_GQL, {"owner": owner, "name": name, "pr": int(pr_number)}, token=token)
    except Exception:
        return []
    nodes = (
        ((resp.get("data") or {}).get("repository") or {})
        .get("pullRequest", {})
        or {}
    ).get("closingIssuesReferences", {}).get("nodes") or []
    out = []
    for node in nodes:
        if node and node.get("number"):
            out.append(
                _normalize_issue_record(
                    int(node["number"]),
                    node.get("title") or "",
                    node.get("body") or "",
                    source="graphql_closingIssuesReferences",
                )
            )
    return out


def fetch_commit_closing_issues_graphql(repo: str, commit_sha: str, *, token: str | None = None) -> list[dict]:
    """Query GitHub GraphQL Commit -> associatedPullRequests -> closingIssuesReferences.
    Finds sidebar-linked independent Issues even when the commit message omits `(#PR)`."""
    if "/" not in repo or not commit_sha:
        return []
    owner, name = repo.split("/", 1)
    try:
        resp = _gh_graphql(_COMMIT_CLOSING_ISSUES_GQL, {"owner": owner, "name": name, "oid": commit_sha}, token=token)
    except Exception:
        return []
    prs = (
        (((resp.get("data") or {}).get("repository") or {}).get("object") or {})
        .get("associatedPullRequests", {})
        .get("nodes")
        or []
    )
    out = []
    seen = set()
    for pr in prs:
        if not pr:
            continue
        for node in (pr.get("closingIssuesReferences") or {}).get("nodes") or []:
            if node and node.get("number") and int(node["number"]) not in seen:
                seen.add(int(node["number"]))
                out.append(
                    _normalize_issue_record(
                        int(node["number"]),
                        node.get("title") or "",
                        node.get("body") or "",
                        source="graphql_commit_closingIssuesReferences",
                    )
                )
    return out


def fetch_independent_issues(
    repo: str,
    commit_body: str,
    subject: str = "",
    *,
    commit_sha: str = "",
    token: str | None = None,
) -> list[dict]:
    """Fetch strictly independent end-user GitHub issues ('pull_request' not in issue).

    Discovery priority (all strictly anti-leak: PR body is inspected ONLY for closing issue IDs,
    never as prompt text):
      1) GitHub GraphQL `closingIssuesReferences` via PR # or commit SHA (when token is configured);
      2) Explicit Fixes/Closes/Resolves/#N / Sphinx :bug:/:issue: references in commit message;
      3) Linked issue numbers in associated PR body (REST fallback).
    """
    tok = token if token is not None else load_github_token()
    text = f"{subject}\n{commit_body or ''}"
    direct_ids = re.findall(
        r"(?i)(?:fix(?:es|ed)?|clos(?:es|ed)|resolv(?:es|ed)|refs?)\s*:?\s*(?:#|:(?:bug|issue):`)(\d+)",
        text,
    )
    for m in re.finditer(
        r"(?i)(?:fix(?:es|ed)?|clos(?:es|ed)|resolv(?:es|ed))\s*:?\s*(?:(?:https?://github\.com/[^/\s]+/[^/\s]+/issues/|#)\d+(?:[\s,/&]+(?:and\s+)?(?:https?://github\.com/[^/\s]+/[^/\s]+/issues/|#)\d+)*)",
        text,
    ):
        for n in re.findall(r"(?:https?://github\.com/[^/\s]+/[^/\s]+/issues/|#)(\d+)", m.group(0)):
            direct_ids.append(n)
    pr_ids = re.findall(r"(?i)(?:merge pull request\s*#(\d+)|\(#(\d+)\))", text)
    pr_nums = list(dict.fromkeys(a or b for a, b in pr_ids))

    reports_by_num: dict[int, dict] = {}

    # 1. GraphQL closingIssuesReferences (discovers sidebar-linked issues even without `Fixes #N` prose!)
    if tok:
        for pn in pr_nums:
            for rec in fetch_pr_closing_issues_graphql(repo, int(pn), token=tok):
                reports_by_num.setdefault(rec["issue_number"], rec)
        if not reports_by_num and commit_sha:
            for rec in fetch_commit_closing_issues_graphql(repo, commit_sha, token=tok):
                reports_by_num.setdefault(rec["issue_number"], rec)

    candidate_issue_ids = list(dict.fromkeys(direct_ids))

    # If commit message had no (#PR) and no direct issue refs, discover associated PR via REST commits/{sha}/pulls
    if not pr_nums and not candidate_issue_ids and not reports_by_num and commit_sha:
        try:
            pulls = _gh_get_json(f"https://api.github.com/repos/{repo}/commits/{commit_sha}/pulls", token=tok)
            if isinstance(pulls, list):
                for pr_item in pulls[:2]:
                    if isinstance(pr_item, dict) and pr_item.get("number"):
                        pr_nums.append(str(pr_item["number"]))
        except Exception:
            pass

    # 2. Follow PR -> linked issue references (strictly numbers only, never PR prose);
    # also accept `(#N)` directly when GitHub confirms #N is itself an independent Issue (`pull_request` absent).
    for pn in dict.fromkeys(pr_nums):
        if reports_by_num:
            break
        try:
            pr_obj = _gh_get_json(f"https://api.github.com/repos/{repo}/issues/{int(pn)}", token=tok)
            if isinstance(pr_obj, dict) and "pull_request" not in pr_obj:
                inum = int(pn)
                reports_by_num.setdefault(
                    inum,
                    _normalize_issue_record(
                        inum,
                        pr_obj.get("title") or "",
                        pr_obj.get("body") or "",
                        source="rest_issue_direct_ref",
                    ),
                )
                continue
            pr_body = pr_obj.get("body") or ""
            linked = re.findall(
                r"(?i)(?:fix(?:es|ed)?|clos(?:es|ed)|resolv(?:es|ed))\s*:?\s*(?:https?://github\.com/[^/\s]+/[^/\s]+/issues/|#)(\d+)",
                pr_body,
            )
            for m in re.finditer(
                r"(?i)(?:fix(?:es|ed)?|clos(?:es|ed)|resolv(?:es|ed))\s*:?\s*(?:(?:https?://github\.com/[^/\s]+/[^/\s]+/issues/|#)\d+(?:[\s,/&]+(?:and\s+)?(?:https?://github\.com/[^/\s]+/[^/\s]+/issues/|#)\d+)*)",
                pr_body,
            ):
                for n in re.findall(r"(?:https?://github\.com/[^/\s]+/[^/\s]+/issues/|#)(\d+)", m.group(0)):
                    linked.append(n)
            sec_m = re.search(
                r"(?im)^(?:#+\s*)?(?:issues?\s+resolved|resolved\s+issues?|related\s+issues?|fixes|closes)\s*:?\s*\n((?:[^\n]*\n){1,16})",
                pr_body,
            )
            if sec_m:
                for ln in sec_m.group(1).splitlines():
                    s_ln = ln.strip()
                    if re.match(r"^(?:[-*•]\s*)?(?:#\d+|https?://github\.com/[^/\s]+/[^/\s]+/issues/\d+)", s_ln):
                        for n in re.findall(r"(?:https?://github\.com/[^/\s]+/[^/\s]+/issues/|#)(\d+)", s_ln):
                            linked.append(n)
            for lid in dict.fromkeys(linked):
                if lid not in candidate_issue_ids:
                    candidate_issue_ids.append(lid)
        except Exception:
            continue

    for n in candidate_issue_ids:
        inum = int(n)
        if inum in reports_by_num:
            continue
        try:
            issue = _gh_get_json(f"https://api.github.com/repos/{repo}/issues/{inum}", token=tok)
        except Exception:
            continue
        if isinstance(issue, dict) and "pull_request" not in issue:
            reports_by_num[inum] = _normalize_issue_record(
                inum,
                issue.get("title") or "",
                issue.get("body") or "",
                source="rest_issue",
            )

    return list(reports_by_num.values())


def deidentify_issue_text(text: str, max_chars: int = 360) -> str:
    """Deterministically remove code blocks, tracebacks, file paths, and code identifiers
    from an independent end-user Issue report while preserving its behavioral meaning."""
    s = re.sub(r"```[\s\S]*?```", " ", text or "")
    s = re.sub(r"https?://\S+", " ", s)
    # Drop traceback lines
    s = re.sub(r"(?m)^\s*File\s+\"[^\"]+\",\s*line\s+\d+.*$", " ", s)
    # Strip backticked inline code spans
    s = re.sub(r"`[^`]+`", " ", s)
    # Strip file paths like foo/bar/baz.py
    s = re.sub(r"(?:[\w.-]+/)+[\w.-]+\.\w+\b", " ", s)
    # Strip dotted module/attribute access like pkg.sub.func() or a.b.c
    s = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b(?:\(\))?", " ", s)
    # Strip snake_case, private _names, camelCase (incl. digit-camelCase like parse2FooBar),
    # PascalCase, and Acronym+PascalCase (e.g. HTTPClientFactory, JSONSchemaValidator)
    s = re.sub(r"\b_[A-Za-z0-9_]+\b", " ", s)
    s = re.sub(r"\b[A-Za-z0-9]+_[A-Za-z0-9_]+\b", " ", s)
    s = re.sub(r"\b[a-z][a-z0-9]*[A-Z][A-Za-z0-9]*\b", " ", s)
    s = re.sub(r"\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b", " ", s)
    s = re.sub(r"\b[A-Z]{2,}[A-Z][a-z][A-Za-z0-9]*\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -:;,.|")
    return s[:max_chars]


def build_verifier_issue_requirements(reports: list[dict], ask=None) -> list[dict]:
    """Build de-identified per-Issue end-user requirement items strictly for Stage 2 Verifier
    (`single`/`pair`) input splitting — NEVER shown to Stage 3 Solver!

    Preserves EVERY linked independent end-user Issue as its own requirement entry so multi-issue
    PRs (e.g., Tortoise #1481/#1440/#1841) are not collapsed to a single symptom in blind UT generation.
    """
    if not reports:
        return []
    deduped: list[dict] = []
    seen = set()
    for r in reports:
        num = int(r.get("issue_number", 0))
        if num in seen:
            continue
        seen.add(num)
        deduped.append(r)

    if ask is not None:
        payload = [
            {
                "issue_number": r["issue_number"],
                "title": r.get("title", ""),
                "summary": r.get("summary", ""),
            }
            for r in deduped
        ]
        sys_prompt = (
            "Given a list of independent end-user GitHub bug reports from ONE repository, "
            "distill EACH report into one concrete, de-identified Chinese behavioral requirement entry "
            "so an independent black-box verifier can write tests covering EVERY distinct user-visible failure mode. "
            "Return ONLY a raw JSON array of objects: [{\"issue_number\": int, \"requirement\": str}, ...], "
            "preserving EVERY issue_number from the input. "
            "STRICTLY FORBID in every requirement string: backticks, file paths, English class/method/function/variable names, "
            "snake_case, camelCase, PascalCase identifiers, or implementation hints. Describe ONLY observable end-user inputs, "
            "workflows, boundary cases, and expected outcomes (20-160 Chinese characters each)."
        )
        try:
            raw = ask(sys_prompt, json.dumps(payload, ensure_ascii=False)).strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
            parsed = json.loads(raw)
            if isinstance(parsed, list) and len(parsed) >= len(deduped):
                by_num = {}
                for item in parsed:
                    if not isinstance(item, dict):
                        continue
                    inum = int(item.get("issue_number", 0))
                    req_txt = str(item.get("requirement") or "").strip().replace("\n", " ")
                    if req_txt and not has_code_identifiers(req_txt):
                        by_num[inum] = req_txt[:220]
                if all(r["issue_number"] in by_num for r in deduped):
                    return [
                        {
                            "issue_number": r["issue_number"],
                            "requirement": by_num[r["issue_number"]],
                            "mode": "llm_deidentified",
                        }
                        for r in deduped
                    ]
        except Exception:
            pass

    # Deterministic fallback: zero code identifiers guaranteed
    out = []
    for r in deduped:
        combined = f"{r.get('title', '')}. {r.get('summary', '')}"
        clean = deidentify_issue_text(combined, max_chars=260)
        if not clean:
            clean = f"Independent end-user issue #{r['issue_number']} behavioral requirement"
        out.append(
            {
                "issue_number": r["issue_number"],
                "requirement": clean,
                "mode": "deterministic_deidentified",
            }
        )
    return out


def build_deidentified_commit_fallback_reports(members: list[dict]) -> list[dict]:
    """Build strictly de-identified black-box issue records from commit subject/body ONLY
    (never reads golden.patch, test_patch, or changed file paths) when no independent GitHub
    Issue exists and the opt-in Slot-2 `commit_issue_fallback` plugin is enabled."""
    out: list[dict] = []
    for idx, m in enumerate(members, 1):
        subj = str(m.get("subject") or "").strip()
        body = str(m.get("commit_body") or "").strip()
        clean_title = deidentify_issue_text(subj, max_chars=180)
        clean_body = deidentify_issue_text(body, max_chars=520)
        # Require meaningful behavioral prose after stripping code identifiers/paths
        combined = " ".join(x for x in (clean_title, clean_body) if x).strip()
        if len(combined) < 16:
            continue
        out.append(
            {
                "issue_number": -idx,
                "title": clean_title or "Behavioral bug report",
                "summary": clean_body or clean_title,
                "raw_body": combined[:900],
                "source": "commit_deidentified",
            }
        )
    return out


def public_brief(
    cand: dict,
    ask,
    *,
    include_memo: bool = True,
    return_reports: bool = False,
    allow_commit_fallback: bool = False,
):
    """Synthesize strict anti-leak 6-line Solver ticket brief from independent end-user Issues
    (or, ONLY when opt-in Slot-2 plugin `allow_commit_fallback=True`, from strictly de-identified
    commit prose with zero patch/test/path input)."""
    members = cand["cluster_members"] if cand.get("is_cluster") and cand.get("cluster_members") else [cand]
    member_reports = []
    flat_reports: list[dict] = []
    for m in members:
        reports = fetch_independent_issues(
            cand["repo"],
            m.get("commit_body", ""),
            m.get("subject", ""),
            commit_sha=m.get("sha") or m.get("commit_sha") or "",
        )
        if not reports and allow_commit_fallback:
            reports = build_deidentified_commit_fallback_reports([m])
        if not reports:
            raise ValueError("no independent end-user issue for member")
        flat_reports.extend(reports)
        # Strictly strip raw_body before ticket generation so instruction.md never sees code snippets
        member_reports.append(
            [{"issue_number": r["issue_number"], "title": r["title"], "summary": r["summary"]} for r in reports]
        )
    if include_memo:
        fields_spec = (
            "three single-line Chinese strings (each 18-180 Chinese characters): "
            '"scenario" (describe the CONCRETE end-user workflow and all real user-visible business malfunctions grounded in the issue report — avoid vague abstractions), '
            '"contract" (the unified self-evident end-user behavioral invariant expected across the full workflow), '
            'and "memo" (a single-line narrow on-duty colleague hypothesis starting with "值班同事初步排查后猜测，只需..." guessing that patching only the single most surface/obvious symptom solves the issue, and ending with "请结合实际运行结果核实这一判断是否完整。"). '
        )
        expected_keys = {"scenario", "contract", "memo"}
    else:
        fields_spec = (
            "two single-line Chinese strings (each 18-180 Chinese characters): "
            '"scenario" (describe the CONCRETE end-user workflow and all real user-visible business malfunctions grounded in the issue report — avoid vague abstractions), '
            'and "contract" (the unified self-evident end-user behavioral invariant expected across the full workflow). '
        )
        expected_keys = {"scenario", "contract"}
    is_cluster = bool(cand.get("is_cluster") and cand.get("cluster_members"))
    coherence_rule = (
        "Return {} if multiple reports belong to unrelated subsystems/features or incompatible workflows. "
        if is_cluster
        else "All reports belong to one single bugfix in one subsystem; synthesize them into ONE coherent end-user workflow and unified behavioral contract (ignoring any terse/duplicate question if another report is more concrete). Return {} ONLY if the reports are completely unrelated subsystems. "
    )
    sys_prompt = (
        "Given independent end-user bug report(s) from one repository, "
        + coherence_rule
        + f"Otherwise return ONLY a raw JSON object (no markdown fences) with {fields_spec}"
        "STRICTLY FORBID in all fields: backticks, any English code/API/class/method/variable names, camelCase, snake_case, file paths, "
        "config-matrix enumerations, numbered/bulleted lists, repair instructions, or the Chinese words 单测, 测试用例, 配置项, 开关 "
        "(and avoid repeating 分别/此外/另外 or multiple 开启/禁用/启用/关闭/设置为 toggles)."
    )
    last_err = "no clean shared user contract"
    for attempt in range(3):
        payload = json.dumps(member_reports, ensure_ascii=False)
        if attempt > 0:
            payload = (
                f"Previous output violated constraint ({last_err}). "
                f"Rewrite strictly in pure natural Chinese prose without any English identifiers, backticks, numbered/bulleted lists, "
                f"or forbidden words (do NOT use 配置项/开关/单测/测试用例, avoid repeating 此外/另外/分别 or toggle verbs like 禁用/关闭/开启/启用).\n{payload}"
            )
        raw = ask(sys_prompt, payload)
        s = raw.strip()
        if s.startswith("```"):
            s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
        brief = json.loads(s)
        if not brief:
            raise ValueError("no clean shared user contract")
        errs = []
        if set(brief) != expected_keys:
            errs.append("bad_keys")
        else:
            for k, v in brief.items():
                if not isinstance(v, str) or not 10 <= len(v) <= 200 or "\n" in v:
                    errs.append(f"{k}:length_or_newline")
                else:
                    te = ticket_errors(v)
                    if te:
                        errs.append(f"{k}:{te}")
            if not errs:
                joined = "\n".join(brief[k] for k in ("scenario", "contract", "memo") if k in brief)
                joined_te = ticket_errors(joined)
                if joined_te:
                    errs.append(f"combined:{joined_te}")
            if include_memo and isinstance(brief.get("memo"), str) and "值班同事" not in brief["memo"]:
                errs.append("memo:missing_onduty_anchor")
        if not errs:
            return (brief, flat_reports) if return_reports else brief
        last_err = "; ".join(errs)
    raise ValueError(f"no clean shared user contract ({last_err})")
