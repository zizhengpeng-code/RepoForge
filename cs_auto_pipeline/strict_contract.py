"""Fail-closed checks for deep single-PR & multi-PR Code Sense tasks."""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

from config import DEFAULT_GITHUB_TOKEN_FILE, normalize_prompt_lang

_GH_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_CODE_IDENT_RE = re.compile(r"`[^`]+`|\b\w+_\w+\b|[a-z][0-9]*[A-Z]|\b[A-Z]{2,}[A-Z][a-z]|(?:[\w.-]+/)+[\w.-]+\.py\b|\b\w+\.\w+\(")
_CHECKLIST_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)、]|[一二三四五六七八九十]+、)\s*|单测|测试用例|配置项|开关|分支[一二三123]")
_EN_CHECKLIST_RE = re.compile(
    r"(?mi)^\s*(?:[-*•]|\d+[.)])\s*|\b(?:unit tests?|test cases?|config(?:uration)? options?|feature flags?|branch [123])\b"
)
_TOGGLE_RE = re.compile(r"开启|禁用|启用|关闭|设置为")
_EN_TOGGLE_RE = re.compile(r"(?i)\b(?:enable|disable|toggle|turn on|turn off|set to)\b")
_REPEAT_CONN_RE = re.compile(r"分别|此外|另外")
_EN_REPEAT_CONN_RE = re.compile(r"(?i)\b(?:respectively|additionally|furthermore|moreover)\b")
_FENCE_RE = re.compile(r"```[\s\S]*?```")
_WS_RE = re.compile(r"\s+")
_ISSUE_TOKEN_PART = r"(?:https?://github\.com/(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/issues/|(?:[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?)?#|:(?:bug|issue):`)\d+"
_DIRECT_ISSUE_RE = re.compile(
    r"(?i)(?:fix(?:es|ed)?|clos(?:es|ed)|resolv(?:es|ed)|refs?)\s*:?\s*"
    r"(?:(?:https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/issues/)"
    r"|(?:([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?)?#)"
    r"|:(?:bug|issue):`)(\d+)"
)
_ISSUE_CHAIN_RE = re.compile(
    rf"(?i)(?:fix(?:es|ed)?|clos(?:es|ed)|resolv(?:es|ed))\s*:?\s*{_ISSUE_TOKEN_PART}"
    rf"(?:[\s,/&]+(?:and\s+)?{_ISSUE_TOKEN_PART})*"
)
_ISSUE_CHAIN_WITH_REFS_RE = re.compile(
    rf"(?i)(?:fix(?:es|ed)?|clos(?:es|ed)|resolv(?:es|ed)|refs?)\s*:?\s*{_ISSUE_TOKEN_PART}"
    rf"(?:[\s,/&]+(?:and\s+)?{_ISSUE_TOKEN_PART})*"
)
_ISSUE_REF_ITEM_RE = re.compile(
    r"(?:https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/issues/"
    r"|(?:([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?)?#)"
    r"|:(?:bug|issue):`)(\d+)"
)
_ISSUE_NUM_RE = re.compile(r"(?:https?://github\.com/[^/\s]+/[^/\s]+/issues/|#)(\d+)")
_PR_REF_RE = re.compile(r"(?i)(?:merge pull request\s*#(\d+)|\(#(\d+)\))")
_PR_LINK_RE = re.compile(
    r"(?i)(?:fix(?:es|ed)?|clos(?:es|ed)|resolv(?:es|ed))\s*:?\s*"
    r"(?:https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/issues/"
    r"|(?:([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?)?#))(\d+)"
)
_PR_SECTION_RE = re.compile(r"(?im)^(?:#+\s*)?(?:issues?\s+resolved|resolved\s+issues?|related\s+issues?|fixes|closes)\s*:?\s*\n((?:[^\n]*\n){1,16})")
_PR_BULLET_RE = re.compile(
    r"^(?:[-*•]\s*)?(?:(?:[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?)?#\d+|https?://github\.com/[^/\s]+/[^/\s]+/issues/\d+)"
)
_DEID_PASS1_RE = re.compile(r"```[\s\S]*?```|https?://\S+|(?m:^\s*File\s+\"[^\"]+\",\s*line\s+\d+.*$)|`+[^`]*`+|(?:[\w.-]+/)+[\w.-]+\.\w+\b")
_DEID_PASS2_RE = re.compile(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b(?:\(\))?|\b\w+(?:\.\w+)+\(|\b\w*_\w+\b|\b_\w+\b|\b\w*[a-z][0-9]*[A-Z]\w*\b|\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b|\b[A-Z]{2,}[A-Z][a-z]\w*\b")

_PR_CLOSING_ISSUES_GQL = "query($owner:String!,$name:String!,$pr:Int!){repository(owner:$owner,name:$name){pullRequest(number:$pr){closingIssuesReferences(first:15){nodes{number title body}}}}}"
_COMMIT_CLOSING_ISSUES_GQL = "query($owner:String!,$name:String!,$oid:GitObjectID!){repository(owner:$owner,name:$name){object(oid:$oid){... on Commit{associatedPullRequests(first:3){nodes{number closingIssuesReferences(first:15){nodes{number title body}}}}}}}}"


def effective_churn(diff: str) -> int:
    return sum(1 for ln in (diff or "").splitlines() if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")) and ln[1:].strip() and not ln[1:].lstrip().startswith("#"))


def _non_init_files(src_files) -> set[str]:
    return {f for f in set(src_files) if not f.endswith("/__init__.py") and f != "__init__.py"}


def _member_identity(m: dict) -> tuple:
    sha = str(m.get("sha") or m.get("commit_sha") or "").strip()
    if sha:
        return ("sha", sha)
    if m.get("pr_number") is not None:
        return ("pr", str(m["pr_number"]))
    return ("diff", tuple(sorted(set(m.get("src_files") or ()))), (m.get("src_diff") or "").strip())


def cluster_ok(members: list[dict]) -> bool:
    if not (2 <= len(members) <= 3):
        return False
    if len({_member_identity(m) for m in members}) != len(members) or len({(m.get("src_diff") or "").strip() for m in members}) != len(members):
        return False
    fs = [_non_init_files(m["src_files"]) for m in members]
    return all(fs) and 3 <= len(set.union(*fs)) <= 6 and all(effective_churn(m["src_diff"]) >= 15 for m in members) and all(a & b for i, a in enumerate(fs) for b in fs[i + 1 :])


def deep_single_pr_ok(src_files, n_func_hunks: int, src_diff: str) -> bool:
    real_files = _non_init_files(src_files)
    return 3 <= len(real_files) <= 6 and len({os.path.basename(f) for f in real_files}) >= 3 and n_func_hunks >= 5 and effective_churn(src_diff) >= 30


def independent(matrix: dict, ids, count: int) -> dict:
    ids, result = set(ids), {}
    for i in range(count):
        only, rev = matrix.get(f"only_member_{i}", {}), matrix.get(f"revert_member_{i}", {})
        if any(not ids <= row.keys() or any(row[t] not in ("PASS", "FAIL") for t in ids) for row in (only, rev)):
            return {}
        result[str(i)] = sorted(
            t for t in ids if only[t] == "PASS" and rev[t] == "FAIL"
            and all(matrix.get(f"revert_member_{j}", {}).get(t) == "PASS" and matrix.get(f"only_member_{j}", {}).get(t) == "FAIL" for j in range(count) if j != i)
        )
    return result


def has_code_identifiers(text: str) -> bool:
    """Return True if text contains backticks, snake_case, camelCase, PascalCase code names, or file paths."""
    return bool(_CODE_IDENT_RE.search((text or "").replace("reproduce_issue.py", "")))


def ticket_errors(text: str, *, lang: str | None = None) -> list[str]:
    if lang is not None:
        eff_lang = normalize_prompt_lang(lang)
    elif re.search(r"[\u4e00-\u9fff]", text or ""):
        eff_lang = "zh"
    else:
        eff_lang = normalize_prompt_lang(None)
    t = (text or "").replace("reproduce_issue.py", "")
    lines = (text or "").strip().splitlines()
    errors: list[str] = []
    if not 1 <= len(lines) <= 10:
        errors.append("physical_line_budget")
    if has_code_identifiers(t):
        errors.append("implementation_names")
    if eff_lang == "en":
        toggle_hits = [m.lower() for m in _EN_TOGGLE_RE.findall(t)]
        if (
            _EN_CHECKLIST_RE.search(t)
            or len(_EN_REPEAT_CONN_RE.findall(t)) >= 2
            or len(set(toggle_hits)) >= 3
            or len(toggle_hits) >= 4
        ):
            errors.append("checklist")
    else:
        toggle_hits = _TOGGLE_RE.findall(t)
        if (
            _CHECKLIST_RE.search(t)
            or len(_REPEAT_CONN_RE.findall(t)) >= 2
            or len(set(toggle_hits)) >= 3
            or len(toggle_hits) >= 4
        ):
            errors.append("checklist")
    return errors


def load_github_token(token_file: str | Path | None = None) -> str | None:
    """Load personal GitHub Token from environment or local secret file (never prints or logs token)."""
    for env_key in ("GITHUB_TOKEN", "GH_TOKEN"):
        if val := (os.environ.get(env_key) or "").strip():
            return val
    candidates = ([Path(token_file).expanduser()] if token_file else []) + (
        [Path(ef).expanduser()] if (ef := (os.environ.get("CS_GITHUB_TOKEN_FILE") or "").strip()) else []
    ) + [DEFAULT_GITHUB_TOKEN_FILE]
    for p in candidates:
        try:
            if p.is_file():
                for ln in p.read_text(encoding="utf-8").splitlines():
                    if (s := ln.strip()) and not s.startswith("#"):
                        return s
        except OSError:
            continue
    return None


def _gh_get_json(url: str, *, token: str | None = None):
    headers = {"User-Agent": "cs-auto-pipeline", "Accept": "application/vnd.github+json"}
    if (tok := (token if token is not None else load_github_token())):
        headers["Authorization"] = f"Bearer {tok}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=12) as r:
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
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": query, "variables": variables}).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)


def _normalize_issue_record(number: int, title: str, raw_body: str, *, source: str = "rest") -> dict:
    raw = (raw_body or "").strip()
    return {
        "issue_number": int(number),
        "title": (title or "").strip(),
        "summary": _WS_RE.sub(" ", _FENCE_RE.sub("", raw)).strip()[:600],
        "raw_body": raw[:1600],
        "source": source,
    }


def fetch_pr_closing_issues_graphql(repo: str, pr_number: int, *, token: str | None = None) -> list[dict]:
    if not _GH_REPO_SLUG_RE.match(repo or ""):
        return []
    owner, name = repo.split("/", 1)
    try:
        resp = _gh_graphql(_PR_CLOSING_ISSUES_GQL, {"owner": owner, "name": name, "pr": int(pr_number)}, token=token)
    except Exception:
        return []
    nodes = ((((resp.get("data") or {}).get("repository") or {}).get("pullRequest") or {}).get("closingIssuesReferences") or {}).get("nodes") or []
    return [_normalize_issue_record(
        int(n["number"]),
        n.get("title") or "",
        n.get("body") or "",
        source="graphql_closingIssuesReferences",
    ) for n in nodes if n and n.get("number")]


def fetch_commit_closing_issues_graphql(repo: str, commit_sha: str, *, token: str | None = None) -> list[dict]:
    if not _GH_REPO_SLUG_RE.match(repo or "") or not commit_sha:
        return []
    owner, name = repo.split("/", 1)
    try:
        resp = _gh_graphql(_COMMIT_CLOSING_ISSUES_GQL, {"owner": owner, "name": name, "oid": commit_sha}, token=token)
    except Exception:
        return []
    prs = ((((resp.get("data") or {}).get("repository") or {}).get("object") or {}).get("associatedPullRequests") or {}).get("nodes") or []
    out, seen = [], set()
    for pr in prs:
        for n in ((pr or {}).get("closingIssuesReferences") or {}).get("nodes") or []:
            if n and n.get("number") and int(n["number"]) not in seen:
                seen.add(int(n["number"]))
                out.append(_normalize_issue_record(
                    int(n["number"]),
                    n.get("title") or "",
                    n.get("body") or "",
                    source="graphql_commit_closingIssuesReferences",
                ))
    return out


def _allowed_issue_prefixes(repo: str) -> set[str]:
    norm = (repo or "").strip().lower()
    if "/" in norm:
        owner, name = norm.split("/", 1)
        return {"", norm, owner, name}
    return {"", norm} if norm else {""}


def _filter_same_repo_issue_matches(
    matches: list[tuple[str, str, str]],
    repo: str,
) -> list[str]:
    allowed = _allowed_issue_prefixes(repo)
    out: list[str] = []
    for url_slug, short_prefix, num in matches:
        prefix = (url_slug or short_prefix or "").strip().lower()
        if prefix in allowed and num not in out:
            out.append(num)
    return out


def extract_linked_issue_ids(
    text: str,
    repo: str = "",
    *,
    include_refs: bool = True,
) -> list[str]:
    """Extract same-repo closing/referenced issue numbers (`#123`, `owner#123`, `owner/repo#123`, or URL)."""
    src = text or ""
    matches: list[tuple[str, str, str]] = []
    chain_pat = _ISSUE_CHAIN_WITH_REFS_RE if include_refs else _ISSUE_CHAIN_RE
    for m in chain_pat.finditer(src):
        matches.extend(_ISSUE_REF_ITEM_RE.findall(m.group(0)))
    return _filter_same_repo_issue_matches(matches, repo)


def fetch_independent_issues(
    repo: str,
    commit_body: str,
    subject: str = "",
    *,
    commit_sha: str = "",
    token: str | None = None,
) -> list[dict]:
    """Fetch strictly independent end-user GitHub issues ('pull_request' not in issue)."""
    if not _GH_REPO_SLUG_RE.match(repo or ""):
        return []
    tok, text = (token if token is not None else load_github_token()), f"{subject}\n{commit_body or ''}"
    direct_ids = extract_linked_issue_ids(text, repo, include_refs=True)
    pr_nums = list(dict.fromkeys(a or b for a, b in _PR_REF_RE.findall(text)))

    reports_by_num: dict[int, dict] = {}
    if tok:
        for pn in pr_nums:
            for rec in fetch_pr_closing_issues_graphql(repo, int(pn), token=tok):
                reports_by_num.setdefault(rec["issue_number"], rec)
        if not reports_by_num and commit_sha:
            for rec in fetch_commit_closing_issues_graphql(repo, commit_sha, token=tok):
                reports_by_num.setdefault(rec["issue_number"], rec)

    candidate_issue_ids = list(dict.fromkeys(direct_ids))
    if not pr_nums and not candidate_issue_ids and not reports_by_num and commit_sha:
        try:
            pulls = _gh_get_json(f"https://api.github.com/repos/{repo}/commits/{commit_sha}/pulls", token=tok)
            if isinstance(pulls, list):
                pr_nums.extend(str(p["number"]) for p in pulls[:2] if isinstance(p, dict) and p.get("number"))
        except Exception:
            pass

    for pn in dict.fromkeys(pr_nums):
        if reports_by_num:
            break
        try:
            pr_obj = _gh_get_json(f"https://api.github.com/repos/{repo}/issues/{int(pn)}", token=tok)
            if isinstance(pr_obj, dict) and "pull_request" not in pr_obj:
                reports_by_num.setdefault(
                    int(pn),
                    _normalize_issue_record(int(pn), pr_obj.get("title") or "", pr_obj.get("body") or "", source="rest_issue_direct_ref"),
                )
                continue
            pr_body = pr_obj.get("body") or ""
            linked = extract_linked_issue_ids(pr_body, repo, include_refs=False)
            if (sec_m := _PR_SECTION_RE.search(pr_body)):
                for ln in sec_m.group(1).splitlines():
                    if _PR_BULLET_RE.match(ln.strip()):
                        linked.extend(_filter_same_repo_issue_matches(_ISSUE_REF_ITEM_RE.findall(ln.strip()), repo))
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
            reports_by_num[inum] = _normalize_issue_record(inum, issue.get("title") or "", issue.get("body") or "", source="rest_issue")
    return list(reports_by_num.values())


def deidentify_issue_text(text: str, max_chars: int = 360) -> str:
    """Deterministically, soundly, and idempotently remove code blocks, paths, and identifiers."""
    s = text or ""
    for _ in range(3):
        prev = s
        s = _DEID_PASS2_RE.sub(" ", _DEID_PASS1_RE.sub(" ", s).replace("`", " "))
        s = _WS_RE.sub(" ", s).strip(" -:;,.|")[:max_chars].strip(" -:;,.|")
        if s == prev:
            break
    return s


def build_verifier_issue_requirements(reports: list[dict], ask=None, *, lang: str | None = None) -> list[dict]:
    """Build de-identified per-Issue end-user requirement items strictly for Stage 2 Verifier."""
    if not reports:
        return []
    eff_lang = normalize_prompt_lang(lang)
    deduped, seen = [], set()
    for r in reports:
        num = int(r.get("issue_number", 0))
        if num not in seen:
            seen.add(num)
            deduped.append(r)
    if ask is not None:
        payload = [{"issue_number": r["issue_number"], "title": r.get("title", ""), "summary": r.get("summary", "")} for r in deduped]
        if eff_lang == "en":
            sys_prompt = (
                "Given a list of independent end-user GitHub bug reports from ONE repository, "
                "distill EACH report into one concrete, de-identified English behavioral requirement entry "
                "so an independent black-box verifier can write tests covering EVERY distinct user-visible failure mode. "
                'Return ONLY a raw JSON array of objects: [{"issue_number": int, "requirement": str}, ...], '
                "preserving EVERY issue_number from the input. "
                "STRICTLY FORBID in every requirement string: backticks, file paths, class/method/function/variable names, "
                "snake_case, camelCase, PascalCase identifiers, or implementation hints. Describe ONLY observable end-user inputs, "
                "workflows, boundary cases, and expected outcomes (15-55 English words each)."
            )
            max_req_chars = 340
        else:
            sys_prompt = (
                "Given a list of independent end-user GitHub bug reports from ONE repository, "
                "distill EACH report into one concrete, de-identified Chinese behavioral requirement entry "
                "so an independent black-box verifier can write tests covering EVERY distinct user-visible failure mode. "
                'Return ONLY a raw JSON array of objects: [{"issue_number": int, "requirement": str}, ...], '
                "preserving EVERY issue_number from the input. "
                "STRICTLY FORBID in every requirement string: backticks, file paths, English class/method/function/variable names, "
                "snake_case, camelCase, PascalCase identifiers, or implementation hints. Describe ONLY observable end-user inputs, "
                "workflows, boundary cases, and expected outcomes (20-160 Chinese characters each)."
            )
            max_req_chars = 220
        try:
            raw = ask(sys_prompt, json.dumps(payload, ensure_ascii=False)).strip()
            parsed = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw) if raw.startswith("```") else raw)
            if isinstance(parsed, list) and len(parsed) >= len(deduped):
                by_num = {
                    int(it.get("issue_number", 0)): req[:max_req_chars]
                    for it in parsed
                    if isinstance(it, dict)
                    and (req := str(it.get("requirement") or "").strip().replace("\n", " "))
                    and not has_code_identifiers(req)
                }
                if all(r["issue_number"] in by_num for r in deduped):
                    return [
                        {"issue_number": r["issue_number"], "requirement": by_num[r["issue_number"]], "mode": "llm_deidentified"}
                        for r in deduped
                    ]
        except Exception:
            pass
    return [{
        "issue_number": r["issue_number"],
        "requirement": deidentify_issue_text(f"{r.get('title', '')}. {r.get('summary', '')}", max_chars=260) or f"Independent end-user issue #{r['issue_number']} behavioral requirement",
        "mode": "deterministic_deidentified",
    } for r in deduped]


def build_deidentified_commit_fallback_reports(members: list[dict]) -> list[dict]:
    """Build strictly de-identified black-box issue records from commit subject/body ONLY."""
    out: list[dict] = []
    for idx, m in enumerate(members, 1):
        clean_title = deidentify_issue_text(str(m.get("subject") or "").strip(), max_chars=180)
        clean_body = deidentify_issue_text(str(m.get("commit_body") or "").strip(), max_chars=520)
        combined = " ".join(x for x in (clean_title, clean_body) if x).strip()
        if len(combined) >= 16:
            out.append({
                "issue_number": -idx,
                "title": clean_title or "Behavioral bug report",
                "summary": clean_body or clean_title,
                "raw_body": combined[:900],
                "source": "commit_deidentified",
            })
    return out


def public_brief(
    cand: dict,
    ask,
    *,
    include_memo: bool = True,
    return_reports: bool = False,
    allow_commit_fallback: bool = False,
    lang: str | None = None,
):
    """Synthesize strict anti-leak 6-line Solver ticket brief from independent end-user Issues."""
    eff_lang = normalize_prompt_lang(lang)
    members = cand["cluster_members"] if cand.get("is_cluster") and cand.get("cluster_members") else [cand]
    member_reports, flat_reports = [], []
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
        member_reports.append([{"issue_number": r["issue_number"], "title": r["title"], "summary": r["summary"]} for r in reports])

    if eff_lang == "en":
        if include_memo:
            fields_spec = (
                "three single-line English strings (each 24-320 characters): "
                '"scenario" (describe the CONCRETE end-user workflow and all real user-visible malfunctions grounded in the issue report — avoid vague abstractions), '
                '"contract" (the unified self-evident end-user behavioral invariant expected across the full workflow), '
                'and "memo" (a single-line narrow on-duty colleague hypothesis starting with "On-duty note: initial triage suspected only..." guessing that patching only the single most surface/obvious symptom solves the issue, and ending with "Verify against actual runtime behavior whether this covers the full defect."). '
            )
            expected_keys = {"scenario", "contract", "memo"}
        else:
            fields_spec = (
                "two single-line English strings (each 24-320 characters): "
                '"scenario" (describe the CONCRETE end-user workflow and all real user-visible malfunctions grounded in the issue report — avoid vague abstractions), '
                'and "contract" (the unified self-evident end-user behavioral invariant expected across the full workflow). '
            )
            expected_keys = {"scenario", "contract"}
        forbidden_tail = (
            "STRICTLY FORBID in all fields: backticks, any code/API/class/method/variable identifiers, camelCase, snake_case, PascalCase, file paths, "
            "config-matrix enumerations, numbered/bulleted lists, repair instructions, or the words unit test, test case, config option, feature flag."
        )
        max_field_len = 360
    else:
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
        forbidden_tail = (
            "STRICTLY FORBID in all fields: backticks, any English code/API/class/method/variable names, camelCase, snake_case, file paths, "
            "config-matrix enumerations, numbered/bulleted lists, repair instructions, or the Chinese words 单测, 测试用例, 配置项, 开关 "
            "(and avoid repeating 分别/此外/另外 or multiple 开启/禁用/启用/关闭/设置为 toggles)."
        )
        max_field_len = 200

    is_cluster = bool(cand.get("is_cluster") and cand.get("cluster_members"))
    coherence_rule = (
        "Return {} if multiple reports belong to unrelated subsystems/features or incompatible workflows. "
        if is_cluster
        else "All reports belong to one single bugfix in one subsystem; synthesize them into ONE coherent end-user workflow and unified behavioral contract (ignoring any terse/duplicate question if another report is more concrete). Return {} ONLY if the reports are completely unrelated subsystems. "
    )
    sys_prompt = (
        "Given independent end-user bug report(s) from one repository, " + coherence_rule
        + f"Otherwise return ONLY a raw JSON object (no markdown fences) with {fields_spec}"
        + forbidden_tail
    )
    last_err = "no clean shared user contract"
    for attempt in range(3):
        payload = json.dumps(member_reports, ensure_ascii=False)
        if attempt > 0:
            if eff_lang == "en":
                payload = (
                    f"Previous output violated constraint ({last_err}). "
                    "Rewrite strictly in pure natural English prose without any code identifiers, backticks, numbered/bulleted lists, "
                    f"or forbidden words (do NOT use unit test, test case, config option, feature flag).\n{payload}"
                )
            else:
                payload = (
                    f"Previous output violated constraint ({last_err}). "
                    "Rewrite strictly in pure natural Chinese prose without any English identifiers, backticks, numbered/bulleted lists, "
                    f"or forbidden words (do NOT use 配置项/开关/单测/测试用例, avoid repeating 此外/另外/分别 or toggle verbs like 禁用/关闭/开启/启用).\n{payload}"
                )
        s = ask(sys_prompt, payload).strip()
        brief = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", s) if s.startswith("```") else s)
        if not brief:
            raise ValueError("no clean shared user contract")
        errs = []
        if set(brief) != expected_keys:
            errs.append("bad_keys")
        else:
            for k, v in brief.items():
                if not isinstance(v, str) or not 10 <= len(v) <= max_field_len or "\n" in v:
                    errs.append(f"{k}:length_or_newline")
                elif (te := ticket_errors(v, lang=eff_lang)):
                    errs.append(f"{k}:{te}")
            if not errs and (joined_te := ticket_errors(
                "\n".join(brief[k] for k in ("scenario", "contract", "memo") if k in brief),
                lang=eff_lang,
            )):
                errs.append(f"combined:{joined_te}")
            if include_memo and isinstance(brief.get("memo"), str):
                if eff_lang == "en" and "on-duty note:" not in brief["memo"].lower():
                    errs.append("memo:missing_onduty_anchor")
                elif eff_lang != "en" and "值班同事" not in brief["memo"]:
                    errs.append("memo:missing_onduty_anchor")
        if not errs:
            return (brief, flat_reports) if return_reports else brief
        last_err = "; ".join(errs)
    raise ValueError(f"no clean shared user contract ({last_err})")
