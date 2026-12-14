"""Shared offline container runner, WarmDockerPool (pre-imported pytest + os.fork()), and AST batch runner."""
from __future__ import annotations

import atexit, json, os, re, shlex, subprocess, threading, uuid
from pathlib import Path
from typing import Any

from config import CONTAINER_PYTHON_BIN, DOCKER_PLATFORM, PER_TEST_TIMEOUT_SEC
from docker_exec import build_isolated_python_run_cmd, normalize_pythonpath_rel, run_isolated_python_json
from rules_registry import PYTEST_SAFE_FLAGS

def run_python_in_container(image: str, *, script: str, payload: dict[str, Any], timeout_sec: int = 180, name_prefix: str = "rf-iso", python_bin: str = CONTAINER_PYTHON_BIN, mounts: list[str] | None = None, workdir: str | None = None, pull_never: bool = False, env: dict[str, str] | None = None, platform: str = DOCKER_PLATFORM) -> dict[str, Any]:
    """Unified cold-container JSON-in / JSON-out Python runner."""
    return run_isolated_python_json(image, script=script, payload=payload, timeout_sec=timeout_sec, name_prefix=name_prefix, python_bin=python_bin, mounts=mounts, workdir=workdir, pull_never=pull_never, env=env, platform=platform)


_WARM_DAEMON_PY = r'''
import json, os, re, shutil, signal, sys, tempfile, time
from pathlib import Path
import pytest
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
base_repo, n_slots = Path("/base_repo"), max(1, min(8, int(os.environ.get("RF_WARM_SLOTS", "6"))))
pp_rels, safe_flags = json.loads(os.environ.get("RF_PYTHONPATH_REL", '["src","lib","."]')), json.loads(os.environ.get("RF_PYTEST_SAFE_FLAGS", "[]"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
base_cache = {p.relative_to(base_repo).as_posix(): p.read_bytes() for p in base_repo.rglob("*") if p.is_file()}
slot_roots = []
for si in range(n_slots):
    sr = Path(f"/tmp/rf_warm_slot_{si}"); shutil.rmtree(sr, ignore_errors=True); shutil.copytree(base_repo, sr); slot_roots.append(sr)
def _apply_mem(tdir: Path, diff_txt: str):
    if not diff_txt or not diff_txt.strip(): return True, []
    dirty = []
    for ch in [c for c in re.split(r"(?m)(?=^diff --git )", diff_txt) if c.strip()]:
        if any(k in ch for k in ("Binary files ", "GIT binary patch", "rename from ")): return False, dirty
        mn, mo = re.search(r"^\+\+\+ (?:b/(.+)|(/dev/null))$", ch, re.M), re.search(r"^--- (?:a/(.+)|(/dev/null))$", ch, re.M)
        if not mn: continue
        if mn.group(2) == "/dev/null" and mo and mo.group(1):
            rel = mo.group(1).split("\t", 1)[0].strip(); dst = tdir / rel
            if dst.exists(): dst.unlink()
            dirty.append(rel); continue
        rel = mn.group(1).split("\t", 1)[0].strip()
        old = [] if "new file mode " in ch else base_cache.get(rel, b"").decode("utf-8", errors="replace").splitlines(True)
        out, si, raw, i = [], 0, ch.splitlines(True), 0
        while i < len(raw):
            if not (hm := HUNK_RE.match(raw[i])): i += 1; continue
            ost = max(0, int(hm.group(1)) - 1) if int(hm.group(1)) > 0 else 0
            if ost < si or ost > len(old): return False, dirty
            out.extend(old[si:ost]); si = ost; i += 1
            while i < len(raw) and not raw[i].startswith("@@ "):
                ln = raw[i]
                if ln.startswith("\\ No newline"):
                    if out and out[-1].endswith("\n"): out[-1] = out[-1][:-1]
                elif ln.startswith("+"): out.append(ln[1:])
                elif ln.startswith(("-", " ")):
                    if si >= len(old) or old[si].rstrip("\r\n") != ln[1:].rstrip("\r\n"): return False, dirty
                    if ln.startswith(" "): out.append(old[si])
                    si += 1
                i += 1
        out.extend(old[si:]); dst = tdir / rel; dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes("".join(out).encode("utf-8")); dirty.append(rel)
    return True, dirty
def _restore(tdir: Path, dirty):
    for rel in dirty:
        dst = tdir / rel
        if rel in base_cache: dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(base_cache[rel])
        elif dst.exists(): dst.unlink()
class _Col:
    def __init__(self, ptt, dl): self.tests, self.failed, self.errors, self.ptt, self.dl = {}, [], {}, int(ptt), dl
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        if self.ptt > 0:
            t = max(1, min(self.ptt, int(self.dl - time.monotonic()))) if self.dl > 0 else self.ptt
            old = signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(TimeoutError(f"per-test timeout ({self.ptt}s)"))); signal.alarm(t)
            try: yield
            finally:
                signal.alarm(0); signal.signal(signal.SIGALRM, old)
                if self.dl > 0: signal.alarm(max(1, int(self.dl - time.monotonic())))
        else: yield
    def pytest_runtest_logreport(self, report):
        if report.when == "call" or (report.when != "call" and report.failed):
            nm = report.nodeid.split("::")[-1]
            if report.failed:
                self.tests[nm] = "FAIL"
                if nm not in self.failed: self.failed.append(nm)
                if (msg := str(getattr(report, "longreprtext", "") or "").strip().splitlines()): self.errors[nm] = msg[-1][:240]
            else: self.tests[nm] = "SKIP" if report.skipped else "PASS"
def _spawn(sp, cwd, ptt, sto):
    r_fd, w_fd = os.pipe(); pid = os.fork()
    if pid == 0:
        os.close(r_fd); wtmp = tempfile.mkdtemp(prefix="rf_wtmp_")
        try:
            os.environ["TMPDIR"] = os.environ["TEMP"] = os.environ["TMP"] = wtmp; os.chdir(cwd)
            for rel in reversed(pp_rels):
                if (p := cwd if rel in ("", ".") else (cwd / rel)).exists(): sys.path.insert(0, str(p))
            dn = open(os.devnull, "w"); os.dup2(dn.fileno(), 1); os.dup2(dn.fileno(), 2)
            col = _Col(ptt, (time.monotonic() + sto) if sto > 0 else 0.0)
            if sto > 0: signal.signal(signal.SIGALRM, lambda s, f: os._exit(124)); signal.alarm(sto)
            rc = int(pytest.main(["-q", *safe_flags, sp], plugins=[col])); signal.alarm(0)
            pc = sum(1 for v in col.tests.values() if v == "PASS")
            res = {"applied": True, "rc": rc, "passed": (rc == 0 and bool(col.tests) and not col.failed), "passed_count": pc, "total_count": len(col.tests), "tests": col.tests, "failed": col.failed, "failed_tests": col.failed, "errors": col.errors, "tail": "\n".join(f"{k}: {v}" for k, v in list(col.errors.items())[:5])[-1000:]}
        except BaseException as exc:
            res = {"applied": True, "rc": 1, "passed": False, "passed_count": 0, "total_count": 0, "tests": {}, "failed": ["child_exception"], "failed_tests": ["child_exception"], "errors": {"_exc": repr(exc)}, "tail": repr(exc)[:1000]}
        os.write(w_fd, json.dumps(res).encode("utf-8")); os.close(w_fd); shutil.rmtree(wtmp, ignore_errors=True); os._exit(0)
    os.close(w_fd); return pid, r_fd
def _reap(pid, r_fd):
    chunks = []
    while (b := os.read(r_fd, 65536)): chunks.append(b)
    os.close(r_fd); _, st = os.waitpid(pid, 0); raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    return json.loads(raw) if raw else {"applied": True, "rc": (st >> 8) if os.WIFEXITED(st) else 124, "passed": False, "passed_count": 0, "total_count": 0, "tests": {}, "failed": ["suite_timeout_or_crash"], "failed_tests": ["suite_timeout_or_crash"], "errors": {}, "tail": "TIMEOUT_OR_CRASH"}
sys.stdout.write("READY\n"); sys.stdout.flush()
for line in sys.stdin:
    if not (line := line.strip()): continue
    req = json.loads(line)
    if req.get("cmd") == "quit": break
    sp = Path("/tmp/rf_warm_suite.py"); sp.write_text(req["suite_code"], encoding="utf-8")
    ptt, sto, items, out = int(req.get("per_test_timeout", 15)), int(req.get("timeout_sec", 120)), list(req["patches"].items()), {}
    stride = len(slot_roots) if bool(req.get("parallel", True)) else 1
    for i0 in range(0, len(items), stride):
        active = []
        for idx, (nm, pd) in enumerate(items[i0:i0 + stride]):
            sr = slot_roots[idx]; ok, dirty = _apply_mem(sr, pd)
            if not ok: _restore(sr, dirty); out[nm] = {"applied": False, "rc": -1, "passed": False, "passed_count": 0, "total_count": 0, "tests": {}, "failed": ["APPLY_FAILED"], "failed_tests": ["APPLY_FAILED"], "errors": {}, "tail": "APPLY_FAILED"}
            else: active.append((nm, sr, dirty, *_spawn(str(sp), sr, ptt, sto)))
        for nm, sr, dirty, pid, r_fd in active:
            try: out[nm] = _reap(pid, r_fd)
            finally: _restore(sr, dirty)
    sys.stdout.write(json.dumps(out) + "\n"); sys.stdout.flush()
'''

_COLD_FALLBACK_PY = r'''
import json, os, shutil, subprocess, sys, tempfile, xml.etree.ElementTree as ET
from pathlib import Path
req = json.load(sys.stdin); py, ptt, work = req["python_bin"], int(req.get("per_test_timeout", 15)), Path("/tmp/rf_cold_repo")
shutil.copytree(Path("/base_repo"), work); os.chdir(work)
for a in (["init","-q"],["add","-f","."],["-c","user.name=V","-c","user.email=v@local","commit","--allow-empty","-qm","base"]): subprocess.run(["git",*a], check=True)
pp = [str(p) for r in (req.get("pythonpath_rel") or ["src","lib","."]) if (p := (work if r in ("",".") else work/r)).exists()]
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sp = Path("/tmp/rf_cold_suite.py"); sp.write_text(req["suite_code"], encoding="utf-8"); out = {}
with tempfile.TemporaryDirectory() as td:
    (Path(td)/"rf_to.py").write_text(f"import pytest,signal\n@pytest.hookimpl(hookwrapper=True)\ndef pytest_runtest_call(item):\n t={ptt}\n if t>0:\n  o=signal.signal(signal.SIGALRM,lambda s,f:(_ for _ in ()).throw(TimeoutError(f'per-test timeout ({{t}}s)')))\n  signal.alarm(t)\n  try: yield\n  finally: signal.alarm(0);signal.signal(signal.SIGALRM,o)\n else: yield\n", encoding="utf-8")
    os.environ["PYTHONPATH"], xml = os.pathsep.join([td, *pp]), Path(td)/"res.xml"
    for nm, pd in req["patches"].items():
        subprocess.run(["git","reset","--hard","HEAD"], capture_output=True, check=True); subprocess.run(["git","clean","-fd"], capture_output=True, check=True)
        if pd.strip() and subprocess.run(["git","apply","--whitespace=nowarn","-"], input=(pd.rstrip("\n")+"\n").encode(), capture_output=True).returncode != 0:
            out[nm] = {"applied":False,"rc":-1,"passed":False,"passed_count":0,"total_count":0,"tests":{},"failed":["APPLY_FAILED"],"failed_tests":["APPLY_FAILED"],"errors":{},"tail":"APPLY_FAILED"}; continue
        if xml.exists(): xml.unlink()
        try: pr = subprocess.run([py,"-m","pytest","-q","-p","rf_to",*(req.get("safe_flags") or []),f"--junitxml={xml}",str(sp)], timeout=int(req.get("timeout_sec",120)), capture_output=True, text=True); rc, tail = pr.returncode, ((pr.stdout or "")+"\n"+(pr.stderr or ""))[-1000:]
        except subprocess.TimeoutExpired: rc, tail = 124, "TIMEOUT"
        tests, failed, errors = {}, [], {}
        if xml.exists():
            for tc in ET.parse(str(xml)).iter("testcase"):
                tn, st, msg = tc.get("name","unknown"), "PASS", ""
                for tag, lbl in (("error","ERROR"),("failure","FAIL"),("skipped","SKIP")):
                    if (el := tc.find(tag)) is not None: st, msg = lbl, (el.get("message") or (el.text or "")).strip().splitlines()[0][:240]; break
                tests[tn] = st
                if st in ("FAIL","ERROR"): failed.append(tn)
                if msg: errors[tn] = msg
        pc = sum(1 for v in tests.values() if v == "PASS")
        out[nm] = {"applied":True,"rc":rc,"passed":(rc==0 and bool(tests) and not failed),"passed_count":pc,"total_count":len(tests),"tests":tests,"failed":failed,"failed_tests":failed,"errors":errors,"tail":tail}
print(json.dumps(out))
'''


class WarmDockerPool:
    """Reusable hardened warm container pool using pre-imported pytest + parallel `os.fork()`."""
    def __init__(self, image: str, base_repo: str | Path, *, pythonpath_rel: str | list[str] | None = None, python_bin: str = CONTAINER_PYTHON_BIN, platform: str = DOCKER_PLATFORM, isolation: str | None = None, slots: int = 6, pull_never: bool = False) -> None:
        self.image, self.base_repo, self.pythonpath_rel = image, Path(base_repo).resolve(), normalize_pythonpath_rel(pythonpath_rel)
        self.python_bin, self.platform, self.pull_never = python_bin, platform, pull_never
        self.isolation = (isolation or os.environ.get("REPOFORGE_DOCKER_ISOLATION") or "warm-fork").strip().lower()
        self.slots, self._proc, self._cname, self._lock = max(1, min(8, int(slots))), None, None, threading.Lock()
    def _start(self) -> None:
        if self._proc is not None and self._proc.poll() is None: return
        self.close(); self._cname = f"rf-warm-{uuid.uuid4().hex[:12]}"
        cmd = build_isolated_python_run_cmd(self.image, script=_WARM_DAEMON_PY, python_bin=self.python_bin, mounts=[f"{self.base_repo}:/base_repo:ro"], name=self._cname, workdir="/tmp", pull_never=self.pull_never, platform=self.platform, interactive_stdin=True, unbuffered=True, env={"RF_WARM_SLOTS": str(self.slots), "RF_PYTHONPATH_REL": json.dumps(self.pythonpath_rel), "RF_PYTEST_SAFE_FLAGS": json.dumps(list(PYTEST_SAFE_FLAGS))})
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if (ready := proc.stdout.readline().strip() if proc.stdout else "") != "READY":
            err = (proc.stderr.read() if proc.stderr else "")[-400:]; proc.kill(); subprocess.run(["docker","rm","-f",self._cname], capture_output=True); self._cname = None
            raise RuntimeError(f"WarmDockerPool boot failed: {ready!r} {err}")
        self._proc = proc; _LIVE_POOLS.add(self)
    def evaluate_patches(self, suite_code: str, patches: dict[str, str], *, timeout_sec: int = 120, per_test_timeout: int = PER_TEST_TIMEOUT_SEC, parallel: bool = True) -> dict[str, dict[str, Any]]:
        if self.isolation == "cold": return self._eval_cold(suite_code, patches, timeout_sec=timeout_sec, per_test_timeout=per_test_timeout)
        with self._lock:
            try:
                self._start(); assert self._proc and self._proc.stdin and self._proc.stdout
                self._proc.stdin.write(json.dumps({"suite_code": suite_code, "patches": patches, "timeout_sec": timeout_sec, "per_test_timeout": per_test_timeout, "parallel": parallel}) + "\n"); self._proc.stdin.flush()
                got: list[str] = []
                t = threading.Thread(target=lambda: got.append(self._proc.stdout.readline()), daemon=True)  # type: ignore[union-attr]
                t.start(); t.join(timeout=max(60, 30 + len(patches) * timeout_sec))
                if t.is_alive() or not got or not got[0]: raise RuntimeError("warm daemon timeout")
                res = json.loads(got[0])
                if (retry := {k: patches[k] for k, v in res.items() if not v.get("applied", True) and patches.get(k, "").strip()}):
                    res.update(self._eval_cold(suite_code, retry, timeout_sec=timeout_sec, per_test_timeout=per_test_timeout))
                return res
            except Exception:
                self.close(); return self._eval_cold(suite_code, patches, timeout_sec=timeout_sec, per_test_timeout=per_test_timeout)
    def _eval_cold(self, suite_code: str, patches: dict[str, str], *, timeout_sec: int, per_test_timeout: int) -> dict[str, dict[str, Any]]:
        return run_isolated_python_json(self.image, script=_COLD_FALLBACK_PY, payload={"suite_code": suite_code, "patches": patches, "timeout_sec": timeout_sec, "per_test_timeout": per_test_timeout, "python_bin": self.python_bin, "pythonpath_rel": self.pythonpath_rel, "safe_flags": list(PYTEST_SAFE_FLAGS)}, timeout_sec=max(120, 60 + len(patches) * timeout_sec), name_prefix="rf-cold", python_bin=self.python_bin, mounts=[f"{self.base_repo}:/base_repo:ro"], workdir="/tmp", pull_never=self.pull_never, platform=self.platform)
    def close(self) -> None:
        proc, cname = self._proc, self._cname; self._proc = self._cname = None; _LIVE_POOLS.discard(self)
        if proc is not None:
            try:
                if proc.stdin and proc.poll() is None: proc.stdin.write('{"cmd":"quit"}\n'); proc.stdin.flush(); proc.wait(timeout=5)
            except Exception:
                try: proc.kill()
                except Exception: pass
        if cname: subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
    def __enter__(self) -> "WarmDockerPool": return self
    def __exit__(self, *exc: Any) -> None: self.close()


_LIVE_POOLS: set[WarmDockerPool] = set()
atexit.register(lambda: [p.close() for p in list(_LIVE_POOLS)])

_AST_BATCH_BOOT = r'''
import json, os, shlex, subprocess, sys, tempfile, xml.etree.ElementTree as ET
from pathlib import Path
m = json.load(sys.stdin); base, source, root = m.pop("base"), m.pop("source"), Path("/tmp/workrepo"); root.mkdir(); os.chdir(root)
with tempfile.TemporaryFile() as f:
    subprocess.run(["git","-c","safe.directory="+source,"-C",source,"archive",base], check=True, stdout=f); f.seek(0); subprocess.run(["tar","-xf","-"], check=True, stdin=f)
for a in (["init","-q"],["add","-f","."],["-c","user.name=Verifier","-c","user.email=test@localhost","commit","--allow-empty","-qm","baseline"]): subprocess.run(["git",*a], check=True)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; pp_rels = m.get("pythonpath_rel") or ["src","lib","."]
if isinstance(pp_rels, str): pp_rels = [pp_rels,"src","lib","."]
os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(str(p) for r in [*pp_rels,"src","lib","."] if (p := (root if str(r).strip().strip("/") in ("",".") else root/str(r).strip().strip("/"))).exists()))
def git(*a, **kw): return subprocess.run(["git","-c","safe.directory="+str(root),*a], stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)
ptt = int(m.get("per_test_timeout", 15))
plug = f"import pytest,signal\ndef pytest_collection_modifyitems(items):\n for it in items: it.user_properties.append(('comput_nodeid',it.nodeid))\n@pytest.hookimpl(hookwrapper=True)\ndef pytest_runtest_call(item):\n t={ptt}\n if t>0:\n  o=signal.signal(signal.SIGALRM,lambda s,f:(_ for _ in ()).throw(TimeoutError(f'per-test timeout ({{t}}s)')))\n  signal.alarm(t)\n  try: yield\n  finally: signal.alarm(0);signal.signal(signal.SIGALRM,o)\n else: yield\n"
out = {}
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp); (d/"comput_ids.py").write_text(plug, encoding="utf-8"); os.environ["PYTHONPATH"], xml = tmp+os.pathsep+os.environ["PYTHONPATH"], d/"results.xml"
    for name, diff in m["patches"].items():
        git("reset","--hard","HEAD",check=True); git("clean","-fd",check=True)
        ok = (not diff.strip()) or git("apply","--whitespace=nowarn","-",input=(diff.rstrip("\n")+"\n").encode()).returncode == 0; out[name] = {}
        for i, (suite, code) in enumerate(m["suites"].items()):
            path = d/f"test_suite_{i}.py"; path.write_text(code, encoding="utf-8")
            if not ok: out[name][suite] = dict(applied=False,returncode=-1,tests={},errors={},tail="pytest exit -1"); continue
            if xml.exists(): xml.unlink()
            try: rc = subprocess.run(shlex.split(m["cmd"])+["-p","comput_ids","-p","no:cacheprovider","-o","addopts=","-o","filterwarnings=default","-W","ignore",f"--junitxml={xml}",str(path)], timeout=m["timeout"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
            except subprocess.TimeoutExpired: rc = 124
            tests, errs = {}, {}
            if xml.exists():
                for tc in ET.parse(str(xml)).iter("testcase"):
                    if (prop := tc.find("./properties/property[@name='comput_nodeid']")) is None: continue
                    key, st, msg = prop.get("value"), "PASS", ""
                    for k, v in (("error","ERROR"),("failure","FAIL"),("skipped","SKIP")):
                        if (el := tc.find(k)) is not None: st, msg = v, (el.get("message") or (el.text or "")).strip().splitlines()[0][:240]; break
                    tests[key] = "ERROR" if key in tests else st
                    if msg: errs[key] = msg
            out[name][suite] = dict(applied=True,returncode=rc,tests={k.split("::",1)[-1]:v for k,v in tests.items()},errors={k.split("::",1)[-1]:v for k,v in errs.items()},tail=f"pytest exit {rc}")
print(json.dumps(out))
'''


def run_ast_batch(task: dict[str, Any], suites: dict[str, str], patches: dict[str, str], per_run_timeout: int = 120, per_test_timeout: int = PER_TEST_TIMEOUT_SEC) -> dict[str, Any]:
    """Run a batch of `(patch, suite)` pytest evaluations in an isolated local-image container."""
    img, base, extra = task["docker_image"], task["base"], task.get("pytest_args", [])
    if not re.fullmatch(r"[a-z0-9][a-zA-Z0-9_./:@-]*", img) or not re.fullmatch(r"[0-9a-fA-F]{7,40}", base): raise ValueError("invalid image or base")
    if not isinstance(extra, list) or not all(isinstance(s, str) for s in extra): raise ValueError("pytest_args must be a list of strings")
    host, base_cmd = task.get("host_repo"), task.get("test_cmd") or shlex.join([task["python_bin"], "-m", "pytest"])
    return run_isolated_python_json(img, script=_AST_BATCH_BOOT, payload={"source": "/host_repo" if host else task["repo_dir"], "base": base, "mode": "batch", "timeout": per_run_timeout, "per_test_timeout": per_test_timeout, "suites": suites, "patches": patches, "pythonpath_rel": normalize_pythonpath_rel(task.get("pythonpath_rel")), "cmd": shlex.join(shlex.split(base_cmd) + extra)}, timeout_sec=120 + len(patches) * (30 + len(suites) * per_run_timeout), name_prefix="ast-ut", python_bin=task["python_bin"], mounts=[f"{Path(host).resolve(strict=True)}:/host_repo:ro"] if host else [], workdir="/tmp", pull_never=True)
