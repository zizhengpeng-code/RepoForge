#!/usr/bin/env python3
"""Isolated Docker verifier for SWE-bench Verified images.

Supports:
1. Extracting baseline source context from `/testbed` (blind to golden.patch).
2. Filtering candidate pytest files against `nop` (must fail) and `golden` (must pass).
3. Batch-evaluating all 12 public model patches inside a single `--network none` container
   using clean git resets between patches, returning per-test PASS/FAIL/ERROR vectors.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def docker_image_for(instance_id: str) -> str:
    return f"swebench/sweb.eval.x86_64.{instance_id.replace('__', '_1776_').lower()}:latest"


def ensure_image(instance_id: str) -> str:
    image = docker_image_for(instance_id)
    chk = subprocess.run(["docker", "image", "inspect", image], capture_output=True)
    if chk.returncode != 0:
        print(f"[docker] Pulling {image}...", flush=True)
        subprocess.run(["docker", "pull", image], check=True)
    return image


def extract_files_from_container(instance_id: str, rel_paths: List[str], max_chars_per_file: int = 18000) -> Dict[str, str]:
    """Read specified baseline files from `/testbed` inside the SWE-bench container."""
    image = ensure_image(instance_id)
    py_script = r"""
import json, sys
from pathlib import Path
paths = json.loads(sys.argv[1])
max_c = int(sys.argv[2])
out = {}
root = Path('/testbed')
for p in paths:
    fp = root / p
    if fp.is_file():
        txt = fp.read_text(encoding='utf-8', errors='replace')
        out[p] = txt[:max_c]
print(json.dumps(out))
"""
    cmd = [
        "docker", "run", "--rm", "--network", "none", image,
        "bash", "-lc",
        f"source /opt/miniconda3/bin/activate && conda activate testbed && python -c {subprocess.list2cmdline([py_script])} {subprocess.list2cmdline([json.dumps(rel_paths)])} {max_chars_per_file}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to extract files from {image}: {res.stderr[:500]}")
    # Parse last JSON line in stdout
    for line in reversed(res.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    return {}


def parse_junit_xml(xml_path: Path) -> Dict[str, str]:
    """Parse JUnit XML into {test_name: 'PASS'|'FAIL'|'ERROR'|'SKIP'}."""
    if not xml_path.is_file():
        return {}
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError:
        return {}
    results: Dict[str, str] = {}
    for tc in tree.iter("testcase"):
        name = tc.attrib.get("name", "")
        cls = tc.attrib.get("classname", "")
        full = f"{cls}::{name}" if cls else name
        # Keep simple function name key if standalone module
        short = name
        key = short if short.startswith("test_") else full
        if tc.find("failure") is not None:
            results[key] = "FAIL"
        elif tc.find("error") is not None:
            results[key] = "ERROR"
        elif tc.find("skipped") is not None:
            results[key] = "SKIP"
        else:
            results[key] = "PASS"
    return results


def run_batch_in_container(
    instance_id: str,
    test_files: Dict[str, str],
    patches: Dict[str, str],
    per_run_timeout: int = 90,
    is_django: bool = False,
) -> Dict[str, Dict[str, Dict[str, object]]]:
    """Run one or more candidate test files against multiple patches in ONE isolated container.

    Args:
        instance_id: SWE-bench instance_id.
        test_files: {suite_name: python_test_source_code}.
        patches: {patch_name: unified_diff_text} (empty string = nop baseline).
        per_run_timeout: seconds per (patch, suite) pytest run.
        is_django: whether to bootstrap django settings before pytest if needed.

    Returns:
        {patch_name: {suite_name: {"applied": bool, "returncode": int, "tests": {test_name: status}, "tail": str}}}
    """
    image = ensure_image(instance_id)

    with tempfile.TemporaryDirectory(prefix=f"comput_{instance_id}_") as tmp:
        tmp_path = Path(tmp)
        in_dir = tmp_path / "in"
        out_dir = tmp_path / "out"
        tests_dir = in_dir / "tests"
        patches_dir = in_dir / "patches"
        tests_dir.mkdir(parents=True)
        patches_dir.mkdir(parents=True)
        out_dir.mkdir(parents=True)

        suite_names = list(test_files.keys())
        for sname, code in test_files.items():
            (tests_dir / f"test_{sname}.py").write_text(code, encoding="utf-8")

        patch_order = list(patches.keys())
        for pname, pdiff in patches.items():
            txt = pdiff or ""
            if txt and not txt.endswith("\n"):
                txt += "\n"
            (patches_dir / f"{pname}.diff").write_text(txt, encoding="utf-8")

        manifest = {
            "suites": suite_names,
            "patches": patch_order,
            "timeout": per_run_timeout,
            "is_django": is_django,
        }
        (in_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        runner_py = r"""
import json, os, shutil, subprocess, sys
from pathlib import Path

manifest = json.loads(Path("/work_in/manifest.json").read_text())
suites = manifest["suites"]
patches = manifest["patches"]
timeout = int(manifest["timeout"])
is_django = bool(manifest["is_django"])

repo = Path("/testbed")
out_dir = Path("/work_out")
summary = {}

def git_reset():
    subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=str(repo), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    subprocess.run(["git", "clean", "-fd"], cwd=str(repo), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

# Detect pytest availability
has_pytest = shutil.which("pytest") is not None

for pname in patches:
    git_reset()
    pfile = Path(f"/work_in/patches/{pname}.diff")
    pcontent = pfile.read_text(encoding="utf-8", errors="replace")
    applied = True
    apply_err = ""
    if pcontent.strip():
        ap = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", str(pfile)],
            cwd=str(repo), stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True
        )
        if ap.returncode != 0:
            # Fallback to 3-way or reject-less patch
            ap2 = subprocess.run(
                ["patch", "-p1", "--batch", "--fuzz=3", "-i", str(pfile)],
                cwd=str(repo), stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True
            )
            if ap2.returncode != 0:
                applied = False
                apply_err = ((ap.stderr or "") + "\n" + (ap2.stderr or ""))[:800]

    summary[pname] = {}
    for sname in suites:
        if not applied:
            summary[pname][sname] = {
                "applied": False,
                "returncode": -1,
                "xml": None,
                "tail": f"PATCH_APPLY_FAILED: {apply_err}",
            }
            continue

        # Copy test file to /tmp so repo stays clean
        t_src = Path(f"/work_in/tests/test_{sname}.py")
        t_dst = Path(f"/tmp/test_{sname}.py")
        shutil.copy2(str(t_src), str(t_dst))
        xml_out = out_dir / f"{pname}__{sname}.xml"
        if xml_out.exists():
            xml_out.unlink()

        env = os.environ.copy()
        env["PYTHONPATH"] = f"/testbed:{env.get('PYTHONPATH', '')}"
        if is_django:
            env.setdefault("DJANGO_SETTINGS_MODULE", "test_sqlite")
            env["PYTHONPATH"] = f"/testbed/tests:{env['PYTHONPATH']}"

        if has_pytest:
            cmd = [
                "pytest", "-o", "addopts=", "-q",
                f"--junitxml={xml_out}", str(t_dst),
            ]
        else:
            # Fallback unittest XML shim for environments without pytest
            cmd = ["python", "/work_in/unittest_shim.py", str(t_dst), sname, str(xml_out)]

        try:
            proc = subprocess.run(
                cmd, cwd=str(repo), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                universal_newlines=True, timeout=timeout
            )
            tail = ((proc.stdout or "") + "\n" + (proc.stderr or ""))[-1200:]
            rc = proc.returncode
        except subprocess.TimeoutExpired as exc:
            tail = f"TIMEOUT after {timeout}s\n{str(exc.stdout or '')[-500:]}"
            rc = 124

        summary[pname][sname] = {
            "applied": True,
            "returncode": rc,
            "xml": xml_out.name if xml_out.is_file() else None,
            "tail": tail,
        }

git_reset()
(out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
"""
        (in_dir / "runner.py").write_text(runner_py, encoding="utf-8")
        unittest_shim = (
            "import importlib.util, inspect, os, sys, traceback, xml.etree.ElementTree as ET\n"
            "t_dst, sname, xml_out = sys.argv[1], sys.argv[2], sys.argv[3]\n"
            "if os.environ.get('DJANGO_SETTINGS_MODULE'):\n"
            "    try:\n"
            "        import django\n"
            "        if not django.apps.apps.ready:\n"
            "            django.setup()\n"
            "    except Exception:\n"
            "        pass\n"
            "spec = importlib.util.spec_from_file_location('mod', t_dst)\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "root = ET.Element('testsuite', name=sname)\n"
            "rc = 0\n"
            "for name, fn in sorted(inspect.getmembers(mod, inspect.isfunction)):\n"
            "    if not name.startswith('test_'):\n"
            "        continue\n"
            "    tc = ET.SubElement(root, 'testcase', classname=sname, name=name)\n"
            "    try:\n"
            "        fn()\n"
            "    except AssertionError as e:\n"
            "        rc = 1\n"
            "        f = ET.SubElement(tc, 'failure', message=str(e))\n"
            "        f.text = traceback.format_exc()\n"
            "    except Exception as e:\n"
            "        rc = 1\n"
            "        er = ET.SubElement(tc, 'error', message=str(e))\n"
            "        er.text = traceback.format_exc()\n"
            "ET.ElementTree(root).write(xml_out, encoding='utf-8', xml_declaration=True)\n"
            "sys.exit(rc)\n"
        )
        (in_dir / "unittest_shim.py").write_text(unittest_shim, encoding="utf-8")

        docker_cmd = [
            "docker", "run", "--rm", "--network", "none",
            "-v", f"{in_dir}:/work_in:ro",
            "-v", f"{out_dir}:/work_out:rw",
            image,
            "bash", "-lc",
            "source /opt/miniconda3/bin/activate && conda activate testbed && python /work_in/runner.py",
        ]
        total_timeout = max(180, len(patches) * len(test_files) * per_run_timeout + 60)
        proc = subprocess.run(docker_cmd, capture_output=True, text=True, timeout=total_timeout)
        summary_file = out_dir / "summary.json"
        if not summary_file.is_file():
            raise RuntimeError(
                f"Container runner failed (rc={proc.returncode}):\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}"
            )

        raw_summary = json.loads(summary_file.read_text(encoding="utf-8"))
        parsed: Dict[str, Dict[str, Dict[str, object]]] = {}
        for pname, suites_map in raw_summary.items():
            parsed[pname] = {}
            for sname, info in suites_map.items():
                xml_name = info.get("xml")
                tests_map = parse_junit_xml(out_dir / xml_name) if xml_name else {}
                parsed[pname][sname] = {
                    "applied": info["applied"],
                    "returncode": info["returncode"],
                    "tests": tests_map,
                    "tail": info["tail"],
                }
        return parsed
