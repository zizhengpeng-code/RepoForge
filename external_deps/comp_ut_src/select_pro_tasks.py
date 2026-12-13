"""Select witnessed nop/golden pairs with public, baseline source evidence."""
import argparse, collections, datetime, io, json, re, shlex, subprocess
from pathlib import Path
from hunk_ablation import parse_unified_diff_hunks
from pro_docker_verifier import ensure_pro_image, extract_files_from_pro_container, run_orig_ut_in_pro_container

D = Path(__file__).resolve().parents[1]/'data'
CACHE = D/'swebench_pro_python.jsonl'
DEST = D/'gate1_v2_5tasks.json'

def fetch():
    import requests, pyarrow.parquet as pq
    url='https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro/resolve/main/data/default/test-00000-of-00001.parquet'
    r=requests.get(url,timeout=90); r.raise_for_status()
    rows=[x for x in pq.read_table(io.BytesIO(r.content)).to_pylist() if x['repo_language'].lower()=='python']; assert rows
    CACHE.write_text(''.join(json.dumps(x)+'\n' for x in rows))

def substantive(h):
    if not h['is_functional'] or not h['file'].endswith('.py'): return False
    def body(side):
        return [s[1:].strip() for s in h['lines'] if s.startswith(side) and s[1:].strip() and not re.match(r'^\s*(?:#|(?:async )?def |class |import |from |[\w.]+\s*:\s*[\w\[\]., |]+$)',s[1:])]
    old,new=body('-'),body('+'); return old!=new and any(re.search(r'\b(return|if|for|raise|yield|while|assert|with|del|elif)\b|\w\(|(?<!:)=(?!=)',x) for x in old+new)

def candidate(row):
    raw=row['requirements']; req=list(dict.fromkeys(' '.join(x.split()) for x in re.split(r'(?m)^\s*(?:[-*]|\d+[.)])\s+',raw)[1:] if x.strip()))
    if len(req)<4: return
    if re.search(r'\b(CVE-\d+|vulnerabilit\w*|exploit|injection|remote code execution|privilege escalation|path traversal)\b',row['problem_statement']+' '+raw,re.I): return
    n=sum(substantive(h) for f in parse_unified_diff_hunks(row['patch']) for h in f['hunks'])
    if n<4: return
    t={k:row[k] for k in ['instance_id','repo','docker_image','problem_statement','interface','patch','test_patch']}; t.update(requirements=req,requirements_raw=raw,functional_hunk_count=n)
    for k in ['fail_to_pass','pass_to_pass']:
        v=json.loads(row[k]);
        if not isinstance(v,list) or not v or not all(isinstance(s,str) and re.match(r'^[\w./-]+\.py::',s) and not s.startswith(('-','/','..')) for s in v): return
        t[k]=list(dict.fromkeys(v))
    return t

def paths(t):
    text=' '.join(str(t[k]) for k in ('problem_statement','requirements_raw','interface'))
    ps=re.findall(r'(?<![\w/-])(?:\./)?([\w-]+(?:/[\w.-]+)*\.py)\b',text)
    return list(dict.fromkeys(p for p in ps if not re.search(r'(?:^|/)(?:tests?|testing|test_[^/]*)(?:/|\.py$)|_test\.py$',p)))

def probe(t):
    im=ensure_pro_image(t['docker_image']); cmd=['docker','run','--rm','--network','none','--entrypoint','sh',im,'-ec', '''for d in "$PWD" /app /testbed; do if [ -d "$d/.git" ]; then cd "$d"; break; fi; done; test -d .git; pwd; for p in .venv/bin/python venv/bin/python /opt/venv/bin/python python python3; do if "$p" -c 'import pytest' 2>/dev/null; then "$p" -c 'import sys;print(sys.executable)'; exit; fi; done; exit 1''']; lines=subprocess.run(cmd,timeout=60,check=True,capture_output=True,text=True).stdout.strip().splitlines(); t['repo_dir'],t['python_bin']=lines[-2:]; t['test_cmd']=shlex.quote(t['python_bin'])+' -m pytest'

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--fetch',action='store_true'); ap.add_argument('--list',action='store_true'); a=ap.parse_args()
    if a.fetch or not CACHE.exists(): fetch()
    groups=collections.defaultdict(list)
    for line in CACHE.open():
        t=candidate(json.loads(line));
        if t: groups[t['repo']].append(t)
    for repo,g in groups.items():
        g.sort(key=lambda t:(len(t['pass_to_pass']),len(t['patch']),t['instance_id'])); print(repo,len(g),sum(bool(paths(t)) for t in g),flush=True)
    if a.list: return
    sel=[]; counts=collections.Counter(); evidence=[]
    while len(sel)<5:
        eligible=[r for r,g in groups.items() if g and (r not in counts or 5-len(sel)>3-len(counts))]
        if not eligible: raise SystemExit('insufficient verified coverage; no manifest written')
        repo=min(eligible,key=lambda r:(counts[r],r)); t=groups[repo].pop(0); ps=paths(t)
        if not ps: continue
        print('CHECK',t['instance_id'],flush=True)
        try:
            probe(t); files=extract_files_from_pro_container(t,ps); hits=[p for p,s in files.items() if s.strip()]
            if not hits: continue
            res=run_orig_ut_in_pro_container(t,{'nop':'','golden':t['patch']}); no,go=res['nop'],res['golden']; summary=[(x['returncode'],x['f2p_passed'],x['f2p_total'],x['p2p_passed'],x['p2p_total']) for x in [no,go]]; print('RESULT',summary,flush=True)
            if not(no['applied'] and no['returncode'] in (1,2) and no['f2p_passed']==0 and all(no['tests'][k] in ('FAIL','ERROR') for k in t['fail_to_pass']) and go['all_pass']): continue
        except (RuntimeError,OSError,ValueError,subprocess.SubprocessError) as exc:
            print('REJECT',type(exc).__name__,flush=True); continue
        sel.append(t); counts[repo]+=1; evidence.append([t['instance_id'],repo,len(t['requirements']),t['functional_hunk_count'],t['docker_image'],hits,summary]); print('VERIFIED',json.dumps(evidence[-1]),flush=True)
    assert len(counts)>=3
    DEST.write_text(json.dumps(dict(dataset='ScaleAI/SWE-bench_Pro',selected_at=str(datetime.date.today()),tasks=sel),ensure_ascii=False,indent=2)+'\n'); assert json.loads(DEST.read_text())['tasks']==sel
    for e in evidence: print('FINAL',json.dumps(e),flush=True)

if __name__=='__main__': main()
