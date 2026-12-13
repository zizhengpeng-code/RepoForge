"""Score independent and hunk panels separately; missing evidence never earns a Go."""
import argparse
import ast
import json
from math import sqrt
from statistics import mean
from pathlib import Path
from hunk_ablation import generate_hunk_ladder_patches
from pro_docker_verifier import run_orig_ut_in_pro_container, run_batch_in_pro_container
from build_eval_panel import ROOT, save

SUITES={'naive':'Naive-LLM-UT','prompt_comp':'Prompt-Comp-UT','structured_comp':'Structured Comp-UT'}
VERIFIERS=['Orig-UT',*SUITES.values()]


def ranks(xs):
    ordered=sorted(xs)
    return [ordered.index(x)+(ordered.count(x)-1)/2 for x in xs]


def rho(xs,ys):
    if len(set(xs))<2 or len(set(ys))<2: return 0.0
    a,b=ranks(xs),ranks(ys); m,n=mean(a),mean(b)
    return sum((x-m)*(y-n) for x,y in zip(a,b))/sqrt(sum((x-m)**2 for x in a)*sum((y-n)**2 for y in b))


def metrics(rows):
    rank=[x for x in rows if x['category'] in ('nop','partial','golden') or (x['category']=='valid_alt' and x.get('verified_valid') is True)]
    pairs=[a['score']>b['score'] for a in rank for b in rank if a['r']>b['r']+.1]
    def rate(sample,cond): return mean(cond(x) for x in sample) if sample else None
    caught=lambda x:x['score']<1
    return dict(spearman_rho=rho([x['r'] for x in rank],[x['score'] for x in rank]),pairwise_pref_acc=mean(pairs) if pairs else 0.,zero_signal_collapse_rate=rate([x for x in rows if 0<x['r']<1],lambda x:x['score']==0),partial_shortcut_interception=rate([x for x in rows if x['category'] in ('partial','shortcut')],caught),regression_interception=rate([x for x in rows if x['category']=='regression' and x.get('verified_regression') is True],caught),valid_alt_fnr=rate([x for x in rows if x['category']=='valid_alt' and x.get('verified_valid') is True],caught))


def evaluate(task,rows,suites,names):
    patches={x['name']:x['patch'] for x in rows}
    if len(rows)!=len(patches): raise ValueError('duplicate patch name')
    orig=run_orig_ut_in_pro_container(task,patches); batch=run_batch_in_pro_container(task,suites,patches)
    def checked(res,key):
        if not res['applied'] or res['returncode'] not in (0,1,2): raise RuntimeError('unscorable run: '+key)
        return res
    details=[]
    for x in rows:
        key=x['name']; o=checked(orig[key],key); scores={'Orig-UT':(o['f2p_passed']+o['p2p_passed'])/(o['f2p_total']+o['p2p_total'])}
        row={k:v for k,v in x.items() if k not in ('patch','instruction','orig')}
        if x['category']=='valid_alt': row['verified_valid']=o['all_pass'] is True
        if x['category']=='regression': row['verified_regression']=any(o['tests'].get(t)=='FAIL' for t in task['pass_to_pass'])
        for suite,expected in names.items():
            result=checked(batch[key][suite],key+'/'+suite); tests=result['tests']; scores[SUITES[suite]]=sum(tests.get(t)=='PASS' for t in expected)/len(expected)
        details.append(dict(**row,scores=scores))
    return dict(rows=details,metrics={v:metrics([dict(x,score=x['scores'][v]) for x in details]) for v in VERIFIERS})


def eval_task(task,folder):
    panel=json.loads((folder/'eval_panel.json').read_text()); tid=task['instance_id']
    if not panel.get('complete') or panel['instance_id']!=tid: raise ValueError('unfinished or mismatched panel: '+tid)
    suites={s:(folder/(s+'_matched.py')).read_text() for s in SUITES}; names={s:[n.name for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_')] for s,src in suites.items()}
    counts={len(v) for v in names.values()}; k=counts.pop()
    if counts or not k or any(len(set(v))!=k for v in names.values()): raise ValueError('invalid matched suites')
    ladder=[dict(x,r=x['progress'],category=x['name'] if x['name'] in ('nop','golden') else 'partial') for x in generate_hunk_ladder_patches(task['patch'])]
    return dict(k=k,panel1=evaluate(task,[ladder[0],*panel['patches'],ladder[-1]],suites,names),panel2=evaluate(task,ladder,suites,names))


def report(tasks):
    if not tasks: raise ValueError('empty task selection')
    keys=list(metrics([])); lines=['# Gate 1-v2','', 'Strict pairwise wins; equal scores are not wins. Rates without eligible patches are NA. Means weight available tasks equally.']; summary={}
    def table(title,values):
        lines.extend(['','### '+title,'','|Verifier|'+'|'.join(keys)+'|','|---|'+'---:|'*len(keys)])
        for v,row in values.items(): lines.append('|'+v+'|'+'|'.join('NA' if row[k] is None else f'{row[k]:.3f}' for k in keys)+'|')
    for panel in ('panel1','panel2'):
        lines+=['','## '+panel]; avg={}; support={}
        for v in VERIFIERS:
            samples={k:[t[panel]['metrics'][v][k] for t in tasks.values() if t[panel]['metrics'][v][k] is not None] for k in keys}; avg[v]={k:mean(z) if z else None for k,z in samples.items()}; support[v]={k:len(z) for k,z in samples.items()}
        summary[panel]=dict(means=avg,task_counts=support); table('Macro means',avg)
        for tid,t in tasks.items():
            table(f'{tid} (K={t["k"]})',t[panel]['metrics'])
            for x in t[panel]['rows']:
                if x['category']=='regression': lines.append(f"\nRegression {x['name']} (verified={x['verified_regression']}): "+', '.join(f'{v}={s:.3f}' for v,s in x['scores'].items()))
    main=summary['panel1']; ours=main['means'][VERIFIERS[-1]]; baseline=main['means'][VERIFIERS[1]]; n=main['task_counts'][VERIFIERS[-1]]
    gain=lambda k: ours[k]-baseline[k]
    go=(len(tasks)==5 and n['valid_alt_fnr']==5 and ours['valid_alt_fnr']<=.05 and any(gain(k)>=.08-1e-12 for k in ('pairwise_pref_acc','spearman_rho')) and any(n[k]==5 and gain(k)>1e-12 for k in ('regression_interception','partial_shortcut_interception')))
    verdict='Go' if go else 'No-Go'; lines+=['','## '+verdict,'Panel 1 only: five tasks; rank or concordance gain ≥0.08; strictly positive interception gain on a metric observed in all five tasks; verified alternative FNR ≤0.05 with evidence on all five tasks.']
    return dict(tasks=tasks,summary=summary,verdict=verdict),'\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--task-file',type=Path,default=ROOT/'data/gate1_v2_5tasks.json'); p.add_argument('--tasks',nargs='+'); p.add_argument('--output-dir',type=Path,default=ROOT/'runs/gate1_v2'); p.add_argument('--results-dir',type=Path,default=ROOT/'results'); a=p.parse_args(); tasks={t['instance_id']:t for t in json.loads(a.task_file.read_text())['tasks']}
    summary,md=report({tid:eval_task(tasks[tid],a.output_dir/tid) for tid in a.tasks or tasks}); a.results_dir.mkdir(parents=True,exist_ok=True); save(a.results_dir/'gate1_v2_summary.json',summary); (a.results_dir/'gate1_v2_verdict.md').write_text(md)

if __name__=='__main__': main()
