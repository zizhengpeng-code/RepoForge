"""Offline contract checks; no API key, inference, or Docker required."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from build_eval_panel import edits_to_diff, plans
from eval_gate1_v2 import metrics, report, VERIFIERS
from structured_comp_ut import run_task, COUNTS


def row(cat,r,score,**kw): return dict(category=cat,r=r,score=score,**kw)

def ladder(scores): return [row(c,r,s) for c,r,s in zip(('nop','partial','golden'),(0,.5,1),scores)]

class Metrics(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(metrics(ladder([0,0,0])),dict(spearman_rho=0.,pairwise_pref_acc=0.,zero_signal_collapse_rate=1.,partial_shortcut_interception=1.,regression_interception=None,valid_alt_fnr=None))

    def test_monotone(self):
        m=metrics(ladder([0,.5,1])+[row('shortcut',.25,1),row('regression',1,0,verified_regression=True),row('regression',1,1,verified_regression=False),row('valid_alt',1,1,verified_valid=True),row('valid_alt',1,0,verified_valid=False)])
        self.assertEqual(m,dict(spearman_rho=1.,pairwise_pref_acc=1.,zero_signal_collapse_rate=0.,partial_shortcut_interception=.5,regression_interception=1.,valid_alt_fnr=0.))

    def test_ties_and_margin(self):
        m=metrics(ladder([0,1,1])); self.assertAlmostEqual(m['spearman_rho'],3**.5/2); self.assertEqual(m['pairwise_pref_acc'],2/3)
        self.assertEqual(metrics([row('partial',.2,0),row('partial',.3,1)])['pairwise_pref_acc'],0.)

    def test_empty_and_constant_progress(self):
        m=metrics([]); self.assertEqual(list(m.values()),[0.,0.,None,None,None,None]); self.assertEqual(metrics([row('partial',.5,0),row('partial',.5,1)])['spearman_rho'],0.)

    def test_gate(self):
        m=metrics(ladder([0,.5,1])+[row('valid_alt',1,1,verified_valid=True)]); scores={v:m.copy() for v in VERIFIERS}; scores['Naive-LLM-UT'].update(pairwise_pref_acc=.92,partial_shortcut_interception=.8)
        panel=dict(rows=[],metrics=scores); tasks={str(i):dict(k=2,panel1=panel,panel2=panel) for i in range(5)}
        self.assertEqual(report(tasks)[0]['verdict'],'Go'); scores[VERIFIERS[-1]]['valid_alt_fnr']=None; self.assertEqual(report(tasks)[0]['verdict'],'No-Go')

    def test_plan(self):
        slots=list(plans(list('abcdefg'))); self.assertEqual(slots,list(plans(list('abcdefg')))); self.assertEqual(len(slots),10); self.assertEqual(len({tuple(x['target_ids']) for x in slots[:6]}),6)
        for x in slots[:6]: self.assertEqual(x['r'],len(x['target_ids'])/7)

    def test_git(self):
        base={'unit.py':'first\nlast','pkg/other.py':'old\n'}; edits=[dict(file='unit.py',old='last',new='changed'),dict(file='pkg/other.py',old='old',new='new')]; diff=edits_to_diff(base,edits)
        with tempfile.TemporaryDirectory() as d:
            for k,v in base.items(): p=Path(d)/k; p.parent.mkdir(exist_ok=True); p.write_text(v)
            for flags in (['--check'],[]): subprocess.run(['git','apply',*flags,'-'],cwd=d,input=diff,text=True,check=True)
            self.assertEqual((Path(d)/'unit.py').read_text(),'first\nchanged'); self.assertEqual((Path(d)/'pkg/other.py').read_text(),'new\n')
        with self.assertRaises(ValueError): edits_to_diff(base,[dict(file='unit.py',old='absent',new='new')])

    def test_cached_reversion_collection_error(self):
        task=dict.fromkeys(('instance_id','docker_image','repo_dir','python_bin','test_cmd','repo','problem_statement','test_patch','interface'),''); task.update(requirements_raw='pkg/one.py',requirements=['pkg/two.py'],patch='--- a/secret.py\n+++ b/secret.py\n@@ -1 +1 @@\n-a()\n+b()\n'); reads=[]
        def extract(runtime,paths,**kw): reads.extend(paths); return {}
        def batch(runtime,suites,patches):
            import ast
            return {p:{g:dict(applied=True,returncode=2 if p.startswith('revert') else 0,tests={} if p.startswith('revert') else {f.name:'PASS' if p=='golden' or '_reg_' in f.name else 'FAIL' for f in ast.parse(code).body}) for g,code in suites.items()} for p in patches}
        with tempfile.TemporaryDirectory() as d, patch('synthesize_uts.call_llm',side_effect=AssertionError),patch('pro_docker_verifier.extract_files_from_pro_container',extract),patch('pro_docker_verifier.run_batch_in_pro_container',batch):
            out=Path(d)
            for g in COUNTS: (out/f'raw_{g}.py').write_text('def test_example():\n    assert True\n')
            self.assertEqual(run_task(task,out,1,{},True),1); self.assertEqual(set(reads),{'pkg/one.py','pkg/two.py'}); self.assertEqual(list(json.loads((out/'sensitivity_matrix.json').read_text())['rows'].values()),[[1],[1]])

if __name__=='__main__': unittest.main(verbosity=2)
