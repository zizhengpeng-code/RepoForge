"""Offline smoke tests; reconstruct only the preimage lines observable in each diff."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from hunk_ablation import (parse_unified_diff_hunks as parse,generate_single_hunk_reversions as reversions, generate_hunk_ladder_patches as ladder, build_subset_patch)
from structured_comp_ut import select_orthogonal_comp_ut

class Core(unittest.TestCase):
    def test_real(self):
        count=0
        with (Path(__file__).resolve().parents[1]/'data/swebench_verified.jsonl').open() as data:
            for line in data:
                task=json.loads(line); diff=task['patch']; fs=parse(diff); ids=[h['id'] for f in fs for h in f['hunks'] if h['is_functional']]
                if len(ids)<4: continue
                with tempfile.TemporaryDirectory() as d:
                    for f in fs:
                        if f['preamble'][-2].startswith('--- /dev/null'): continue
                        path=Path(d)/f['file']; self.assertTrue(path.resolve().is_relative_to(Path(d).resolve())); path.parent.mkdir(parents=True,exist_ok=True); base=[]
                        for h in f['hunks']:
                            start=h['old']-bool(h['old_count']); base.extend(['# omitted base line\n']*(start-len(base)))
                            for i,s in enumerate(h['lines']):
                                if s[0] in ' -': base.append(s[1:].removesuffix('\n') if h['lines'][i+1:i+2] and h['lines'][i+1].startswith('\\') else s[1:])
                        path.write_bytes(''.join(base).encode())
                    rev=reversions(diff); self.assertEqual(set(rev),{'revert_'+t for t in ids}); steps=ladder(diff); self.assertEqual(steps,ladder(diff)); self.assertEqual(steps[-1]['patch'],diff)
                    for patch in list(rev.values())+[r['patch'] for r in steps if r['patch']]:
                        p=subprocess.run(['git','apply','--check','--whitespace=nowarn','-'],cwd=d,input=patch.encode(),capture_output=True); self.assertEqual(p.returncode,0,(task['instance_id'],p.stderr))
                print(task['instance_id'],len(ids),'hunks;',len(rev)+len(steps)-1,'git apply checks'); count+=1
                if count==5: break
        self.assertEqual(count,5)

    def test_import(self):
        f=parse('--- a/a.py\n+++ b/a.py\n@@ -1 +1,2 @@\n import os\n+import sys\n@@ -10 +11 @@\n-old()\n+new()\n@@ -20 +21 @@\n-# old\n+# new\n'); i,h,c=f[0]['hunks']; self.assertTrue(i['is_import_only']); self.assertTrue(h['is_functional']); self.assertFalse(c['is_functional']); self.assertIn('import sys',build_subset_patch(f,{h['id']})); self.assertNotIn('# new',build_subset_patch(f,{h['id']}))

    def test_selector(self):
        sets={f's{i}':{i} for i in range(6)}; sets['duplicate']={0}; sets.update({f'p{i}':{i,(i+1)%6} for i in range(6)})
        mat={t:[int(i in s) for i in range(6)] for t,s in sets.items()}; strata={t:'pair' if len(s)>1 else 'single' for t,s in sets.items()}; strata.update(r='reg',q='reg'); chosen,tr=select_orthogonal_comp_ut(mat,strata,10); self.assertEqual(len(set(chosen)),10); self.assertEqual(tr['k_reg'],1); self.assertEqual(sum(strata[t]=='single' for t in chosen),6); self.assertEqual(sum(strata[t]=='pair' for t in chosen),3); self.assertEqual(tr['coverage'],[2]*6); self.assertEqual(len({tuple(mat[t]) for t in chosen if t in mat}),9)

if __name__=='__main__': unittest.main(verbosity=2)
