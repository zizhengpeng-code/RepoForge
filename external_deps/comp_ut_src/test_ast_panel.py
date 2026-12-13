import subprocess,tempfile,unittest
from pathlib import Path
from ast_mutation import build_panel,select_reg
import structured_ast_ut

class PanelTests(unittest.TestCase):
    def test_reg(self):
        self.assertEqual(select_reg({'a':[1,0],'b':[1,0],'c':[0,1],'d':[0,0]},4),['a','c'])
    def test_patches(self):
        with tempfile.TemporaryDirectory() as tmp:
            def git(*a): return subprocess.check_output(['git',*a],cwd=tmp)
            git('init','-q'); p=Path(tmp)/'demo.py'; old='def f(x):\n    if x < 0: return False\n    return 1\n'; p.write_text(old); git('add','demo.py'); git('-c','user.name=Test','-c','user.email=test@invalid','commit','-qm','base'); p.write_text(old.replace('return 1','return 2')); gold=git('diff').decode(); p.write_text(old)
            patches,meta=build_panel(tmp,'HEAD',gold); self.assertEqual({m['channel'] for m in meta.values()},{'reg','func'}); self.assertEqual((patches,meta),build_panel(tmp,'HEAD',gold)); self.assertEqual(git('status','--porcelain'),b''); self.assertEqual(p.read_text(),old)
            for key,diff in patches.items():
                if diff: subprocess.run(['git','apply','--check','-'],cwd=tmp,input=diff.encode(),check=True)
                if 'line' in meta[key]: self.assertEqual(meta[key]['channel']=='func',meta[key]['line']==3)

    def test_non_branching_patch_gets_multiple_func_mutants(self):
        with tempfile.TemporaryDirectory() as tmp:
            def git(*a): return subprocess.check_output(['git',*a],cwd=tmp)
            git('init','-q'); p=Path(tmp)/'nb.py'
            old='def f(d):\n    if d:\n        x = d.copy()\n    out = {}\n    return out\n'
            p.write_text(old); git('add','nb.py'); git('-c','user.name=Test','-c','user.email=test@invalid','commit','-qm','base')
            p.write_text('def f(d):\n    if d:\n        x = d.copy()\n    out = {k: v for k, v in d.items()}\n    return out\n')
            gold=git('diff').decode(); p.write_text(old)
            patches,meta=build_panel(tmp,'HEAD',gold,func_limit=10,reg_limit=4)
            func_keys=[k for k,m in meta.items() if m['channel']=='func']
            self.assertGreaterEqual(len(func_keys), 2, func_keys)
            for k in func_keys:
                if patches[k]: subprocess.run(['git','apply','--check','-'],cwd=tmp,input=patches[k].encode(),check=True)

    def test_context_whitelist_and_zero_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            def git(*a): return subprocess.check_output(['git',*a],cwd=tmp)
            git('init','-q'); (Path(tmp)/'pkg.py').write_text('def foo(): return 1\n'); (Path(tmp)/'test_pkg.py').write_text('def test_x(): pass\n')
            git('add','.'); git('-c','user.name=Test','-c','user.email=test@invalid','commit','-qm','base')
            task={'problem_statement':'fix pkg.py','patch':'SECRET_GOLD','test_patch':'SECRET_TEST','public_context_paths':['pkg.py']}
            pub,blobs=structured_ast_ut.context(task,tmp,'HEAD')
            self.assertNotIn('patch',pub); self.assertNotIn('test_patch',pub); self.assertEqual(list(blobs),['pkg.py'])
            with self.assertRaises(ValueError):
                structured_ast_ut.context({**task,'public_context_paths':['test_pkg.py']},tmp,'HEAD')

    def test_parse_group_multiline_and_isolation(self):
        raw = (
            'def test_multiline():\n'
            '    s = """line1\n'
            'line2_at_col0"""\n'
            '    assert "line2" in s\n\n'
            'def test_broken():\n'
            '    assert (\n\n'
            'def test_ok_after_broken():\n'
            '    assert 1 + 1 == 2\n'
        )
        audit={}
        parsed=structured_ast_ut.parse_group(raw,'single',audit)
        self.assertEqual(sorted(parsed),['test_single_001','test_single_003'])
        self.assertIn('SyntaxError',audit['test_single_002']['reason'])

    def test_reg_prefers_nearby_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            def git(*a): return subprocess.check_output(['git',*a],cwd=tmp)
            git('init','-q'); p=Path(tmp)/'big.py'
            near='def near(x):\n    if x > 0:\n        return 1\n    return 2\n'
            pad='\n'.join(f'def pad_{i}(): return {i}' for i in range(80))+'\n'
            old=near+pad; p.write_text(old); git('add','big.py'); git('-c','user.name=Test','-c','user.email=test@invalid','commit','-qm','base')
            p.write_text(old.replace('return 2','return 3')); gold=git('diff').decode(); p.write_text(old)
            _,meta=build_panel(tmp,'HEAD',gold,func_limit=4,reg_limit=2)
            reg_dists=[m['distance'] for m in meta.values() if m['channel']=='reg']
            self.assertTrue(reg_dists and all(d<=40 for d in reg_dists), reg_dists)

    def test_single_source_mode_forbids_dual_spec_and_excerpts_large_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            def git(*a): return subprocess.check_output(['git',*a],cwd=tmp)
            git('init','-q')
            big='class Big:\n'+''.join(f'    def pad_{i}(self):\n        return {i}\n' for i in range(400))+'    def target_method(self, x):\n        return x + 1\n'
            (Path(tmp)/'big.py').write_text(big)
            instr=Path(tmp)/'instruction.md'; instr.write_text('Fix target_method so it handles multiple inputs.')
            repro=Path(tmp)/'repro.py'; repro.write_text('from big import Big\nassert Big().target_method(1) == 2\n')
            git('add','big.py'); git('-c','user.name=Test','-c','user.email=test@invalid','commit','-qm','base')
            task={'instruction_file':str(instr),'reproduce_file':str(repro),'public_context_paths':['big.py'],'patch':'SECRET'}
            pub,blobs=structured_ast_ut.context(task,tmp,'HEAD',max_chars=5000)
            self.assertEqual(set(pub),{'instruction','reproduce_script'})
            self.assertIn('def target_method',blobs['big.py'])
            self.assertLessEqual(len(blobs['big.py']),5200)
            with self.assertRaises(ValueError):
                structured_ast_ut.context({**task,'requirements':['R1: hidden']},tmp,'HEAD')
            with self.assertRaises(ValueError):
                structured_ast_ut.context({**task,'problem_statement':'separate'},tmp,'HEAD')

    def test_skips_type_checking_and_prioritizes_nearest_reg(self):
        with tempfile.TemporaryDirectory() as tmp:
            def git(*a): return subprocess.check_output(['git',*a],cwd=tmp)
            git('init','-q'); p=Path(tmp)/'typed.py'
            old=(
                'from typing import TYPE_CHECKING\n'
                'def f(x):\n'
                '    if TYPE_CHECKING:\n'
                '        y = 1\n'
                '    if x == 0:\n'
                '        return 10\n'
                '    return x + 1\n'
            )
            p.write_text(old); git('add','typed.py'); git('-c','user.name=Test','-c','user.email=test@invalid','commit','-qm','base')
            p.write_text(old.replace('return x + 1','return x + 2'))
            gold=git('diff').decode(); p.write_text(old)
            _,meta=build_panel(tmp,'HEAD',gold,func_limit=4,reg_limit=4)
            reg_reps=[m['replacement'] for m in meta.values() if m['channel']=='reg']
            self.assertFalse(any('TYPE_CHECKING' in r for r in reg_reps), reg_reps)
            self.assertTrue(any(m['distance']<=2 for m in meta.values() if m['channel']=='reg'), meta)

if __name__=='__main__': unittest.main()
