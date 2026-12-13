"""Textual source-hunk ablations, always relative to the original base tree."""
import ast
import random
import re
import textwrap
from pathlib import PurePosixPath

RANGE = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)')


def _kind(lines, side):
    relevant = [s for s in lines if s[0] in (' ', side)]
    changed = {i for i,s in enumerate(relevant) if s.startswith(side) and s[1:].strip() and not s[1:].lstrip().startswith('#')}
    if not changed:
        return 'trivia'
    # Recognize complete multiline strings/imports, including unchanged delimiters.
    kinds = set()
    for i,s in enumerate(relevant):
        first = s[1:].lstrip()
        is_import = first.startswith(('from ', 'import '))
        if not is_import and not re.match(r'''(?i)^[ru]*(?:"|')''', first):
            continue
        for j in range(i, len(relevant)):
            src = ''.join(x[1:] for x in relevant[i:j+1])
            try:
                body = ast.parse(textwrap.dedent(src).lstrip()).body
            except (SyntaxError, ValueError):
                if j == i and not (first.rstrip().endswith(('(', '\\')) or '\"\"\"' in first or "'''" in first):
                    break
                continue
            if body and all(isinstance(n, (ast.Import, ast.ImportFrom)) if is_import else isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value,str) for n in body):
                hit = changed.intersection(range(i,j+1))
                if hit and is_import:
                    kinds.add('import')
                changed -= hit
            break
    return 'code' if changed else ('import' if kinds else 'trivia')


def parse_unified_diff_hunks(diff_text: str) -> list[dict]:
    lines = diff_text.split('\n'); lines = [s+'\n' for s in lines[:-1]] + ([lines[-1]+'\n'] if lines[-1] else [])
    files, pending, f, i = [], [], None, 0
    while i < len(lines):
        s = lines[i]; i += 1
        if s.startswith('diff --git '):
            pending = [s]; f = None
        elif s.startswith('--- ') and i < len(lines) and lines[i].startswith('+++ '):
            target = lines[i]; i += 1
            def path(header):
                return header[4:].rstrip('\n').split('\t')[0].strip('"')
            a,b = path(s),path(target)
            name = re.sub(r'^[ab]/','', a if b == '/dev/null' else b)
            f = dict(file=name, preamble=pending+[s,target], hunks=[]); files.append(f); pending=[]
        elif s.startswith('@@ '):
            m = RANGE.match(s)
            if f is None or not m: raise ValueError('invalid hunk header')
            old,oc,new,nc = [int(v) if v is not None else 1 for v in m.groups()[:4]]
            left,right,body = oc,nc,[]
            while left or right:
                if i >= len(lines) or lines[i][0] not in ' +-\\': raise ValueError('short hunk')
                line=lines[i]; i+=1; body.append(line)
                left -= line[0] in ' -'; right -= line[0] in ' +'
                if min(left,right)<0: raise ValueError('bad hunk counts')
            if i<len(lines) and lines[i].startswith('\\ No newline'): body.append(lines[i]); i+=1
            p=PurePosixPath(f['file']); source=p.suffix=='.py' and not (set(p.parts)&{'tests','test','testing'} or p.name.startswith('test_') or p.name.endswith('_test.py') or p.name in ('tests.py','conftest.py'))
            kinds={_kind(body,k) for k in '+-'} if source else set()
            f['hunks'].append(dict(id=f'f{len(files)}h{len(f["hunks"])+1}', file=str(p),header=s,lines=body,old=old,old_count=oc,new_count=nc,suffix=m[5],is_functional='code' in kinds,is_import_only='import' in kinds and 'code' not in kinds))
        elif pending: pending.append(s)
    return files


def build_subset_patch(parsed_files: list[dict], keep_hunk_ids: set[str]) -> str:
    out=[]
    for f in parsed_files:
        hs=f['hunks']; active=any(h['is_functional'] and h['id'] in keep_hunk_ids for h in hs)
        chosen=[h for h in hs if h['id'] in keep_hunk_ids or active and h['is_import_only']]
        if not chosen: continue
        out.extend(s for s in f['preamble'] if not s.startswith('index ') or len(chosen)==len(hs))
        delta=0
        for h in chosen:
            old,oc,nc=h['old'],h['old_count'],h['new_count']; new=old+delta+(oc==0)-(nc==0)
            out.append(f"@@ -{old},{oc} +{new},{nc} @@{h['suffix']}\n"); out.extend(h['lines']); delta+=nc-oc
    return ''.join(out)


def generate_single_hunk_reversions(diff_text: str) -> dict[str,str]:
    fs=parse_unified_diff_hunks(diff_text); all_ids={h['id'] for f in fs for h in f['hunks']}
    return {'revert_'+h['id']:build_subset_patch(fs,all_ids-{h['id']}) for f in fs for h in f['hunks'] if h['is_functional']}


def generate_hunk_ladder_patches(diff_text: str,seed: int=42) -> list[dict]:
    fs=parse_unified_diff_hunks(diff_text); ids=[h['id'] for f in fs for h in f['hunks'] if h['is_functional']]; n=len(ids); rng=random.Random(seed)
    def row(name,progress,kept,patch): return dict(name=name,progress=progress,kept_hunks=sorted(kept),total_hunks=n,patch=patch)
    out=[row('nop',0,[],'')]
    for k in sorted({max(1,min(n-1,int(n*r+0.5))) for r in (.25,.5,.75)}):
        if k>=n: continue
        a=set(rng.sample(ids,k)); b=(a-{rng.choice(sorted(a))})|{rng.choice(sorted(set(ids)-a))}
        for j,subset in enumerate([a,b],1): out.append(row(f'keep_{k}_{j}',k/n,subset,build_subset_patch(fs,subset)))
    return out+[row('golden',1,ids,diff_text)]
