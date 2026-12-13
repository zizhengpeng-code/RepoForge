"""Deterministic local Python panel. Work on exported blobs, never on the host index."""
import ast, difflib, hashlib, re, subprocess, tempfile
from pathlib import Path
from hunk_ablation import generate_single_hunk_reversions

def _walk_runtime(node):
    if isinstance(node,ast.If):
        t=node.test
        is_tc=(isinstance(t,ast.Name) and t.id=='TYPE_CHECKING') or (isinstance(t,ast.Attribute) and t.attr=='TYPE_CHECKING') or (isinstance(t,ast.UnaryOp) and isinstance(t.op,ast.Not) and ((isinstance(t.operand,ast.Name) and t.operand.id=='TYPE_CHECKING') or (isinstance(t.operand,ast.Attribute) and t.operand.attr=='TYPE_CHECKING')))
        if is_tc: return
    yield node
    for child in ast.iter_child_nodes(node): yield from _walk_runtime(child)

def sites(src):
    raw=src.encode(); offsets=[0]
    for ln in raw.splitlines(True): offsets.append(offsets[-1]+len(ln))
    ops={ast.Lt:'<=',ast.LtE:'<',ast.Gt:'>=',ast.GtE:'>',ast.Eq:'!=',ast.NotEq:'==',ast.Is:'is not',ast.IsNot:'is'}
    for n in _walk_runtime(ast.parse(src)):
        e=n; vals=[]
        if isinstance(n,(ast.If,ast.While,ast.IfExp)):
            e=n.test
            if e.lineno==e.end_lineno: vals=['not ('+ast.unparse(e)+')']
        elif isinstance(n,ast.Constant):
            if type(n.value) is bool: vals=[str(not n.value)]
            elif type(n.value) is int: vals=[str(n.value+i) for i in (-1,1)]
        elif isinstance(n,ast.Compare) and len(n.ops)==1 and type(n.ops[0]) in ops:
            vals=[f'(({ast.unparse(n.left)}) {ops[type(n.ops[0])]} ({ast.unparse(n.comparators[0])}))']
        elif isinstance(n,ast.BoolOp) and n.lineno==n.end_lineno:
            sep=' or ' if isinstance(n.op,ast.And) else ' and '; vals=['('+sep.join('('+ast.unparse(x)+')' for x in n.values)+')']
        elif isinstance(n,(ast.Assign,ast.AugAssign,ast.Return,ast.Raise)):
            a=offsets[n.lineno-1]+n.col_offset; b=offsets[n.end_lineno-1]+n.end_col_offset
            yield n.lineno,n.end_lineno,a,b,'pass',2 if isinstance(n,(ast.Return,ast.Raise)) else 1
            continue
        if vals and e.lineno==e.end_lineno:
            for v in vals: yield e.lineno,e.end_lineno,offsets[e.lineno-1]+e.col_offset,offsets[e.lineno-1]+e.end_col_offset,v,0

def build_panel(repo,base,golden,func_limit=20,reg_limit=8):
    if min(func_limit,reg_limit)<0: raise ValueError('negative budget')
    # Preserve the entire original patch (including non-Python edits). Append a one-line delta by composing the two diffs in an isolated index.
    import os
    with tempfile.TemporaryDirectory() as tmp:
        objects=subprocess.check_output(['git','rev-parse','--path-format=absolute','--git-path','objects'],cwd=repo,text=True).strip(); obj=Path(tmp)/'objects'; obj.mkdir()
        env=dict(os.environ,GIT_INDEX_FILE=tmp+'/idx',GIT_OBJECT_DIRECTORY=str(obj),GIT_ALTERNATE_OBJECT_DIRECTORIES=objects)
        def git(*a,data=None): return subprocess.run(['git',*a],cwd=repo,env=env,input=data,stdout=subprocess.PIPE,check=True).stdout
        git('read-tree',base); git('apply','--cached','--whitespace=nowarn','-',data=golden.encode()); dif=git('diff','--cached','--no-renames','--binary',base).decode(); chunks=re.split(r'(?m)(?=^diff --git )',dif); pools={'reg':[],'func':[]}; files={}
        for idx,chunk in enumerate(chunks):
            m=re.search(r'^\+\+\+ b/(.+\.py)$',chunk,re.M)
            if not m: continue
            path=m[1]; raw=git('show',':'+path); src=raw.decode(); changed=set(); anchors=set(); pos=0; active=False
            for l in chunk.splitlines():
                h=re.match(r'^@@ -\d+(?:,\d+)? \+(\d+)',l)
                if h: pos=int(h[1]); active=True
                elif active and l.startswith('+'): changed.add(pos); anchors.add(pos); pos+=1
                elif active and l.startswith('-'): anchors.add(pos)
                elif active and l.startswith(' '): pos+=1
            if not anchors: continue
            # Keep the existing patch for other files. Only rediff the mutated blob.
            old=git('show',base+':'+path).decode().splitlines(True) if 'new file mode ' not in chunk else []
            files[path]=(idx,raw,old)
            for line,end_line,a,b,v,stmt_kind in sites(src):
                on_changed=bool(changed.intersection(range(line,end_line+1)))
                if stmt_kind==1 and not on_changed: continue
                distance=min(abs(line-i) for i in anchors); ch='func' if on_changed else 'reg'; digest=hashlib.sha256(f'{path}:{a}:{b}:{v}'.encode()).hexdigest()
                prio=(1 if stmt_kind else 0,0) if ch=='func' else (distance,1 if stmt_kind else 0)
                pools[ch].append((prio,digest,path,line,a,b,v,distance))
        patches={}; meta={}
        # Tier 0 for func: deterministic single-hunk reversions so non-branching patches always have multi-hunk columns.
        hunk_count=0
        if func_limit:
            try: rev=generate_single_hunk_reversions(dif)
            except Exception: rev={}
            for rname,rdiff in sorted(rev.items()):
                if hunk_count>=func_limit or rdiff==dif: continue
                digest=hashlib.sha256(f'hunk:{rname}:{rdiff}'.encode()).hexdigest()
                key='func_hunk_'+digest[:11]; patches[key]=rdiff; meta[key]=dict(channel='func',kind='hunk_revert',hunk=rname,distance=0); hunk_count+=1
        for ch,cap in [('func',func_limit),('reg',reg_limit)]:
            count=hunk_count if ch=='func' else 0
            for _,digest,path,line,a,b,v,dist in sorted(pools[ch]):
                if count==cap: break
                idx,raw,old=files[path]; text=(raw[:a]+v.encode()+raw[b:]).decode()
                try: compile(text,path,'exec')
                except (ValueError,SyntaxError): continue
                # Re-diff only this file; preserve Git mode headers and other files verbatim.
                prefix=chunks[idx].split('--- ',1)[0]; prefix=re.sub(r'^index .*\n','',prefix,flags=re.M)
                oldname='/dev/null' if 'new file mode ' in prefix else 'a/'+path
                stream=list(difflib.unified_diff(old,text.splitlines(True),fromfile=oldname,tofile='b/'+path))
                delta=(prefix+''.join(l if l.endswith('\n') else l+'\n\\ No newline at end of file\n' for l in stream)) if stream else ''
                key=ch+'_'+digest[:16]; patches[key]=''.join(chunks[:idx]+[delta]+chunks[idx+1:]); meta[key]=dict(channel=ch,path=path,line=line,distance=dist,replacement=v); count+=1
        return patches,meta

def select_reg(rows,budget):
    sig={k:frozenset(i for i,v in enumerate(r) if v) for k,r in rows.items()}; kept=[]; covered=set(); seen=set()
    while len(kept)<budget:
        pool=sorted(k for k,s in sig.items() if s and s not in seen)
        if not pool: break
        def rank(k):
            s=sig[k]; overlap=max((len(s&r)/len(s|r) for r in seen),default=0); return len(s-covered),-overlap,-len(s)
        k=max(pool,key=rank); kept.append(k); seen.add(sig[k]); covered.update(sig[k])
    return kept
