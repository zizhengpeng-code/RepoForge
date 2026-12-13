"""Local-image-only adapter for the isolated pytest protocol (also returns short per-test error messages)."""
import json, re, shlex, subprocess, uuid
from pathlib import Path

_BOOT = r'''
import sys,os,io,json,subprocess,tempfile,shlex,xml.etree.ElementTree as ET
from pathlib import Path
m=json.load(sys.stdin); base=m.pop('base'); source=m.pop('source'); root=Path('/tmp/workrepo'); root.mkdir(); os.chdir(root)
def cmd(*args,**kw): return subprocess.run(args,check=True,stderr=subprocess.PIPE,**kw)
with tempfile.TemporaryFile() as f:
    cmd('git','-c','safe.directory='+source,'-C',source,'archive',base,stdout=f); f.seek(0); cmd('tar','-xf','-',stdin=f)
cmd('git','init','-q'); cmd('git','add','-f','.'); cmd('git','-c','user.name=Verifier','-c','user.email=test@localhost','commit','--allow-empty','-qm','baseline')
os.environ['PYTHONDONTWRITEBYTECODE']='1'; os.environ['PYTHONPATH']=os.pathsep.join(str(p) for p in (root/'src',root/'lib',root) if p.exists())
def git(*args,**kw):
    return subprocess.run(['git','-c','safe.directory='+str(root)]+list(args),stdout=subprocess.PIPE,stderr=subprocess.PIPE,**kw)
def apply(diff):
    return not diff.strip() or git('apply','--whitespace=nowarn','-',input=(diff.rstrip('\n')+'\n').encode()).returncode==0
plugin="def pytest_collection_modifyitems(items):\n    for item in items: item.user_properties.append(('comput_nodeid', item.nodeid))\n"
out={}
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp); (d/'comput_ids.py').write_text(plugin); os.environ['PYTHONPATH']=tmp+os.pathsep+os.environ['PYTHONPATH']
    def run(args):
        xml=d/'results.xml'
        if xml.exists(): xml.unlink()
        c=shlex.split(m['cmd'])+['-p','comput_ids','-p','no:cacheprovider','-o','addopts=','--junitxml='+str(xml)]+args
        try: rc=subprocess.run(c,timeout=m['timeout'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode
        except subprocess.TimeoutExpired: rc=124
        tests={}; errs={}
        if xml.exists():
            for tc in ET.parse(str(xml)).iter('testcase'):
                prop=tc.find("./properties/property[@name='comput_nodeid']")
                if prop is None: continue
                key=prop.get('value'); status='PASS'; msg=''
                for k,v in [('error','ERROR'),('failure','FAIL'),('skipped','SKIP')]:
                    el=tc.find(k)
                    if el is not None:
                        status=v; msg=(el.get('message') or (el.text or '')).strip().splitlines()[0][:240] if (el.get('message') or el.text) else ''; break
                if key in tests: status='ERROR'
                tests[key]=status
                if msg: errs[key]=msg
        return rc,tests,errs
    for name,diff in m['patches'].items():
        git('reset','--hard','HEAD',check=True); git('clean','-fd',check=True); ok=apply(diff); out[name]={}
        for i,(suite,code) in enumerate(m['suites'].items()):
            path=d/('test_suite_%d.py'%i); path.write_text(code); rc,res,ers=run([str(path)]) if ok else (-1,{},{})
            tests={k.split('::',1)[-1]:v for k,v in res.items()}; errors={k.split('::',1)[-1]:v for k,v in ers.items()}
            out[name][suite]=dict(applied=ok,returncode=rc,tests=tests,errors=errors,tail='pytest exit %s'%rc)
print(json.dumps(out))
'''

def batch(task,suites,patches,per_run_timeout=120):
    img=task['docker_image']; base=task['base']; extra=task.get('pytest_args',[])
    if not re.fullmatch('[a-z0-9][a-zA-Z0-9_./:@-]*',img) or not re.fullmatch('[0-9a-fA-F]{7,40}',base): raise ValueError('invalid image or base')
    if not isinstance(extra,list) or not all(isinstance(s,str) for s in extra): raise ValueError('pytest_args must be a list of strings')
    host=task.get('host_repo'); src='/host_repo' if host else task['repo_dir']; name='ast-ut-'+uuid.uuid4().hex
    args=['docker','run','--pull=never','--rm','-i','--name',name,'--network','none','--cap-drop','ALL','--security-opt','no-new-privileges','--workdir','/tmp','--entrypoint',task['python_bin']]
    if host: args+=['-v',str(Path(host).resolve(strict=True))+':/host_repo:ro']
    args += [img,'-c',_BOOT]; payload=dict(source=src,base=base,mode='batch',timeout=per_run_timeout,suites=suites,patches=patches,cmd=shlex.join(shlex.split(task.get('test_cmd') or shlex.join([task['python_bin'],'-m','pytest']))+extra))
    try: proc=subprocess.run(args,input=json.dumps(payload),capture_output=True,text=True,timeout=120+len(patches)*(30+len(suites)*per_run_timeout))
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','rm','-f',name],capture_output=True); raise
    if proc.returncode: raise RuntimeError(f'container exited {proc.returncode}: '+proc.stderr[-1400:])
    return json.loads(proc.stdout)
