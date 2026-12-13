"""Network-isolated pytest verifier; tests and reports stay inside the container."""
from __future__ import annotations
import json
import subprocess
import re
import uuid
from pathlib import Path


def ensure_pro_image(docker_image: str) -> str:
    if not re.fullmatch(r'[a-z0-9][a-zA-Z0-9_./:@-]*', docker_image):
        raise ValueError('invalid image reference')
    if subprocess.run(['docker','image','inspect',docker_image],capture_output=True).returncode:
        subprocess.run(['docker','pull',docker_image],check=True,timeout=1200,capture_output=True)
    return docker_image


def _call(task, payload, timeout):
    image = ensure_pro_image(task['docker_image'])
    name = 'comput-' + uuid.uuid4().hex
    cmd = ['docker','run','--rm','--name',name,'--network','none','--cap-drop','ALL','--security-opt','no-new-privileges','--workdir',task['repo_dir'],'--entrypoint',task['python_bin'],'-i',image,'-c',_RUNNER]
    try:
        p = subprocess.run(cmd,input=json.dumps(payload),text=True,capture_output=True,timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','rm','-f',name],capture_output=True)
        raise
    if p.returncode: raise RuntimeError('container runner failed: exit %s' % p.returncode)
    return json.loads(p.stdout)


def extract_files_from_pro_container(task: dict, rel_paths: list[str], max_chars_per_file: int = 18000) -> dict[str,str]:
    return _call(task,dict(mode='read',paths=rel_paths,limit=max_chars_per_file),90)


def run_batch_in_pro_container(task: dict, test_files: dict[str,str], patches: dict[str,str], per_run_timeout: int = 120) -> dict[str,dict[str,dict]]:
    return _call(task,dict(mode='batch',suites=test_files,patches=patches,timeout=per_run_timeout,cmd=task['test_cmd']),90+len(patches)*(30+len(test_files)*per_run_timeout))


def run_orig_ut_in_pro_container(task: dict, patches: dict[str,str], per_run_timeout: int = 180) -> dict[str,dict]:
    return _call(task,dict(mode='orig',patches=patches,test_patch=task['test_patch'],f=task['fail_to_pass'],p=task['pass_to_pass'],timeout=per_run_timeout,cmd=task['test_cmd']),90+len(patches)*(30+per_run_timeout))


_RUNNER = r'''
import json,os,sys,subprocess,tempfile,shlex,xml.etree.ElementTree as ET
from pathlib import Path
m=json.load(sys.stdin); root=Path.cwd().resolve(); out={}
if m['mode']=='read':
    for s in m['paths']:
        p=(root/s).resolve()
        if root in p.parents and p.is_file():
            with p.open(errors='replace') as fp: out[s]=fp.read(max(0,m['limit']))
    print(json.dumps(out)); sys.exit()
os.environ['PYTHONDONTWRITEBYTECODE']='1'; os.environ['PYTHONPATH']=str(root)+os.pathsep+os.environ.get('PYTHONPATH','')
def git(*args,**kw):
    return subprocess.run(['git','-c','safe.directory='+str(root)]+list(args),stdout=subprocess.PIPE,stderr=subprocess.PIPE,**kw)
def apply(diff):
    return not diff.strip() or git('apply','--whitespace=nowarn','-',input=(diff.rstrip('\n')+'\n').encode()).returncode==0
# Pytest's JUnit family legacy includes file; carry exact nodeid via user_properties
plugin="def pytest_collection_modifyitems(items):\n    for item in items: item.user_properties.append(('comput_nodeid', item.nodeid))\n"
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp); (d/'comput_ids.py').write_text(plugin); os.environ['PYTHONPATH']=tmp+os.pathsep+os.environ['PYTHONPATH']
    def run(args):
        xml=d/'results.xml'
        if xml.exists(): xml.unlink()
        cmd=shlex.split(m['cmd'])+['-p','comput_ids','-p','no:cacheprovider','-o','addopts=','--junitxml='+str(xml)]+args
        try: rc=subprocess.run(cmd,timeout=m['timeout'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode
        except subprocess.TimeoutExpired: rc=124
        tests={}
        if xml.exists():
            for tc in ET.parse(str(xml)).iter('testcase'):
                prop=tc.find("./properties/property[@name='comput_nodeid']")
                if prop is None: continue
                key=prop.get('value'); status=next((v for k,v in [('error','ERROR'),('failure','FAIL'),('skipped','SKIP')] if tc.find(k) is not None),'PASS')
                if key in tests: status='ERROR'
                tests[key]=status
        return rc,tests
    for name,diff in m['patches'].items():
        git('reset','--hard','HEAD',check=True); git('clean','-fd',check=True); ok=apply(diff)
        if m['mode']=='orig':
            ok=ok and apply(m['test_patch']); f=m['f']; p=m['p']; targets=list(dict.fromkeys(f+p))
            rc,res=run(targets) if ok and targets else (-1,{})
            tests={k:res.get(k,'ERROR') for k in targets}; fp=sum(tests[k]=='PASS' for k in f); pp=sum(tests[k]=='PASS' for k in p)
            out[name]=dict(applied=ok,returncode=rc,f2p_passed=fp,f2p_total=len(f),p2p_passed=pp,p2p_total=len(p),all_pass=bool(f and rc==0 and fp==len(f) and pp==len(p)),tests=tests)
        else:
            out[name]={}
            for i,(suite,code) in enumerate(m['suites'].items()):
                path=d/('test_suite_%d.py'%i); path.write_text(code); rc,res=run([str(path)]) if ok else (-1,{})
                tests={k.split('::',1)[-1]:v for k,v in res.items()}; out[name][suite]=dict(applied=ok,returncode=rc,tests=tests,tail='pytest exit %s'%rc)
print(json.dumps(out))
'''
