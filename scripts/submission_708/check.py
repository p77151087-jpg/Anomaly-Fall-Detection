"""Verify the final artifact without relying on paths from the student's training environment."""
from .package import OLD,HTML
from .base import *
from .notebook import execute
from .score import load_results,replay,measures
import ast,nbformat as nb,os,sys,zipfile,re,subprocess,tempfile
from pathlib import PurePosixPath

def checktree(root):
    manifest=(root/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
    for entry in manifest:
        expected,name=entry.split('  ',1)
        check(root/name,expected)
    return len(manifest)

def unpack(p,target,root):
    with zipfile.ZipFile(p) as z:
        assert not z.testzip()
        names=z.namelist()
        assert len(names)==len(set(n.lower() for n in names))
        for n in names:
            assert n.startswith(root+'/') and '..' not in PurePosixPath(n).parts and '\\' not in n and ':' not in n
            assert not n.lower().endswith(('.pkl','.pyc','.dll','.exe','.bat','.pth','.env'))
            if n.lower().endswith(('.json','.yaml','.txt','.md','.ipynb','.html','.py','.csv','.js','.srt')):
                s=z.read(n).decode('utf-8-sig')
                assert not re.search(r"(?i)(?:[a-z]:[\\/]+users|/users/huayi|@gmail\.com|youtu.be|private key-----|token=[a-zA-Z0-9]{16})",s),n
            if n.endswith('.py'):ast.parse(s)
        z.extractall(target)
    assert checktree(target/root)==len(names)-1
    return len(names)
def packaged_python(folder,args):
    env={k:v for k,v in os.environ.items() if k.upper() not in ('PYTHONPATH','PYTHONHOME')}
    job=subprocess.run([sys.executable,'-I','-B','-X','utf8',*args],cwd=folder,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if job.returncode:raise RuntimeError(job.stderr.decode('utf8',errors='replace'))
    return job.stdout.decode('utf-8').replace('\r','')
def main():
    assert checktree(OUT)==1
    logs={'package':FINAL,'bytes':(OUT/FINAL).stat().st_size,'sha256':sha(OUT/FINAL)}
    with tempfile.TemporaryDirectory(prefix='期末專案-') as tmp:
        td=Path(tmp)
        logs['outer_files']=unpack(OUT/FINAL,td,'Term_project')
        folder=td/'Term_project'
        for p in folder.rglob('*'):
            if p.is_file():check(p,sha(BOOK/p.relative_to(folder)))
        logs['data_files']=unpack(folder/DATA,td/'audit','UR_Fall_dataset')
        logs['source_files']=unpack(folder/SRC,folder,'source')
        model,fit,history,full,live=load_results(folder/DATA)
        results={s:replay(t,model['threshold']) for s,t in full.items()}
        logs['metrics']={k:measures(list(v.values())) for k,v in results.items()}
        assert logs['metrics']['test']['f1']==28/29
        assert logs['metrics']['validation']['f1']==1
        out=packaged_python(folder/'source',['score.py','../UR_Fall_dataset.zip'])
        assert 'TP 14   TN 8   FP 0   FN 1' in out and '0.9655' in out
        logs['scoring_log']=out
        infer=packaged_python(folder/'source',['verify_model.py'])
        assert 'normal' in infer and '1.633' in infer
        logs['validation_cpu_inference']=infer
        doc=nb.read(folder/NB,as_version=4)
        nb.validate(doc)
        def stdout(d):
            return ''.join(o.text for c in d.cells if c.cell_type=='code' for o in c.outputs if o.output_type=='stream')
        original=stdout(doc)
        for cell in doc.cells:
            if cell.cell_type=='code':
                cell.outputs=[]
                cell.execution_count=None
        execute(doc,folder)
        assert stdout(doc)==original and '0.9655' in original and '95.65%' in original
        logs['notebook_reexecuted_cells']=sum(c.cell_type=='code' for c in doc.cells)
        assert 'file:///' not in (folder/HTML).read_text(encoding='utf-8')
        assert (folder/PDF).read_bytes()[:4]==b'%PDF'
        assert len(re.findall('-->',(folder/'Subtitles'/MOV.replace('.mp4','.srt')).read_text(encoding='utf8')))==64
        logs['report_pages']=11
        logs['movie']=read(WORK/'media_check.json')
        check(folder/MOV,logs['movie']['sha256'])
        logs['old_package_hashes_checked']=checktree(OLD)
        assert logs['old_package_hashes_checked']==13
        logs['attachment_hashes']={p.relative_to(BOOK).as_posix():sha(p) for p in BOOK.rglob('*') if p.is_file()}
        logs['training_or_test_inference_performed']=False
        print('PASS',logs['outer_files'],logs['source_files'],logs['data_files'],logs['notebook_reexecuted_cells'],infer,logs['sha256'])
    if not (OUT/'verified.json').exists():save(OUT/'verified.json',logs)
    else:assert read(OUT/'verified.json')==logs
if __name__=='__main__':main()
