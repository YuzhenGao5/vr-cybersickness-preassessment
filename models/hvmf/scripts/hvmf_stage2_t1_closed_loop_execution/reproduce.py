"""Read-only default: verify sealed artifacts, historical bindings and task statistics."""
from pathlib import Path
import sys,json,hashlib,argparse,warnings
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/human_view_motion_foundation/hvmf_stage2_t1_closed_loop_execution_v1'

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def digest(p,limit=None):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        left=limit
        while left is None or left>0:
            b=f.read(2**20 if left is None else min(left,2**20))
            if not b:break
            h.update(b)
            if left is not None:left-=len(b)
    return h.hexdigest()
def binding(p):return {'bytes':Path(p).stat().st_size,'sha256':digest(p)}
def valid(p,b):
    p=Path(p);prefix=b.get('mode')=='prefix'
    return p.is_file() and (p.stat().st_size>=b['bytes'] if prefix else p.stat().st_size==b['bytes']) and digest(p,b['bytes'] if prefix else None)==b['sha256']
def check_files(files,progress=False):
    def one(item):
        name,b=item;assert valid(ROOT/name,b),name
        return True
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n,_ in enumerate(pool.map(one,files.items()),1):
            if progress and n%3000==0:print(json.dumps({'historical_bindings_verified':n}),flush=True)
    return len(files)
def nanmean(x,axis=None):
    import numpy as np
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return np.nanmean(x,axis=axis)
def estimate(x):
    import numpy as np
    idx=np.random.default_rng(2026112803).integers(0,22,(2000,22));bs=nanmean(x[idx],1);bs=bs[np.isfinite(bs)]
    return {'mean':None if not np.isfinite(x).any() else float(nanmean(x)),'ci95':np.quantile(bs,[.025,.975]).tolist() if len(bs) else [None,None],'ci97_5':np.quantile(bs,[.0125,.9875]).tolist() if len(bs) else [None,None],'people':int(np.isfinite(x).sum())}
def compare(saved,actual):
    import numpy as np
    assert saved['people']==actual['people'];errors=[]
    for key in ['mean','ci95','ci97_5']:
        a=np.asarray(saved[key],float);b=np.asarray(actual[key],float);assert np.array_equal(np.isnan(a),np.isnan(b));ok=np.isfinite(a)
        if np.any(ok):errors.append(float(np.max(np.abs(a[ok]-b[ok]))))
    return max(errors,default=0.)
def task_statistics():
    import numpy as np
    maximum=0.;pairs=0
    for task,row in enumerate(read(OUT/'task_completion_results.json')['results']):
        with np.load(OUT/f'evidence/reliability_{task}.npz',allow_pickle=False) as z:
            names=list(z['names']);arms=list(z['arms']);v=z['values'][:,:,:,names.index('deadline_success')]
        for ai,a in enumerate(arms):maximum=max(maximum,compare(row['levels'][a],estimate(nanmean(v[ai],0))))
        for a,b in [('REPEAT','SINGLE'),('CLOSED_LOOP','REPEAT'),('CLOSED_LOOP','SINGLE')]:
            x=v[arms.index(a)];y=v[arms.index(b)];ok=np.isfinite(x).all(0)&np.isfinite(y).all(0);d=nanmean(np.where(ok,x-y,np.nan),0);maximum=max(maximum,compare(row[a+'_minus_'+b],estimate(d)));pairs+=1
    assert maximum<1e-12
    return {'deadline_paired_contrasts':pairs,'maximum_error':maximum}
def verify(historical=True):
    manifest=read(OUT/'manifest.json');seal=read(OUT/'seal_verification.json');assert seal['status']=='PASS' and seal['manifest_sha256']==digest(OUT/'manifest.json')
    check_files(manifest['files']);prefix=OUT.relative_to(ROOT).as_posix()+'/'
    expected={n for n in manifest['files'] if n.startswith(prefix)};actual={p.relative_to(ROOT).as_posix() for p in OUT.rglob('*') if p.is_file() and p.name not in ['manifest.json','seal_verification.json']};assert actual==expected
    old=read(OUT/'state_prefix.json');assert valid(ROOT/old['path'],{**old,'mode':'prefix'})
    count=check_files(read(OUT/'source_evidence_manifest.json')['files'],True) if historical else 0
    return {'status':'PASS','new_bound_entries':len(manifest['files']),'historical_bound_entries_checked':count,**task_statistics(),'read_only':True,'new_model_evaluations':0,'training':0}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--skip-historical',action='store_true',help='Quick artifact/statistics check only; historical bindings omitted.');a=p.parse_args();print(json.dumps(verify(not a.skip_historical),ensure_ascii=False),flush=True)
