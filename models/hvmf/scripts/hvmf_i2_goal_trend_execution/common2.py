"""Exclusive I2 utilities; historical modules remain read-only and unmodified."""
from pathlib import Path
import sys,os,json,hashlib,time,datetime
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).parent
sys.path.insert(0,str(ROOT/'scripts/hvmf_i1_goal_execution'))
import iscore as old
import numpy as np
I1=old.OUT;BF=old.BF;E1=old.E1;DENSE=old.DENSE;HOME=old.HOME;bf=old.bf;e=old.e;motion=old.motion;scoring=old.scoring
OUT=HOME/'hvmf_i2_goal_trend_execution_v1';AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
PEOPLE=old.PEOPLE;SEEDS=old.SEEDS;GOALS=old.GOALS;TRENDS=e.LABELS;ARMS=('G0','GT');FBARMS=('G0_BINARY','GT_BINARY','GT_ORACLE_TREND')
read=old.read;archive=old.archive;binding=old.binding;sha=old.sha;rel=old.rel;mean=old.mean;ci=old.ci;paired=old.paired;compact=old.compact;hp=old.hp;positions=old.positions;goal=old.goal;chord=old.chord;cohort=old.cohort;signals=old.signals;energy=old.energy;natural=old.natural;stable=old.stable
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name,v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(e.clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(p)
def npz(name,**v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**v)
def textfile(name,s):
    assert not (OUT/'manifest.json').exists();(OUT/name).write_text(s,encoding='utf8')
def check():
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip();assert read(OUT/'technical_admission.json')['status']=='PASS'
def source_binding_ok(name,b):
    p=ROOT/name
    if b.get('mode')=='prefix':return p.stat().st_size>=b['bytes'] and hashlib.sha256(p.read_bytes()[:b['bytes']]).hexdigest()==b['sha256']
    return binding(p)==b
def charge(kind,rows,adapter=0,legacy=0,selector=0):
    r=read(OUT/'resource_ledger.json');assert r['active'] is None and r[kind]+rows<=r['caps'][kind];r['active']={'kind':kind,'rows':int(rows),'adapter':int(adapter),'legacy':int(legacy),'selector':int(selector)};save('resource_ledger.json',r)
def commit():
    r=read(OUT/'resource_ledger.json');x=r['active'];assert x is not None;r[x['kind']]+=x['rows']
    for k in ['adapter','legacy','selector']:r[k+'_rows']+=x[k]
    r['active']=None;save('resource_ledger.json',r)
def timed(stage,st):
    p=OUT/'runtime.json';r=read(p) if p.exists() else {'python':sys.executable,'runs':[]};r['runs'].append({'stage':stage,'wall_seconds':time.monotonic()-st,'UTC':now()});save('runtime.json',r)
def prediction(kind,arm,seed):
    if arm in ['C','I1C','I1G','H']:return old.prediction(kind,{'I1C':'CM','I1G':'G'}.get(arm,arm),seed)
    if arm in ['I1_LEGACY','I1_GOAL']:return old.prediction('long',{'I1_LEGACY':'FEEDBACK_LEGACY','I1_GOAL':'FEEDBACK_GOAL'}[arm],seed)
    if kind=='instant_low':
        lookup={}
        for k in ['early_low','adjacent_low']:
            c=cohort(k);a=archive(OUT/f'predictions/{k}/{arm}/seed{seed}.npz',['increments'])['increments'];lookup.update({q:a[i] for i,q in enumerate(c['query_id'])})
        return np.stack([lookup[q] for q in cohort(kind)['query_id']])
    return archive(OUT/f'predictions/{kind}/{arm}/seed{seed}.npz',['increments'])['increments']
def groups(c,kind):
    names,masks=old.groups(c,kind);g=goal(c['history'],c['human'][:,:6])[:,0];t=bf.labels(c['history'],c['human'][:,:6])[0]
    for i,gn in enumerate(GOALS):
      for j,tn in enumerate(TRENDS):names.append(gn+'__'+tn);masks.append((g==i)&(t==j))
    return names,masks
def extras(c,y):
    out,sg,detail=old.extras(c,y);wantg=goal(c['history'],c['human'])[:,0];wantt=bf.labels(c['history'],c['human'])[0];v0=np.linalg.norm(c['history'][:,-3:].sum(1),axis=-1)/.3;dv=chord(c['history'],y)[:,:,-1]-v0[:,None];real=np.where(dv<-.025,0,np.where(dv>.025,2,1));gd=detail['goal']==wantg[:,None];td=real==wantt[:,None];human_dv=bf.labels(c['history'],c['human'])[2]
    out.update(trend_completion=td.astype(float),both_conditions=(gd&td).astype(float),goal_only=(gd&~td).astype(float),trend_only=(~gd&td).astype(float),neither=(~gd&~td).astype(float),signed_chord_speed_change=dv,absolute_signed_change_error=abs(dv-human_dv[:,None]))
    for k,n in enumerate(TRENDS):out['realized_trend_'+n]=(real==k).astype(float)
    detail.update(realized_trend=real,requested_trend=wantt,requested_goal=wantg);return out,sg,detail
