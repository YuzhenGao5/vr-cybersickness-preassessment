"""Verify the reviewed HVMF contribution without loading models or calling CUDA."""
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))

def main():
    release=read(ROOT/'release/hvmf_collaboration_v1.json')
    errors=[]
    for relative,bound in release['files'].items():
        path=ROOT/relative
        if not path.is_file():errors.append('Missing: '+relative);continue
        if path.stat().st_size!=bound['bytes'] or digest(path)!=bound['sha256']:errors.append('Changed: '+relative)
    expected={r for r in release['files'] if r.startswith('models/hvmf/')}
    actual={p.relative_to(ROOT).as_posix() for p in (ROOT/'models/hvmf').rglob('*') if p.is_file()}
    for extra in sorted(actual-expected):errors.append('Unreviewed model asset: '+extra)
    catalog=read(ROOT/'demo/hvmf/Trajectories/catalog.json')
    assert len(catalog['clips'])==16
    failures=0
    for row in catalog['clips']:
        path=ROOT/'demo/hvmf/Trajectories'/row['path'];clip=read(path)
        if digest(path)!=row['binding']['sha256']:errors.append('Catalog mismatch: '+row['clipId'])
        if 'initialHistory' in clip:errors.append('Real initialization reintroduced: '+row['clipId'])
        for i,knot in enumerate(clip['knots']):
            for flag,start,keys in [('incrementAvailable',1,('dx','dz')),('velocityAvailable',1,('vx','vz','speed')),('accelerationAvailable',2,('ax','az','acceleration')),('jerkAvailable',3,('jx','jz','jerk')),('chordSpeed3Available',3,('chordSpeed3',)),('pathSpeed3Available',3,('pathSpeed3',))]:
                if knot[flag]!=(i>=start):errors.append('Availability mismatch: '+row['clipId'])
                if i<start and any(knot.get(key) is not None for key in keys):errors.append('Private-history derivative: '+row['clipId'])
        failures+=bool(clip['hasFailure'])
    plan=read(ROOT/'demo/hvmf/plans/synthetic12.json')
    assert plan['initialHistory']==[[0.0,0.06]]*20 and plan['totalTicks']==120
    evidence=read(ROOT/'docs/hvmf/evidence/packaging_verification.json')
    assert evidence['status']=='PASS' and evidence['training_calls']==0
    assert evidence['portable_generation']['raw_arrays_exact_against_original']
    if errors:
        print('HVMF package check FAILED:\n'+'\n'.join(errors));return 1
    print(f"HVMF package check passed: {len(release['files'])} bound files; 16 replay members, {failures} members with recorded failures; synthetic example and historical evidence retained.")
    return 0

if __name__=='__main__':sys.exit(main())
