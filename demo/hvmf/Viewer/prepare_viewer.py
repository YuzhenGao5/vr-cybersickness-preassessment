"""Create file://-compatible JS wrappers from already privacy-screened clips.

Standard library only. Does not generate motion or alter Trajectories.
"""
from pathlib import Path
import hashlib,json,re

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'Trajectories'
GROUPS={'incrementAvailable':['dx','dz'],'velocityAvailable':['vx','vz','speed'],
        'accelerationAvailable':['ax','az','acceleration'],'jerkAvailable':['jx','jz','jerk'],
        'chordSpeed3Available':['chordSpeed3'],'pathSpeed3Available':['pathSpeed3']}
def binding(p):
    b=p.read_bytes();return dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def main():
    catalog=json.loads((SOURCE/'catalog.json').read_text('utf-8'));rows=[]
    (HERE/'clips').mkdir(exist_ok=True)
    for entry in catalog['clips']:
        assert re.fullmatch(r'clips/[A-Za-z0-9_.-]+\.json',entry['path'])
        path=SOURCE/entry['path'];text=path.read_text('utf-8');clip=json.loads(text)
        assert not re.search(r'"(?:initialHistory|historyRaw)"\s*:',text)
        assert not re.search(r'[A-Za-z]:[\\/](?:Users|Data)[\\/]',text)
        for knot in clip['knots']:
            for flag,fields in GROUPS.items():
                assert isinstance(knot[flag],bool)
                assert all(isinstance(knot[f],(float,int)) if knot[flag] else knot[f] is None for f in fields)
        relative='clips/'+clip['clipId']+'.js'
        (HERE/relative).write_text('window.__HVMF_DEMO1_ACCEPT_CLIP__('+json.dumps(clip,ensure_ascii=False,separators=(',',':'),allow_nan=False)+');\n','utf-8')
        row=dict(entry,file=relative,rawFile='../Trajectories/'+entry['path'],rawBinding=binding(path),
                 planId=clip.get('controlPlan',{}).get('planId'),failedTaskIds=[t['taskId'] for t in clip['tasks'] if t.get('jointSuccess') is False])
        rows.append(row)
    config=HERE.parent/'Config/heading_config.json'
    payload=dict(schemaVersion='hvmf-sharing-viewer-1',clips=rows,defaultClipId=catalog['defaultClipId'],
                 sourceCatalog=binding(SOURCE/'catalog.json'),headingConfig=json.loads(config.read_text('utf-8')),
                 headingConfigBinding=binding(config),noSyntheticUnityData=True,
                 privacySemantics='Real initialization removed; early derived metrics null and unavailable. Generated positions and increments preserved.')
    (HERE/'catalog.js').write_text('window.__HVMF_DEMO1_CATALOG__='+json.dumps(payload,ensure_ascii=False,separators=(',',':'))+';\n','utf-8')
    print(json.dumps(dict(status='PASS',clips=len(rows),missingValuesAreNull=True,trajectoryWrites=0)))
if __name__=='__main__':main()
