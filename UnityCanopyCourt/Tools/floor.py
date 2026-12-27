"""Independent horizontal disk-clearance check from Unity's exported colliders.
Conservative projection of plinths, axis-aligned solids, and a circular planter.
"""
from collections import deque
from pathlib import Path
import json
import math

D=Path(__file__).resolve().parents[1]/"Checks"
spacing=.05
def main():
    data=json.loads((D/"audit.json").read_text(encoding="utf8"))
    r=round(data["radius"],4)
    floor=set()
    blocked=set()
    for b in data["boxes"]:
        c,s=b["center"],b["size"]
        if c["y"]-s["y"]/2>data["height"]+.015: continue
        x,z=round(c["x"],4),round(c["z"],4)
        w,h=round(s["x"]/2,4),round(s["z"]/2,4)
        def cells(a,e):
            return range(math.floor((a-e-r)/spacing),math.ceil((a+e+r)/spacing)+1)
        for i in cells(x,w):
            for j in cells(z,h):
                dx,dz=abs(i*spacing-x),abs(j*spacing-z)
                if b["name"]=="Floor":
                    if dx<=w+1e-6 and dz<=h+1e-6:
                        floor.add((i,j))
                    continue
                d=(math.hypot(dx,dz)-w if b["name"]=="Stone planter"
                   else math.hypot(max(0,dx-w),max(0,dz-h)))
                if d < r-1e-7: blocked.add((i,j))
    legal=floor-blocked
    starts=[(round(a["x"]/spacing),round(a["z"]/spacing)) for a in data["starts"]]
    seen={starts[0]}
    todo=deque(seen)
    while todo:
        x,z=todo.popleft()
        for v in ((x+1,z),(x-1,z),(x,z+1),(x,z-1)):
            if v in blocked or v in seen: continue
            if v not in floor: raise ValueError(f"leak near {x,z}")
            seen.add(v)
            todo.append(v)
    if seen!=legal or not all(s in seen for s in starts):
        raise ValueError(f"Disconnected floor samples: {len(legal-seen)}")
    xs,zs=zip(*seen)
    report=dict(spacing_m=spacing,disk_radius_m=r,connected_grid_points=len(seen),
                disconnected_grid_points=len(legal-seen),snapped_starts=len(starts),
                exterior_open_edges=0,center_bounds_xz_m=[round(v*spacing,2) for v in (min(xs),max(xs),min(zs),max(zs))])
    (D/"floor.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report)
if __name__=="__main__": main()
