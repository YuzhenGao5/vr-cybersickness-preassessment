"""Verify the delivered local build and derive the diagram from Unity's current readback.
Standard-library only. Use a fresh -courtProbe directory, with -courtStart 5.
"""
import csv, hashlib, json, math, struct, sys
from pathlib import Path

P = Path(__file__).resolve().parents[1]
D = P/"Checks"
def require(v, msg):
    if not v:
        raise ValueError(msg)

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def save(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")

def plan(audit):
    starts=audit["starts"]
    require(len(starts)==11 and all(x["overlap"]==0 and x["drift"]<1e-5 for x in starts),"start clearance")
    require(all(not x["offFloor"] and not x["contact"] for x in audit["paths"]),"free movement")
    require(all(x["flags"]&1 and x["penetrations"]==0 for x in audit["hits"]),"collision feedback")
    layers=[]
    for box in audit["boxes"]:
        c,s=box["center"],box["size"]
        if c['y']-s['y']/2 > 1.8: continue
        layers.append([box["name"],*(round(v,4) for v in (c['x'],c['z'],s['x'],s['z']))])
    floors=[box for box in layers if box[0]=='Floor']
    lo=[round(min(b[i]-b[i+2]/2 for b in floors),3) for i in [1,2]]
    hi=[round(max(b[i]+b[i+2]/2 for b in floors),3) for i in [1,2]]
    require(lo==[-10.6,-12.5] and hi==[10.6,8.0],"footprint")
    for i,(_,x,z,w,h) in enumerate(floors):
        for _,a,b,u,v in floors[:i]:
            require(abs(x-a)>=(w+u)/2-1e-4 or abs(z-b)>=(h+v)/2-1e-4,"overlapping floors")
    shape={"starts":[[round(s[k],3) for k in ["x","z","yaw","pitch","signs"]] for s in starts],
           "layers":layers,"lo":lo,"hi":hi,"floor_before_obstacles_m2":round(sum(b[3]*b[4] for b in floors),3)}
    (D/"geometry.js").write_text("const layout="+json.dumps(shape,ensure_ascii=False,separators=(',',':'))+";\n",encoding="utf8")
    return shape

def main():
    audit=json.loads((D/"audit.json").read_text(encoding="utf8"))
    require(not audit["failures"] and len(audit["checks"])>=105,"editor audit")
    geom=plan(audit)
    if len(sys.argv)==2 and sys.argv[1]=='--map':
        return
    pp=Path(sys.argv[1]) if len(sys.argv)>1 else P/"Logs/PlayerProof"
    player=Path(sys.argv[2]) if len(sys.argv)>2 else P/"Builds/Windows"
    images={}
    for i in range(1,12):
        name=f"S{i:02}.png"
        editor=D/"Views"/name
        require(struct.unpack(">II",editor.read_bytes()[16:24])==(960,540),"image size")
        require(sha(editor)==sha(pp/name),name+" editor vs player PNG bytes differ")
        images[name]=sha(editor)
    require(sha(pp/"launch.png")==images["S05.png"],"startup selection")
    require(len(set(images.values()))==11,"distinct starts")
    trace=list(csv.DictReader((pp/"fixture.csv").open(encoding="utf8")))
    require(len(trace)==44 and len({r['segment'] for r in trace})==2,"trace rows")
    require(math.isclose(float(trace[2]["x"]),.027,abs_tol=.0001),"split slot")
    require(abs(float(trace[-1]["z"])+12)<.05 and int(trace[-1]["flags"])&1,"wall")
    require(float(trace[-1]["request_dz"])<0 and abs(float(trace[-1]["actual_dz"]))<1e-5,"wall readback")
    for last,row in zip(trace,trace[1:]):
        if row["segment"]==last["segment"]:
            for k in ("x","z"):
                require(abs(float(row[k])-float(last[k])-float(row["actual_d"+k]))<.00002,"trace drift")
    (D/"synthetic-fixture.csv").write_bytes((pp/"fixture.csv").read_bytes())
    files={str(f.relative_to(player).as_posix()):sha(f) for f in sorted(player.rglob("*")) if f.is_file()}
    require("UnityPlayer.dll" in files and "CanopyCourt.exe" in files,"Windows Player")
    record={"unity":audit["unity"],"gpu":audit["device"],"editor_checks":len(audit["checks"]),
            "floor_min_xz":geom["lo"],"floor_max_xz":geom["hi"],
            "verified_editor_vs_player_identical_png_sha256":images,
            "startup":5,"synthetic_rows":len(trace),"sample27_x":float(trace[2]["x"]),
            "stop_z":float(trace[-1]["z"]),"stop_flags":int(trace[-1]["flags"]),
            "player_files_sha256":files}
    save(D/"windows.json",record)
    print("Editor checks",len(audit["checks"]),"matching PNGs",len(images),"synthetic rows",len(trace),"player files",len(files))

if __name__=="__main__": main()
