"""Offline description of a CourtRig CSV. No task inference, thresholds or control."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

def yaw(row):
    x, y, z, w = (float(row["world_q"+a]) for a in "xyzw")
    dx, dz = 2*(x*z+w*y), 1-2*(x*x+y*y)
    if math.hypot(dx, dz) < 1e-7:
        return None
    return math.degrees(math.atan2(dx, dz))

def wrap(x):
    return (x+180)%360-180

def require(condition, why):
    if not condition:
        raise ValueError(why)

def describe(rows, target, samples=None):
    previous=None
    observed=set()
    for seg, group in itertools.groupby(rows, lambda r:int(r["segment"])):
        require(seg not in observed,"repeated noncontiguous segment")
        observed.add(seg)
        seconds=path=turn=cmd=0.0
        hits=0
        count=0
        for i,r in enumerate(group):
            d={k:float(v) for k,v in r.items()}
            require(all(math.isfinite(n) for n in d.values()),"nonfinite field")
            x,z,t,dt=(d[k] for k in ("x","z","elapsed_s","dt_s"))
            require(dt>=0 and (previous is None or t>=previous),"invalid clock")
            previous=t
            if i==0:
                t0=t
                key=(int(r["start"]),int(r["sign_mode"]))
                require(dt==0,"missing start row")
            else:
                require((int(r["start"]),int(r["sign_mode"]))==key,"condition changed without a reset")
                require(abs(x-last_x-d["actual_dx"])<.00003 and abs(z-last_z-d["actual_dz"])<.00003,
                        "position delta disagrees with trace")
            heading=yaw(r)
            if i and heading is not None and last_heading is not None:
                turn+=abs(wrap(heading-last_heading))
            step=math.hypot(d["actual_dx"],d["actual_dz"])
            path+=step
            cmd+=math.hypot(d["request_dx"],d["request_dz"])
            hits+=int(bool(int(r["flags"])&1))
            seconds+=dt
            count+=1
            distance=angle=None
            if target is not None:
                dx,dz=target[0]-x,target[1]-z
                distance=math.hypot(dx,dz)
                if heading is not None and distance>1e-7:
                    angle=wrap(math.degrees(math.atan2(dx,dz))-heading)
            if samples:
                samples.writerow([seg,*key,r["frame"],t,t-t0,seconds,x,z,heading,step/dt if dt else None,distance,angle,r["flags"]])
            last_x,last_z,last_heading=x,z,heading
        out=dict(segment=seg,start=key[0],sign_mode=key[1],rows=count,elapsed_span_s=t-t0,
                 summed_step_s=seconds,requested_length_m=cmd,actual_length_m=path,
                 absolute_camera_yaw_change_deg=turn,side_contact_rows=hits,final_x=x,final_z=z)
        if target is not None:
            out.update(final_target_distance_m=distance,final_horizontal_bearing_minus_camera_deg=angle)
        yield out

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("trace",type=Path)
    arg.add_argument("--target",nargs=2,type=float,metavar=("X","Z"))
    arg.add_argument("--samples",type=Path,help="New per-row output path")
    a=arg.parse_args()
    if a.target is not None:
        require(all(math.isfinite(n) for n in a.target),"target coordinates")
    out=None
    try:
        writer=None
        if a.samples:
            out=a.samples.open("x",encoding="utf-8",newline="")
            writer=csv.writer(out)
            writer.writerow("segment start sign_mode frame elapsed_s segment_elapsed_s summed_step_s x z camera_yaw_deg step_speed_m_s target_xz_distance_m horizontal_bearing_minus_camera_deg flags".split())
        with a.trace.open(encoding="utf-8-sig",newline="") as file:
            result=list(describe(csv.DictReader(file),a.target,writer))
        require(result,"empty trace")
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    finally:
        if out: out.close()

if __name__=="__main__":
    main()
