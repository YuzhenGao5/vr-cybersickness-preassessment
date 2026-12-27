"""Offline verification of the published S07 recording. Python 3.11+, stdlib only."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def xz(row):
    return float(row["x"]), float(row["z"])


def turn(a, b):
    return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))


def angle(a, b):
    # Shortest rotation on SO(3), with the sign ambiguity of unit quaternions.
    chord = min(math.dist(a, b), math.dist(a, [-v for v in b]))
    return math.degrees(4 * math.asin(min(1., chord / 2)))


def verify(trial):
    m = read_json(DATA / "metrics.json")
    job = read_json(DATA / "job.json")
    camera, steps = read_csv("camera.csv"), read_csv("steps.csv")
    scene = HERE.parents[1] / "UnityCanopyCourt/Assets/Canopy/CanopyCourt.unity"
    check(digest(scene) == m["recording"]["scene_sha256"], "Different scene revision")
    for name, expected in m["recording"]["media_sha256"].items():
        check(digest(HERE / "media" / name) == expected, name)
    check((job["start"], job["interface"], job["basis"]) == (7, "W", "H1"), "Trial identity")
    dt, frame_ms = job["step_ms"], job["camera_ms"]
    end = job["max_k"] * frame_ms
    check((dt, frame_ms, end) == (20, 27, 5400), "Two-clock contract")
    pos = {0: xz(camera[0])}
    boundaries = sorted(set(range(dt, end+1, dt)) | set(range(frame_ms, end+1, frame_ms)))
    last = hits = 0
    for row, t in zip(steps, boundaries, strict=True):
        check((int(row["from_ms"]), int(row["to_ms"]), int(row["slot"])) ==
              (last, t, last//dt), "Unexpected split")
        check(int(row["completed"]) == (t % dt == 0), "Slot completion")
        cmd = tuple(float(row["cmd_d"+a+"20"]) for a in "xz")
        echo = tuple(float(row["echo_d"+a+"20"]) for a in "xz")
        check(math.dist(cmd, echo) < 1e-7, "Changed wire command")
        if last % dt:
            check(cmd == held, "Changed command inside a slot")
        held = cmd
        pos[t] = xz(row)
        moved = tuple(float(row["actual_d"+a]) for a in "xz")
        check(math.dist(pos[t], tuple(x+d for x,d in zip(pos[last], moved))) < 1e-6, "Actual position")
        hits += int(row["flags"]) != 0
        last = t
    path = [pos[t] for t in range(0, end+1, dt)]
    mid = pos[job["coarse_goals"][1]["ms"]]
    length = sum(map(math.dist, path, path[1:]))
    change = turn(mid, path[-1]) - turn(path[0], mid)
    rates = []
    for k, r in enumerate(camera):
        check((int(r["k"]),int(r["ms"])) == (k,k*frame_ms), "Camera clock")
        check(xz(r) == pos[k*frame_ms], "Physical position vs camera")
        q = [float(r["q"+a]) for a in "xyzw"]
        check(abs(math.hypot(*q)-1.) < 1e-6, "Invalid quaternion")
        if k:
            rates.append(angle(prev, q) * 1000/frame_ms)
        prev = q
    check(len(camera) == 201 and len(path) == 271 and len(steps) == 460, "Unexpected counts")
    check(hits == m["hit_pieces"], "Collision flags")
    for val, ref in [(length,m["path_20ms_m"]), (change,m["turn_deg"]),
                     (mean(rates),m["camera_rotation_deg_s"]["mean"]),
                     (max(rates),m["camera_rotation_deg_s"]["max"])]:
        check(abs(val-ref) < 1e-6, "Recomputed metric differs from the recording")
    print(f"Saved record: {len(camera)} frames, {len(path)-1} slots, {hits} flagged pieces")
    print(f"Path {length:.4f} m, heading change {change:.3f} deg, peak rotation {max(rates):.3f} deg/s")
    if trial:
        check(read_json(trial / "job.json") == job, "Trial inputs differ")
        check(digest(trial / "steps.csv") == digest(DATA / "steps.csv"), "Different physical receipts")
        with gzip.open(trial / "ticks.jsonl.gz", "rt", encoding="utf-8") as f:
            ticks = [json.loads(line) for line in f]
        same = sum(t["rgb_sha256"] == r["rgb_sha256"] for t,r in zip(ticks,camera,strict=True))
        print(f"New run: physical receipts identical, {same}/{len(camera)} identical RGB frames")
        check(same == len(camera), "Renderer differs. Inspect build, graphics settings and hardware.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, help="Optional original-format output from run.py")
    verify(parser.parse_args().trial)
