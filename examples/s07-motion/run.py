"""Single live walk. Run with the existing reference Python, -I -B -X utf8."""
import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import socket
import struct
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
MUSEUM = HERE.parents[1] / 'UnityCanopyCourt'
GIT = '1bc95e5f69658767863988fcf26418bcd675e565'
W, H = 960, 540
JOB = dict(start=7, signs=2, interface='W', basis='H1', look_commands=[],
           step_ms=20, camera_ms=27, max_k=200, noise_seed=128071, head_seed=128072,
           # Fixed before launch. This is the entire "planner".
           coarse_goals=[dict(ms=0, xz=[0., 4.]), dict(ms=2400, xz=[-1.7, 4.6])],
           scene_units_per_L=1.0, metres_per_scene_unit=1.0)


def require(test, why):
    if not test:
        raise RuntimeError(str(why))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def save(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def recv_bytes(conn, n):
    buf = bytearray(n)
    view = memoryview(buf)
    while view:
        got = conn.recv_into(view)
        if not got:
            raise EOFError('Player closed connection. Check unity.log')
        view = view[got:]
    return buf


def fields(conn, fmt):
    msg = struct.Struct('<' + fmt)
    return msg.unpack(recv_bytes(conn, msg.size))


def project_check(source):
    current = {f.relative_to(MUSEUM).as_posix(): sha(f)
               for d in ['Assets', 'ProjectSettings', 'Packages']
               for f in (MUSEUM / d).rglob('*') if f.is_file()}
    require(current == source, 'Museum changed since isolated build')
    return dict(count=len(current), unchanged=True,
                scene=current['Assets/Canopy/CanopyCourt.unity'])


def load_runtime(root, folder):
    require(sys.flags.isolated and sys.dont_write_bytecode and __debug__, 'Use python -I -B without -O')
    git = sp.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    require(git == GIT, 'Unexpected R12.8 checkout')
    files = ['r128/vision/session.py', 'r126/execution/runtime.py', 'r126/bridge/basis.py',
             'r12/p3/locomotion.py', 'r12/direction.py', 'r12/p2/motion/stream12.py',
             'r5/walk/online.py', 'scripts/hvmf_motion_engine/hvmf_engine.py']
    for f in files:
        require(sp.check_output(['git', '-C', str(root), 'show', 'HEAD:' + f]) ==
                (root/f).read_bytes(), 'R12.8 source diverged: ' + f)
    # Import before numpy or torch. host.bind() revalidates the frozen local assets.
    sys.path.insert(0, str(root / 'r126/execution'))
    import runtime as rt
    require(rt.host.move.ROOT == root and rt.direction.__file__ == str(root / 'r12/direction.py'), 'Binding')
    assets = read(root / 'r12/results/component.json')['assets']
    save(folder/'bindings.json', dict(commit=git,
         verified_inputs=rt.inputs(), selection=assets['selection'],
         r11_manifest=assets['release11_manifest'], r11_binding=assets['binding'],
         adapter_sha256={p:sha(root/p) for p in files},
         host_sha256=sha(Path(__file__)), python=sys.version.split()[0]))
    return rt


def encode(frames, dest, lossless):
    # Bytes have already been converted to top-row first, with no other edits.
    codec = (['-c:v','libx264rgb','-crf','0','-preset','veryfast'] if lossless else
             ['-c:v','libx264','-crf','15','-preset','medium','-pix_fmt','yuv420p'])
    cmd = ['ffmpeg','-nostdin','-v','error','-xerror','-n','-f','rawvideo','-pix_fmt','rgb24',
           '-video_size',f'{W}x{H}','-framerate','1000/27','-i','pipe:0','-an',*codec,
           '-g','37','-threads','4','-video_track_timescale','1000','-movflags','+faststart',str(dest)]
    with sp.Popen(cmd, stdin=sp.PIPE, creationflags=sp.CREATE_NO_WINDOW) as proc:
        for frame in frames:
            proc.stdin.write(frame)
        proc.stdin.close()
        require(proc.wait() == 0, 'ffmpeg failed')


def run_bridge(rt, conn, proc, out):
    magic,pid,start,signs,width,height,external,collisions,x,z,yaw,pitch,radius,height_m = fields(conn,'6i??6f')
    require((magic,pid,start,signs,width,height,external,collisions) ==
            (7128027,proc.pid,7,2,W,H,True,True), 'Unity handshake')
    xz = (x,z)
    require(math.dist(xz,(0.,.12)) < .0001 and abs(yaw) < .0001, ('Unexpected S07',xz,yaw))
    save(out/'start.json', dict(player_pid=pid, start=start, signs=signs, external=external,
         collisions=collisions, radius=radius, height=height_m, xz=xz, yaw=yaw,
         original_manual_pitch=pitch, width=width, height_px=height))
    print('Bound S07 and external Unity controller. Loading W...',flush=True)
    init = time.monotonic()
    body = rt.host.move.Drive('W',JOB['noise_seed'],xz,yaw,scale=JOB['scene_units_per_L'])
    head = rt.direction.DirectionTrial(JOB['head_seed'])
    basis = rt.Basis('H1',yaw)
    s = body.w._s
    require(s.variant == 'MCL8' and s.plan['trainingSeed'] == 2902 and body.op is None, 'Wrong model')
    save(out/'session.json',dict(plan=s.plan, variant=s.variant, runner=type(s.runner).__name__,
         drive_model=[type(m).__name__ for m in s.model], model_hashes=s.model_hashes,
         parent_hashes=s.parent_hashes, driver=0, head='R4 V via R12 DirectionTrial',
         head_seed=JOB['head_seed'], basis='R12.6 H1', init_s=time.monotonic()-init))
    print('Model loaded',s.variant,s.plan['fold'],s.plan['trainingSeed'],flush=True)
    frames, ticks, packets, pieces, heads = [], [], [], [], []
    np = rt.np
    t = i = 0
    capture = {}
    def render(k,tm,q):
        conn.sendall(struct.pack('<Bi5f',2,k,yaw,*q))
        idx,ms,ex,ey,ez,*rest = fields(conn,'ii23fi')
        require((idx,ms,rest[-1]) == (k,tm,W*H*3) and abs(ey-1.65)<1.e-5, 'Camera clock')
        pixels = recv_bytes(conn,rest[-1])
        top = np.frombuffer(pixels,dtype=np.uint8).reshape(H,W,3)[::-1].tobytes()
        capture.update(projection=rest[4:20],rgb_sha256=hashlib.sha256(top).hexdigest())
        frames.append(top)
        return dict(k=k,time_ms=ms,camera_xyz=[ex,ey,ez],camera_xyzw=rest[:4],map_xyz={})

    begin = time.monotonic()
    for k in range(JOB['max_k'] + 1):
        while t < 27*k:
            if t % 20 == 0:
                require(i*20 == t,'Slot order')
                goal = JOB['coarse_goals'][int(t >= JOB['coarse_goals'][1]['ms'])]['xz']
                query = body.action(i,xz,yaw,goal)
                v = query['v']
                if query['block'] is not None:
                    packets.append(dict(block=query['block']))
            before = xz
            prev_ms = t
            t = min(20*(i+1),27*k)
            wire = struct.pack('<Bi2f',1,t,*v)
            conn.sendall(wire)
            ms,dx,dz,ex,ez,rx,rz,flags,done = fields(conn,'i6fi?')
            require(ms == t and done == (t%20==0), 'Receipt time')
            require((dx,dz) == struct.unpack('<ff',wire[-8:]), 'Command echo')
            xz = (ex,ez)
            require(math.dist((ex-before[0],ez-before[1]),(rx,rz)) < 1.e-6, 'Actual delta')
            pieces.append([i,prev_ms,ms,*v,dx,dz,rx,rz,ex,ez,flags,int(done)])
            if done:
                rec = body.feedback(i,xz,yaw,[dx,dz])
                if rec is not None:
                    packets.append(dict(receipt=rec))
                i += 1
        yaw,ok = basis.step(*xz)
        rec = head.tick(k,t,[*xz,yaw],render,lambda _k,_view: [])
        require(math.dist(xz,rec['camera_xyz'][::2])<.00001 and not rec['received'], 'Registration')
        ticks.append(dict(**rec,**capture,confident=ok,local_yaw=rt.ydeg(rec['local_xyzw']),
                          world_yaw=rt.ydeg(rec['camera_xyzw'])))
        heads.append((head.motor.diag[0].copy(),head.motor.trace[0].copy(),head.motor.x[0].copy()))
        if k % 50 == 0:
            print(f'frame={k} ms={t} xz={xz} H1={yaw:.3f} world={ticks[-1]["world_yaw"]:.3f}',flush=True)
    loop_seconds = time.monotonic() - begin
    seal = body.finish()
    require(seal['fullSteps']==i==270 and not seal['currentStepWithoutReceipt'] and
            not seal['failed'] and seal['committedTicks']==54 and not seal['tailSteps'], 'W seal')
    require(len(ticks)==head.next_k==head.motor.net.count+1==len(frames)==201, 'Head clock')
    conn.sendall(b'\x03')
    final = fields(conn,'5i')
    require(final==(t,len(pieces),i,len(frames),sum(int(bool(row[-2])) for row in pieces)), 'Unity seal')
    seal.update(unity=dict(ms=t,pieces=len(pieces),slots=i,frames=len(frames),hit_pieces=final[-1]),
                loop_wall_s=loop_seconds, head_steps=head.motor.net.count, head_r4=head.motor.r4,
                head_branches=len(head.motor.net.net.b), head_module=type(head.motor.net.net).__module__)
    save(out/'seal.json',rt.host.move.native(seal))
    with (out/'steps.csv').open('x',newline='',encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow('slot,from_ms,to_ms,cmd_dx20,cmd_dz20,echo_dx20,echo_dz20,actual_dx,actual_dz,x,z,flags,completed'.split(','))
        writer.writerows(pieces)
    for dest, rows in [('ticks',ticks),('packets',packets)]:
        with gzip.open(out/(dest+'.jsonl.gz'),'xb') as f:
            for row in rows:
                f.write(json.dumps(rt.host.move.native(row),allow_nan=False,separators=(',',':')).encode()+b'\n')
    with (out/'head.npz').open('xb') as f:
        np.savez_compressed(f,diag=[v[0] for v in heads],trace=[v[1] for v in heads],x=[v[2] for v in heads])
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--runtime',type=Path,required=True,help='Existing, trusted R12.8 runtime checkout with its bound external assets')
    args = ap.parse_args()
    stage,out,root = (p.resolve() for p in (args.stage,args.output,args.runtime))
    require(not out.is_relative_to(HERE.parents[1]) and not out.is_relative_to(root), 'Keep outputs outside source trees')
    require(sys.platform=='win32' and shutil.which('ffmpeg') and shutil.which('git'), 'Windows, FFmpeg and Git required')
    require((root/'r126/execution/runtime.py').is_file(),'Missing external R12.8 runtime. See README.md for the offline example.')
    require(JOB == read(HERE/'data/job.json'), 'Sample configuration differs from data/job.json')
    out.mkdir(parents=True,exist_ok=False)
    save(out/'job.json',JOB)
    build = read(stage/'build.json')
    source = read(stage/'source.json')
    before = project_check(source)
    require(build['code']==0 and build['peer_sha256']==sha(HERE/'bridge/CanopyModelPeer.cs'), 'Stale peer')
    require(before['scene']==build['scene_sha256'], 'Scene')
    for rel,digest in build['player'].items():
        require(sha(stage/'Player'/rel)==digest, ('Player changed',rel))
    for file in ('build.json','source.json','build.log'):
        shutil.copyfile(stage/file,out/file)
    rt = load_runtime(root,out)
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        server.bind(('127.0.0.1',0))
        server.listen(1)
        server.settimeout(.4)
        port = server.getsockname()[1]
        cmd = [str(stage/'Player/CanopyCourt.exe'),'-batchmode','-force-d3d11','-silent-crashes',
               '-disableManagedDebugger','-screen-width','960','-screen-height','540','-logFile',
               str(out/'unity.log'),'-courtStart','7','-courtSigns','2','-canopyModelPort',str(port)]
        started = time.monotonic()
        proc = sp.Popen(cmd,cwd=out,creationflags=sp.CREATE_NO_WINDOW,stdin=sp.DEVNULL,stdout=sp.DEVNULL)
        try:
            save(out/'launch.json',dict(utc=utc(),player_pid=proc.pid,before=before))
            while True:
                require(proc.poll() is None and time.monotonic()-started<120, 'Player startup. Check unity.log')
                try:
                    sock,addr = server.accept()
                    break
                except socket.timeout:
                    pass
            with sock:
                require(addr[0]=='127.0.0.1','Peer')
                sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                sock.settimeout(120)
                frames = run_bridge(rt,sock,proc,out)
            rc = proc.wait(timeout=45)
            require(rc==0,'Unity exit')
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)
    after = project_check(source)
    require(after==before,'Source drift')
    save(out/'exit.json',dict(utc=utc(),code=rc,process_s=time.monotonic()-started,after=after))
    encode(frames,out/'lossless.mp4',True)
    encode(frames,out/'walk.mp4',False)
    print(f'Captured {len(frames)} frames in {out}',flush=True)


if __name__ == '__main__':
    main()
