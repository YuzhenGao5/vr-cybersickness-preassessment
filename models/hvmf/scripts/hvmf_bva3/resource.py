"""Complete local process telemetry; Windows peak_wset uses psutil's native binding."""
import time,os,platform
import psutil

class Resource:
    def __init__(self,cpu_cap=900,wall_cap=1800,rss_cap=4*2**30,gpu_cap=2*2**30):
        self.p=psutil.Process();self.wall=time.perf_counter();self.cpu=time.process_time()
        self.cpu_cap=cpu_cap;self.wall_cap=wall_cap;self.rss_cap=rss_cap;self.gpu_cap=gpu_cap
        self.start_memory=self.p.memory_info()._asdict();self.checks=0
    def snapshot(self,torch=None):
        m=self.p.memory_info();gpu=bool(torch is not None and torch.cuda.is_available())
        return {'wall_seconds':time.perf_counter()-self.wall,'cpu_seconds':time.process_time()-self.cpu,
                'rss_bytes':m.rss,'peak_rss_bytes':m.peak_wset,'peak_rss_scope':'PROCESS_LIFETIME',
                'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if gpu else 0,
                'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved() if gpu else 0,
                'caps':dict(cpu_seconds=self.cpu_cap,wall_seconds=self.wall_cap,rss_bytes=self.rss_cap,gpu_reserved_bytes=self.gpu_cap),
                'telemetry_checks':self.checks,'pid':os.getpid(),'python':platform.python_version(),'psutil':psutil.__version__}
    def check(self,torch=None):
        self.checks+=1;r=self.snapshot(torch)
        assert r['cpu_seconds']<=self.cpu_cap,r
        assert r['wall_seconds']<=self.wall_cap,r
        assert r['peak_rss_bytes']<=self.rss_cap,r
        assert r['peak_gpu_reserved_bytes']<=self.gpu_cap,r
        return r
