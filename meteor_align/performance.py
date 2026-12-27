"""Bounded native-code parallelism, deterministic consumption and phase timings."""
import os,time,json,threading
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
from .render_resources import available_memory,process_memory

def workers(bytes_per_job=512*1024**2,limit=None):
    from .storage import config
    c=config();mode=c.get('performance_mode','auto');cpu=max(1,(os.cpu_count() or 2)-1)
    requested=1 if mode=='eco' else min(cpu,int(c.get('max_workers',4)) if mode=='custom' else min(8,max(1,(os.cpu_count() or 2)//2)))
    free=available_memory();memory=1 if free is None else max(1,int(max(0,free-max(2*1024**3,free*.25))//max(bytes_per_job,1)))
    return max(1,min(requested,memory,limit or requested))

STAR_JOB_BYTES=1792*1024**2  # committed per worker on 45 MP frames: 1.65 GiB (17 and 22 processes peaked at 30 and 38 GiB)
_CHOICES=(1,2,4,6,8,12,16,24,32,48,64)

def machine_limits(bytes_per_job=512*1024**2):
    """Logical cores, and how many jobs of this size fit in memory right now (at most the cores)."""
    cores=max(1,os.cpu_count() or 1);free=available_memory()
    if free is None:return cores,1  # memory unknown: stay serial, as workers() does
    fits=int(max(0,free-max(2*1024**3,free*.25))//max(bytes_per_job,1))
    return cores,max(1,min(cores,fits))

def _star_ceiling():
    # Windows ProcessPoolExecutor refuses more than 61 workers.
    return min(61,machine_limits(STAR_JOB_BYTES)[1])

def star_choices():
    ceiling=_star_ceiling()
    return [n for n in _CHOICES if n<ceiling]+[ceiling]

def star_processes(frames):
    """Processes for faint-star detection: the saved choice, clamped to this machine's current ceiling."""
    from .storage import config
    c=config();ceiling=_star_ceiling()
    if c.get('performance_mode')=='eco':return 1
    saved=c.get('star_processes','auto')
    return max(1,min(frames,ceiling if saved=='auto' else min(saved,ceiling)))

_cv_lock=threading.Lock();_cv_users=_cv_outer=0

@contextmanager
def _single_threaded_opencv():
    """cv2.setNumThreads is process-wide and pools may overlap (preview and viewport): the last one out restores it."""
    global _cv_users,_cv_outer
    import cv2
    with _cv_lock:
        if not _cv_users:_cv_outer=cv2.getNumThreads();cv2.setNumThreads(1)
        _cv_users+=1
    try:yield
    finally:
        with _cv_lock:
            _cv_users-=1
            if not _cv_users:cv2.setNumThreads(_cv_outer)

def ordered_map(fn,items,bytes_per_job=512*1024**2,limit=None):
    count=workers(bytes_per_job,limit);iterator=iter(items)
    if count==1:
        for item in iterator:yield fn(item)
        return
    # OpenCV operations release the GIL. Do not multiply their internal threads.
    with _single_threaded_opencv():
        with ThreadPoolExecutor(max_workers=count,thread_name_prefix='meteor') as pool:
            pending=deque()
            for _ in range(count):
                try:pending.append(pool.submit(fn,next(iterator)))
                except StopIteration:break
            try:
                while pending:
                    value=pending.popleft().result()
                    yield value
                    try:pending.append(pool.submit(fn,next(iterator)))
                    except StopIteration:pass
            finally:
                for future in pending:future.cancel()

class Timings:
    def __init__(self):self.started=time.perf_counter();self.rows={};self.lock=threading.Lock()
    @contextmanager
    def phase(self,name):
        start=time.perf_counter()
        try:yield
        finally:
            with self.lock:
                row=self.rows.setdefault(name,dict(seconds=0.,calls=0));row['seconds']+=time.perf_counter()-start;row['calls']+=1
    def save(self,folder,**extra):
        from .project import save_project
        save_project(Path(folder)/'performance.json',dict(wall_seconds=time.perf_counter()-self.started,phases=self.rows,memory=process_memory(),workers=workers(),scope='phase seconds may overlap under parallel execution',**extra))
