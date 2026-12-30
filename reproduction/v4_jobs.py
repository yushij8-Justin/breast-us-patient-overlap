"""Single-threaded independent tasks, with no shared fit state."""
from v4_env import F,R,PYTHON,task_root,checks
import subprocess

def batch(commands):
    processes=[subprocess.Popen([PYTHON,'-B',str(F/command[0]),*command[1:]],cwd=R) for command in commands]
    codes=[p.wait() for p in processes]
    if any(codes):raise RuntimeError('One or more independent tasks failed; no summary published.')
def features(key):
    batch([['v4_features.py',key,*items] for items in (
        ['BUS-BRA_primary','SMC-LUD_strict','SMC-LUD_hog'],
        ['SMC-LUD_primary','BUS-BRA_strict','BUS-BRA_hog'],
        ['BUS-BRA_old300','BUS-BRA_old391','BUS-BRA_crop','SMC-LUD_crop'])])
def fits(key):
    root=task_root(key)
    assert not any((root/'predictions').iterdir())
    batch([['v4_fit.py',key,'check']])
    checks(root)
    batch([['v4_fit.py',key,str(worker),'4'] for worker in range(4)])
