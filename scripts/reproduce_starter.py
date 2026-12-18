"""Re-execute archived pilots in a copy; never overwrite starter logs."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

parser=argparse.ArgumentParser()
parser.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
out=root/"outputs/audit"
copy=out/"pilot_copy"; copy.mkdir(parents=True,exist_ok=True)
for path in (root/"starter").glob("*.py"): shutil.copyfile(path,copy/path.name)
for seed in args.seeds:
    env={**os.environ,"SEED":str(seed),"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"2"}
    for script,kind in (("pilot.py","pilot"),("cgt.py","neural")):
        with (out/f"{kind}{seed}_reproduced.txt").open("w",encoding="utf-8") as file:
            subprocess.run([sys.executable,"-u",str(copy/script)],stdout=file,stderr=subprocess.STDOUT,
                           env=env,cwd=root,check=True)
    print("reproduced",seed,flush=True)
subprocess.run([sys.executable,str(root/"scripts/audit_starter.py")],cwd=root,check=True)
