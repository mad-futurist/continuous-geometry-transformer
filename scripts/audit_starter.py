"""Verify archive preservation and compare reproduced pilot metrics by seed."""
from pathlib import Path
import hashlib
import json
import re
import zipfile

root=Path(__file__).resolve().parents[1]
archive=Path.home()/"Downloads"/"CGT_starter.zip"
checks={}
with zipfile.ZipFile(archive) as z:
    for name in z.namelist():
        if name.startswith("starter/"):
            a,b=z.read(name),(root/name).read_bytes()
            checks[name]={"unchanged":a==b,"sha256":hashlib.sha256(b).hexdigest()}
assert all(v["unchanged"] for v in checks.values())
def parse(path):
    rows=[]; split=""
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith(("validation","split 10000")): split="val"
        if line.startswith(("IID","split 20000")): split="iid"
        if line.startswith(("large","split 30000")): split="gap"
        m=re.search(r"^(\w+) threshold ([^ ]+) microF1 ([^ ]+) exact_scene ([^ ]+)",line)
        if m: rows.append({"split":split,"model":m[1],"threshold":float(m[2]),"f1":float(m[3]),"exact":float(m[4])})
    return rows
comparisons=[]
for seed in (42,43,44):
    suffix="" if seed==42 else str(seed)
    for old,new in ((f"results{suffix}.txt",f"pilot{seed}_reproduced.txt"),
                    (f"neural{suffix}.txt",f"neural{seed}_reproduced.txt")):
        if not (root/"outputs/audit"/new).exists(): continue
        for a,b in zip(parse(root/"starter"/old),parse(root/"outputs/audit"/new)):
            comparisons.append({"seed":seed,"original":a,"reproduced":b,"f1_delta":b["f1"]-a["f1"]})
result={"source_files":checks,"comparisons":comparisons,
        "note":"Python 3.13.7 / Windows vs stated Python 3.12.16 pilot; same numpy/scipy/sklearn/torch versions. No claim of bitwise neural reproducibility."}
(root/"outputs/audit/starter_audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print("unchanged",len(checks),"metrics compared",len(comparisons))
