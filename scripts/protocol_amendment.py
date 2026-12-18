"""Record two non-statistical output/provenance fixes after protocol freeze."""
import hashlib
import json
from pathlib import Path
import time

out=Path("outputs/experiment01")
frozen=json.loads((out/"frozen_protocol.json").read_text())
sources={str(p).replace("\\","/"):hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sorted(Path("src/cgt").glob("*.py"))}
changed={p for p in sources if sources[p]!=frozen["source_hashes"].get(p)}
assert changed<={"src/cgt/training.py","src/cgt/cli.py"},changed
snapshot=out/"frozen_source_snapshot"; snapshot.mkdir(exist_ok=True)
for path in changed:
    text=Path(path).read_text(encoding="utf-8")
    if path.endswith("training.py"):
        text=text.replace('(directory/"training.json")','(directory.parent.parent/f"{kind}_{seed}_training.json")')
    else:
        block='''        approved=old["source_hashes"]
        amendment=out/"protocol_amendment.json"
        if amendment.exists():
            approved=json.loads(amendment.read_text(encoding="utf-8"))["approved_final_source_hashes"]
        if sources!=approved:
            raise RuntimeError("Source/protocol mismatch: use a new output directory or document and rerun affected results")
'''
        assert block in text
        text=text.replace(block,"")
    content=text.encode("utf-8")
    assert hashlib.sha256(content).hexdigest()==frozen["source_hashes"][path],path
    (snapshot/Path(path).name).write_bytes(content)
result={"created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
        "changes":["training JSON moved next to its checkpoint to avoid control/primary name collisions",
                   "resume rejects undocumented source changes before cached test results can be reused"],
        "statistical_effect":"none: no forward, objective, optimizer, data or evaluation changes",
        "changed_files":sorted(changed),"approved_final_source_hashes":sources,
        "original_code":"original differing files in frozen_source_snapshot, verified against original protocol hashes"}
(out/"protocol_amendment.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print("Amendment:",sorted(changed))
