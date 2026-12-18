"""Cross-check persisted predictions, counts, protocol and checkpoint replay."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from cgt.decoding import true_edges
from cgt.metrics import f1

root=Path("outputs/experiment01")
truth={}
for split in ("val","iid","gap","composition","family","context"):
    truth[split]=[]
    for path in sorted((root/"datasets"/split).glob("*.npz")):
        z=np.load(path)
        truth[split].append((true_edges(z["target"]),z["same"]))
checked=0; differences={}
for path in sorted((root/"runs").glob("*.json")):
    bundle=json.loads(path.read_text(encoding="utf-8"))
    for split,values in bundle["details"].items():
        for decoder,value in values.items():
            tp=fp=fn=0
            for idx,(edges,row) in enumerate(zip(value["pr"]["predictions"],value["rows"])):
                pred=set(map(tuple,edges)); expected,same=truth[split][idx]
                nodes=[i for e in pred for i in e]
                assert len(nodes)==len(set(nodes))
                assert all(i<j and not same[i,j] for i,j in pred)
                t,p,n=len(pred&expected),len(pred-expected),len(expected-pred)
                assert (t,p,n)==(row["tp"],row["fp"],row["fn"])
                tp+=t; fp+=p; fn+=n; checked+=1
            aggregate=next(r for r in bundle["summary"] if r["split"]==split and r["decoder"]==decoder)
            assert (tp,fp,fn)==tuple(aggregate[k] for k in ("tp","fp","fn"))
            np.testing.assert_allclose(f1(tp,fp,fn),aggregate["micro_f1"],atol=1e-14)
    if bundle["model"] in ("cgt","transformer"):
        row=next(r for r in bundle["summary"] if r["split"]=="composition" and r["decoder"]=="matching")
        differences[bundle["model"],bundle["seed"]]=row["micro_f1"]
primary=json.loads((root/"primary_result.json").read_text())
per_seed=[differences["cgt",s]-differences["transformer",s] for s in range(42,47)]
np.testing.assert_allclose(per_seed,primary["per_seed"],atol=1e-14)
np.testing.assert_allclose(np.mean(per_seed),primary["mean_difference"],atol=1e-14)
replay=json.loads(Path("outputs/evaluate_cgt42_replay.json").read_text(encoding="utf-8-sig"))
np.testing.assert_allclose(replay["micro_f1"],differences["cgt",42],atol=1e-14)
frozen=json.loads((root/"frozen_protocol.json").read_text())
assert hashlib.sha256((root/"frozen_protocol.json").read_bytes()).hexdigest()==(root/"frozen_protocol.sha256").read_text().strip()
amendment=json.loads((root/"protocol_amendment.json").read_text())
for path,sha in amendment["approved_final_source_hashes"].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha,path
for path in amendment["changed_files"]:
    content=(root/"frozen_source_snapshot"/Path(path).name).read_bytes()
    assert hashlib.sha256(content).hexdigest()==frozen["source_hashes"][path]
assert "16 passed" in Path("outputs/tests.log").read_text(encoding="utf-8-sig")
starter=json.loads(Path("outputs/audit/starter_audit.json").read_text())
assert len(starter["comparisons"])==45
assert all(v["unchanged"] for v in starter["source_files"].values())
result={"status":"passed","prediction_scene_decoder_checks":checked,
        "primary_difference_recomputed":float(np.mean(per_seed)),
        "checkpoint_cgt42_replay_exact_f1":True,"frozen_source_and_amendment_hashes":True,
        "starter_files_unchanged":len(starter["source_files"]),"pilot_metric_comparisons":45,
        "pytest_passed":16}
(root/"validation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
