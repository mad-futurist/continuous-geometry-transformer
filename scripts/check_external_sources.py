"""Read small provenance files and HEAD-check datasets, never fetch full data."""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import urllib.request

SOURCES={
    "quickdraw":("googlecreativelab/quickdraw-dataset","LICENSE",
                 "https://storage.googleapis.com/quickdraw_dataset/full/raw/cat.ndjson"),
    "deepsvg":("alexandre01/deepsvg","LICENCE",
               "https://drive.google.com/file/d/10Zx4TB1-BEdWv1GbwcSUl2-uRFiqgUP1/view"),
    "sketchgraphs":("PrincetonLIPS/SketchGraphs","LICENSE",
                   "https://sketchgraphs.cs.princeton.edu/sequence/sg_t16_validation.npy")}

def get(url,method="GET"):
    request=urllib.request.Request(url,method=method,headers={"User-Agent":"CGT-research-provenance/0.1"})
    try:
        with urllib.request.urlopen(request,timeout=25) as response:
            data=response.read(32768).decode("utf-8",errors="replace") if method=="GET" else None
            return {"status":response.status,"final_url":response.url,
                    "content_length":response.headers.get("Content-Length"),"body":data}
    except Exception as error:
        return {"error":str(error),"url":url}

result={"checked_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"sources":{}}
for name,(repo,license_file,data_url) in SOURCES.items():
    commit=get(f"https://api.github.com/repos/{repo}/commits/master")
    if commit.get("body"):
        commit={"status":commit["status"],"sha":json.loads(commit["body"]).get("sha")}
    result["sources"][name]={"repository":repo,"commit":commit,
        "license":get(f"https://raw.githubusercontent.com/{repo}/master/{license_file}"),
        "dataset_head":get(data_url,"HEAD")}
path=Path("outputs/audit/external_sources.json")
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps({k:v["dataset_head"] for k,v in result["sources"].items()},indent=2))
