"""Bundle exact observations, all local weights and predictions for replay."""
import hashlib
from pathlib import Path
import zipfile

destination=Path("outputs/experiment01_artifacts.zip")
roots=[Path(p) for p in ("src/cgt","configs","tests","scripts","starter","research",
                        "outputs/experiment01","outputs/audit")]
files={p for root in roots for p in root.rglob("*") if p.is_file()
       and "__pycache__" not in p.parts and "pilot_copy" not in p.parts}
files.update(Path(p) for p in ("README.md",".gitattributes",".gitignore","pyproject.toml","requirements-lock.txt",
                              "CGT_prompt.md","EXPERIMENT_REQUEST.md","outputs/tests.log",
                              "outputs/experiment01_run.log","outputs/experiment01_controls.log"))
with zipfile.ZipFile(destination,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
    for path in sorted(files): archive.write(path,path.as_posix())
with zipfile.ZipFile(destination,"r") as archive:
    assert archive.testzip() is None
digest=hashlib.sha256(destination.read_bytes()).hexdigest()
destination.with_suffix(".zip.sha256").write_text(digest+"\n",encoding="ascii")
print(destination,round(destination.stat().st_size/1024**2,1),"MiB",digest)
