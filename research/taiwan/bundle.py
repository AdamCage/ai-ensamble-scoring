"""Package only replay inputs and Taiwan results; exclude credentials, private billing state and live locks."""
import json
import sqlite3
import tempfile
import zipfile
from pathlib import Path

from .prepare import DATA, OUT, ROOT, SCHEMA, digest
from .seal import verify


def build():
    frozen=verify(require_release=True)
    if not (OUT/"REPORT.html").is_file() or not (OUT/"post_release_review.json").is_file():
        raise ValueError("Final report and independent post-review required before packaging")
    destination=OUT.parent/"taiwan-offline.zip"
    files=set()
    for folder in (DATA,OUT,SCHEMA):
        for path in folder.rglob("*"):
            if (not path.is_file() or path.name.startswith("private_") or path.name.startswith(".")
                    or path.suffix in {".lock",".log"} or ".sqlite3" in path.name or path.name=="code.zip"):
                continue
            files.add(path)
    files.update(ROOT/name for name in frozen["files"] if name.startswith("research/"))
    files.update([ROOT/"RESEARCH_PLAN.md",ROOT/"AGENTS.md",*sorted((ROOT/".codex/agents").glob("*.toml"))])
    manifest={}
    with tempfile.TemporaryDirectory(prefix="uci350-bundle-") as tmp:
        db_copy=Path(tmp)/"attempts.sqlite3"
        with sqlite3.connect((OUT/"llm/attempts.sqlite3").resolve().as_uri()+"?mode=ro",uri=True) as db, sqlite3.connect(db_copy) as backup:
            db.backup(backup)
        tmp_dest=destination.with_suffix(".tmp")
        with zipfile.ZipFile(tmp_dest,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as zip_file:
            # Keep the signed code snapshot as well as readable script files.
            files.add(DATA/"sealed/code.zip")
            for path in sorted(files):
                name=path.relative_to(ROOT).as_posix()
                zip_file.write(path,name)
                manifest[name]={"bytes":path.stat().st_size,"sha256":digest(path)}
            name="results/taiwan/llm/attempts.sqlite3"
            zip_file.write(db_copy,name)
            manifest[name]={"bytes":db_copy.stat().st_size,"sha256":digest(db_copy)}
            zip_file.writestr("CONTENTS.json",json.dumps(manifest,ensure_ascii=False,indent=2))
        with zipfile.ZipFile(tmp_dest) as zipped:
            damaged=zipped.testzip()
            if damaged or len(zipped.namelist())!=len(manifest)+1:
                raise ValueError(f"Package verification failed: {damaged}")
        tmp_dest.replace(destination)
    print({"files":len(manifest),"size":destination.stat().st_size,"sha256":digest(destination)})


if __name__=="__main__":
    build()
