"""Assemble an offline research release from an explicit allowlist of public files."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "results/cold-start/reproduction.zip"


def build(output):
    for name in ["REPORT.md", "decision-pair/metrics.json", "learning/eval_manifest.json",
                 "replication/governance/evidence.zip", "replication/paired.csv", "episteme/store.zip", "review.md"]:
        if not (ROOT/"public/cold-start"/name).is_file():
            raise FileNotFoundError(f"Missing research deliverable: {name}")
    # Historical public execution modules, tracked schema, prior releases and dependencies.
    legacy = subprocess.check_output(["git","ls-files","-z","--","research","schema","public/environment.txt",
        "public/protocol.md","public/replay.py","public/tables","public/decision-atlas/study"],cwd=ROOT)
    files = {ROOT/p.decode("utf-8") for p in legacy.split(b"\0") if p}
    for directory in ["public/cold-start","research/cold_start","research/episteme_credit"]:
        files.update(p for p in (ROOT/directory).rglob("*") if p.is_file())
    files.update([ROOT/"RESEARCH_PLAN.md",ROOT/"README.md"])
    files = {p for p in files if "__pycache__" not in p.parts and p.suffix not in {".pyc",".tmp"}}
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary = output.with_suffix(".partial")
    manifest = []
    with ZipFile(temporary,"w",compression=ZIP_DEFLATED,compresslevel=5) as archive:
        for path in sorted(files):
            member = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            manifest.append(f"{hashlib.sha256(data).hexdigest()}  {member}")
            archive.writestr(member,data)
        archive.writestr("SHA256SUMS","\n".join(manifest)+"\n")
    temporary.replace(output)
    print(f"{len(manifest)} files, {output.stat().st_size:,} bytes: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    build(parser.parse_args().output)
