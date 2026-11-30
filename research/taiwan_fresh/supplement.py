"""Bind the portable code snapshot, blind SHAP values and operational receipts to review."""
import io
import zipfile
from research.taiwan.prepare import ROOT, DATA, digest
from research.taiwan.seal import write_once
from research.taiwan_fresh.custody import STORE, files, load, stamp, verify_files


SNAPSHOT = DATA/"fresh/code.zip"
EXTRAS = STORE/"extra_blind_files.json"


def build():
    if (DATA/"fresh/y.csv").exists():
        raise ValueError("Create the blind supplement before outcome release")
    scripts = sorted((ROOT/"research/taiwan_fresh").glob("*.py"))
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,"w") as archive:
        for path in scripts:
            info=zipfile.ZipInfo(path.relative_to(ROOT).as_posix(),(2026,1,1,0,0,0))
            archive.writestr(info,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    write_once(SNAPSHOT,stream.getvalue())
    return stamp(EXTRAS,files=files([SNAPSHOT, STORE/"shap_full_blind.npz",STORE/"shap_full_booster.txt",
                     STORE/"shap_full_metadata.json",STORE/"public_preflight.json",STORE/"operations.json",
                     STORE/"example_request.json",STORE/"operational_status.csv"]))


def verify_supplement():
    verify_files(EXTRAS)
    if load(STORE/"release_review.json").get("extra_sha256")!=digest(EXTRAS):
        raise ValueError("Blind supplementary files differ from independently approved hashes")


if __name__=="__main__":
    build()
