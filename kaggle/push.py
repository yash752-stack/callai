"""Zip the source, version the callai-src dataset, rebuild and push the notebook.

    python kaggle/push.py            # everything
    python kaggle/push.py --no-run   # dataset only
"""

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAG = ROOT / "kaggle"
FILES = ["app.py", "scripts/run_batch.py"] + [str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "products").rglob("*.yaml")]


def zip_src() -> Path:
    out = KAG / "src_dataset" / "callai-src.zip"
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in FILES + [f"callai/{p.name}" for p in (ROOT / "callai").glob("*.py")]:
            z.write(ROOT / rel, rel)
        z.write(KAG / "src_dataset" / "manifest.json", "manifest.json")
        print("zipped", len(z.namelist()), "files")
    return out


def run(cmd, cwd):
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-run", action="store_true")
    ap.add_argument("-m", default="update")
    a = ap.parse_args()
    zip_src()
    run(["kaggle", "datasets", "version", "-p", ".", "-m", a.m], cwd=KAG / "src_dataset")
    run([sys.executable, "build_notebook.py"], cwd=KAG)
    if not a.no_run:
        run(["kaggle", "kernels", "push", "-p", "."], cwd=KAG)
