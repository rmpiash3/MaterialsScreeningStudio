"""
prefetch_models.py - download the MACE model files into ./models so the installed
program works offline on the customer's PC (no first-run download).

Run automatically by build_and_package.bat; safe to run manually:
    .build_venv\\Scripts\\python.exe prefetch_models.py
Failures are not fatal: the app then downloads the model on first use.
"""

import glob
import json
import os
import shutil
import sys

# default model + its fallback; the other models download on first use
MODELS = ["medium-mpa-0", "medium"]


def _download(name):
    try:
        from mace.calculators.foundations_models import download_mace_mp_checkpoint
        return download_mace_mp_checkpoint(name)
    except ImportError:
        pass
    from mace.calculators import mace_mp
    mace_mp(model=name, device="cpu", default_dtype="float64")
    cache = os.path.join(os.path.expanduser("~"), ".cache", "mace")
    files = sorted(glob.glob(os.path.join(cache, "*")), key=os.path.getmtime)
    if not files:
        raise RuntimeError("model cache is empty")
    return files[-1]


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.json")
    manifest = {}
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as fh:
                manifest = json.load(fh)
        except (OSError, ValueError):
            manifest = {}
    for name in MODELS:
        try:
            src = _download(name)
            fname = os.path.basename(src)
            dst = os.path.join(out_dir, fname)
            if os.path.abspath(src) != os.path.abspath(dst):
                shutil.copy2(src, dst)
            manifest[name] = fname
            print(f"[OK] {name} -> models/{fname} ({os.path.getsize(dst) / 1e6:.1f} MB)")
        except Exception as exc:  # network / unknown model name
            print(f"[WARN] could not prefetch '{name}': {exc}")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
