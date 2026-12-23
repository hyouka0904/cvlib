"""Collect the files of a release: the wheel with the built GUI, the installers and ``latest.json``.

    python packaging/make_release.py OUT_DIR [--tag v0.2.0]

Build the GUI first (``npm run build`` in ``web/``). ``--tag`` checks that the version of the code is the tag's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEEDED = ("cvlib/server/static/index.html", "cvlib/share/benchmarks/paper.yaml",
          "cvlib/share/configs/recipes/yolox_s_coco.yaml", "cvlib/app/start.html")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--tag")
    args = p.parse_args()
    version = re.search(r'__version__ = "([^"]+)"', (ROOT / "cvlib" / "__init__.py").read_text(encoding="utf-8"))[1]
    if args.tag and args.tag != f"v{version}":
        print(f"error: the tag is {args.tag}, but cvlib/__init__.py says {version}", file=sys.stderr)
        return 1
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        print(f"error: {out} is not empty", file=sys.stderr)
        return 1
    shutil.rmtree(ROOT / "build" / "lib", ignore_errors=True)  # of an earlier build; its files would get into the wheel
    subprocess.run(["uv", "build", "--wheel", "-o", str(out)], cwd=ROOT, check=True)
    wheel = next(out.glob("*.whl"))
    with zipfile.ZipFile(wheel) as z:
        missing = sorted(set(NEEDED) - set(z.namelist()))
    if missing:
        print(f"error: the wheel lacks {', '.join(missing)}", file=sys.stderr)
        return 1
    (out / ".gitignore").unlink(missing_ok=True)  # written by uv
    shutil.copy(ROOT / "cvlib" / "selfinstall.py", out / "installer.py")
    for name in ("install.sh", "install.ps1"):
        shutil.copy(ROOT / name, out)
    (out / "latest.json").write_text(json.dumps({
        "version": version, "wheel": wheel.name, "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest()}, indent=2),
        encoding="utf-8")
    print(f"cvlib {version}: " + ", ".join(sorted(f.name for f in out.iterdir())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
