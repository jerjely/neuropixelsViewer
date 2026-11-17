"""Write version.py for a build and print the version (used by the release workflow).

    python install/ci_version.py 1.2.0      -> APP_VERSION = "1.2.0"
    python install/ci_version.py v1.2.0     -> same (a leading v is dropped)
    python install/ci_version.py            -> "0.0.0-dev" (test build)
"""
import os
import re
import sys
from pathlib import Path

raw = (sys.argv[1] if len(sys.argv) > 1 else "").strip()
v = raw[1:] if raw[:1] in ("v", "V") else raw
if not v:
    v = "0.0.0-dev"
if not re.fullmatch(r"\d+\.\d+(\.\d+)?([-.+][0-9A-Za-z.\-]+)?", v):
    sys.exit(f"'{raw}' is not a version number like 1.2.0")
root = Path(__file__).resolve().parent.parent
(root / "version.py").write_text(
    "# Written by the release build from the version tag (v1.2.3 -> \"1.2.3\").\n"
    f'APP_VERSION = "{v}"\n')
out = os.environ.get("GITHUB_OUTPUT")
if out:
    with open(out, "a") as f:
        f.write(f"version={v}\n")
print(v)
