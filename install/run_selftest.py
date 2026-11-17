"""Run the self-test of a built Neuropixels Viewer and fail the build if it fails.

    python install/run_selftest.py <path to the built app's executable>
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

exe = Path(sys.argv[1]).resolve()
if not exe.exists():
    sys.exit(f"built app not found: {exe}")
report = Path(tempfile.gettempdir()) / "npxv_selftest_report.txt"
report.unlink(missing_ok=True)
env = dict(os.environ)
env.setdefault("QT_QPA_PLATFORM", "offscreen")
# run from a neutral folder, so nothing from the source tree can be picked up
try:
    p = subprocess.run([str(exe), "--selftest", str(report)], env=env,
                       cwd=tempfile.gettempdir(), timeout=900)
    code = p.returncode
except subprocess.TimeoutExpired:
    code = "timeout (15 min)"
print(report.read_text(encoding="utf-8") if report.exists() else "(no self-test report written)")
if code != 0:
    sys.exit(f"Self-test of the built app FAILED (exit code {code})")
print("Self-test of the built app passed.")
