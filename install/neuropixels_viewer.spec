# PyInstaller recipe for Neuropixels Viewer (Windows, macOS and - for testing - Linux).
#
#   python -m PyInstaller --noconfirm --distpath dist --workpath build install/neuropixels_viewer.spec
#
# Windows: dist/NeuropixelsViewer/NeuropixelsViewer.exe   (folder, wrapped by Inno Setup)
# macOS:   dist/Neuropixels Viewer.app                     (wrapped into a .pkg by make_pkg.sh)
# Linux:   dist/NeuropixelsViewer/NeuropixelsViewer        (only used to test the recipe)
import os
import re
import sys
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent          # the repository folder
APP = "Neuropixels Viewer"
EXE_NAME = "NeuropixelsViewer"


def app_version():
    m = re.search(r'APP_VERSION\s*=\s*"([^"]*)"', (ROOT / "version.py").read_text())
    v = m.group(1) if m else "0.0.0"
    num = re.match(r"\d+(\.\d+){0,2}", v)
    return v, (num.group(0) if num else "0.0.0")


VERSION, VERSION_NUM = app_version()

a = Analysis(
    [str(ROOT / "npx_viewer.py")],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / "assets"), "assets")],
    hiddenimports=["npx_sorting", "npx_recorder", "npx_live", "npx_selftest", "npx_testdata", "npx_toothy",
                   "version", "zmq", "zmq.backend.cython", "scipy.signal", "scipy.io",
                   "scipy.ndimage"],
    excludes=["tkinter", "matplotlib", "PyQt5", "PyQt6", "PySide2", "IPython", "jupyter",
              "notebook", "pandas", "torch", "pyqtgraph.opengl", "OpenGL", "cupy"],
    noarchive=False,
)
pyz = PYZ(a.pure)

icon = None
if sys.platform == "win32":
    icon = str(ROOT / "assets" / "icon.ico")
elif sys.platform == "darwin":
    icon = str(ROOT / "assets" / "icon.icns")

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name=EXE_NAME,
    console=False,                  # windowed app (no console window)
    icon=icon,
    target_arch=os.environ.get("NPXV_TARGET_ARCH") or None,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name=EXE_NAME, upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{APP}.app",
        icon=icon,
        bundle_identifier="hu.pte.neuropixelsviewer",
        version=VERSION_NUM,
        info_plist={
            "CFBundleName": APP,
            "CFBundleDisplayName": APP,
            "CFBundleShortVersionString": VERSION_NUM,
            "CFBundleVersion": VERSION,
            "LSMinimumSystemVersion": "11.0",
            "NSHighResolutionCapable": True,
            "NSRequiresAquaSystemAppearance": False,
            "CFBundleDocumentTypes": [{
                "CFBundleTypeName": "Recording folder",
                "CFBundleTypeRole": "Viewer",
                "LSHandlerRank": "Alternate",
                "LSItemContentTypes": ["public.folder", "public.data"],
            }],
            "NSLocalNetworkUsageDescription":
                "Neuropixels Viewer talks to Open Ephys on this computer or your lab network "
                "for live traces and recording control.",
        },
    )
