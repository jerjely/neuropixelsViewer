#!/bin/bash
# Neuropixels Viewer - install from source on macOS (for development; normal users take the
# .pkg installer from the Releases page).
# Double-click this file. If macOS says it can't be opened, right-click it -> Open -> Open.
# Uses a bundled Python from python/ if present (offline folder), otherwise Python 3.10+
# from conda / python.org / Homebrew, in its own virtual environment.

cd "$(dirname "$0")" || exit 1
SRC="$(pwd)"
APPSUP="$HOME/Library/Application Support/NeuropixelsViewer"
APPDIR="$HOME/Applications"
APP="$APPDIR/Neuropixels Viewer.app"

fail() {
    echo
    echo "Installation did NOT finish: $1"
    echo "Take a screenshot of this window if you need help."
    echo
    read -r -p "Press Enter to close..." _
    exit 1
}

echo "============================================"
echo "  Neuropixels Viewer - installer (macOS)"
echo "============================================"
echo

[ -f "$SRC/npx_viewer.py" ] || fail "program files not found next to Install.command (unzip the whole folder first)."

# ---------- which Mac? ----------
ARCH="$(uname -m)"
if [ "$(sysctl -in sysctl.proc_translated 2>/dev/null)" = "1" ]; then ARCH="arm64"; fi   # Terminal under Rosetta
case "$ARCH" in
    arm64)  PYTAR="$SRC/python/python-arm64.tar.gz";  CHIP="Apple Silicon" ;;
    x86_64) PYTAR="$SRC/python/python-x86_64.tar.gz"; CHIP="Intel" ;;
    *) fail "unsupported processor type: $ARCH" ;;
esac
OSVER="$(sw_vers -productVersion 2>/dev/null || echo 0)"
OSMAJ="${OSVER%%.*}"
echo "macOS $OSVER on $CHIP"
if [ "${OSMAJ:-0}" -lt 11 ] 2>/dev/null; then
    fail "macOS 11 (Big Sur) or newer is needed."
fi
echo

# ---------- Python ----------
mkdir -p "$APPSUP" || fail "cannot create $APPSUP"
rm -rf "$APPSUP/python" "$APPSUP/venv"
if [ -f "$PYTAR" ]; then
    echo "[1/4] Installing the program's own Python (does not touch any other Python/conda)..."
    tar -xzf "$PYTAR" -C "$APPSUP" || fail "could not unpack Python."
    xattr -dr com.apple.quarantine "$APPSUP" 2>/dev/null
    PY="$APPSUP/python/bin/python3"
    PYLINK="python/bin/python3"
else
    echo "[1/4] Creating the program's own Python environment..."
    BASE=""
    for c in "${CONDA_PREFIX:-}/bin/python3" "$HOME/miniconda3/bin/python3" "$HOME/anaconda3/bin/python3" \
             "/opt/homebrew/bin/python3" "/usr/local/bin/python3" "$(command -v python3 || true)"; do
        if [ -x "$c" ] && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
            BASE="$c"; break
        fi
    done
    [ -n "$BASE" ] || fail "no Python 3.10 or newer found - install Miniconda or Python from python.org first."
    "$BASE" -m venv "$APPSUP/venv" || fail "could not create the Python environment."
    PY="$APPSUP/venv/bin/python3"
    PYLINK="venv/bin/python3"
fi
"$PY" -c "import sys; print('      Python', sys.version.split()[0])" || fail "Python does not run on this Mac."
echo

# ---------- packages ----------
echo "[2/4] Installing packages from the installer folder (no internet needed)..."
if [ ! -d "$SRC/wheels" ] || ! "$PY" -m pip install --no-index --find-links "$SRC/wheels" -r "$SRC/requirements.txt" \
        --disable-pip-version-check --no-warn-script-location -q; then
    echo
    echo "The bundled packages do not fit this Mac - trying the internet instead..."
    "$PY" -m pip install -r "$SRC/requirements.txt" --disable-pip-version-check \
        --no-warn-script-location -q || fail "installing the Python packages failed."
fi
"$PY" -c "import numpy, scipy, pyqtgraph, zmq, PySide6.QtWidgets as w, PySide6; print('      Packages OK (Qt', PySide6.__version__ + ')')" \
    || fail "the packages were installed but cannot be loaded."
xattr -dr com.apple.quarantine "$APPSUP" 2>/dev/null
echo

# ---------- program files ----------
echo "[3/4] Copying the program..."
for f in npx_viewer.py npx_sorting.py npx_recorder.py npx_live.py npx_toothy.py npx_selftest.py npx_testdata.py \
         version.py requirements.txt README.md Uninstall.command; do
    cp -f "$SRC/$f" "$APPSUP/" || fail "could not copy $f"
done
mkdir -p "$APPSUP/assets" || fail "could not create $APPSUP/assets"
cp -f "$SRC"/assets/* "$APPSUP/assets/" || fail "could not copy the icons"
chmod +x "$APPSUP/Uninstall.command"
# a named link to Python, so the menu bar / Activity Monitor say "Neuropixels Viewer"
ln -sf "$PYLINK" "$APPSUP/Neuropixels Viewer"
echo

# ---------- app bundle ----------
echo "[4/4] Creating 'Neuropixels Viewer' in $APPDIR ..."
mkdir -p "$APPDIR"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" || fail "cannot create the app."
cp -f "$SRC/assets/icon.icns" "$APP/Contents/Resources/npx_viewer.icns"
cat > "$APP/Contents/MacOS/NeuropixelsViewer" <<'LAUNCH'
#!/bin/bash
APPSUP="$HOME/Library/Application Support/NeuropixelsViewer"
PY="$APPSUP/Neuropixels Viewer"
[ -x "$PY" ] || PY="$APPSUP/venv/bin/python3"
[ -x "$PY" ] || PY="$APPSUP/python/bin/python3"
if [ ! -x "$PY" ]; then
    osascript -e 'display alert "Neuropixels Viewer is not installed correctly" message "Run Install.command again."'
    exit 1
fi
exec "$PY" "$APPSUP/npx_viewer.py" "$@"
LAUNCH
chmod +x "$APP/Contents/MacOS/NeuropixelsViewer"
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Neuropixels Viewer</string>
    <key>CFBundleDisplayName</key><string>Neuropixels Viewer</string>
    <key>CFBundleIdentifier</key><string>hu.pte.neuropixelsviewer</string>
    <key>CFBundleVersion</key><string>1.0</string>
    <key>CFBundleShortVersionString</key><string>1.0</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleExecutable</key><string>NeuropixelsViewer</string>
    <key>CFBundleIconFile</key><string>npx_viewer</string>
    <key>LSMinimumSystemVersion</key><string>11.0</string>
    <key>NSHighResolutionCapable</key><true/>
    <key>CFBundleDocumentTypes</key>
    <array>
        <dict>
            <key>CFBundleTypeName</key><string>Recording folder</string>
            <key>CFBundleTypeRole</key><string>Viewer</string>
            <key>LSHandlerRank</key><string>Alternate</string>
            <key>LSItemContentTypes</key>
            <array><string>public.folder</string><string>public.data</string></array>
        </dict>
    </array>
</dict>
</plist>
PLIST
touch "$APP"
LSREG="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
[ -x "$LSREG" ] && "$LSREG" -f "$APP" >/dev/null 2>&1

echo
echo "============================================"
echo "  Done! 'Neuropixels Viewer' is in your"
echo "  Applications folder (also in Launchpad and"
echo "  Spotlight). Drag it to the Dock if you like,"
echo "  and drop recording folders onto its icon."
echo "============================================"
echo
read -r -p "Start Neuropixels Viewer now? [Y/n] " ans
case "$ans" in
    [nN]*) ;;
    *) open "$APP" ;;
esac
echo "You can close this window."
