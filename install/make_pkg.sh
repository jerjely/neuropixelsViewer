#!/bin/bash
# Wrap the PyInstaller app into a macOS installer package that puts it in /Applications.
#   bash install/make_pkg.sh <version> <label>      e.g.  1.2.0 AppleSilicon
# Expects dist/Neuropixels Viewer.app, writes dist/NeuropixelsViewer-<version>-macOS-<label>.pkg
set -euo pipefail
VERSION="$1"
LABEL="$2"
APP="dist/Neuropixels Viewer.app"
OUT="dist/NeuropixelsViewer-${VERSION}-macOS-${LABEL}.pkg"
ID="hu.pte.neuropixelsviewer"
[ -d "$APP" ] || { echo "missing $APP"; exit 1; }

STAGE="$(mktemp -d)"
mkdir -p "$STAGE/root/Applications"
ditto "$APP" "$STAGE/root/Applications/Neuropixels Viewer.app"

# never let the installer "relocate" the app into some other copy with the same bundle id
pkgbuild --analyze --root "$STAGE/root" "$STAGE/component.plist"
plutil -replace 0.BundleIsRelocatable -bool NO "$STAGE/component.plist"
plutil -replace 0.BundleIsVersionChecked -bool NO "$STAGE/component.plist"

# numeric part of the version for the package receipt (1.2.0-rc1 -> 1.2.0)
PKGVER="$(echo "$VERSION" | grep -Eo '^[0-9]+(\.[0-9]+){0,2}' || echo 0.0.0)"
pkgbuild --root "$STAGE/root" --component-plist "$STAGE/component.plist" \
         --identifier "$ID" --version "$PKGVER" --install-location / \
         "$STAGE/app.pkg"

cat > "$STAGE/distribution.xml" <<XML
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
    <title>Neuropixels Viewer ${VERSION}</title>
    <options customize="never" require-scripts="false" hostArchitectures="$( [ "$LABEL" = "Intel" ] && echo "x86_64,arm64" || echo "arm64" )"/>
    <domains enable_localSystem="true"/>
    <volume-check><allowed-os-versions><os-version min="11.0"/></allowed-os-versions></volume-check>
    <choices-outline><line choice="default"><line choice="${ID}"/></line></choices-outline>
    <choice id="default"/>
    <choice id="${ID}" visible="false"><pkg-ref id="${ID}"/></choice>
    <pkg-ref id="${ID}" version="${PKGVER}" onConclusion="none">app.pkg</pkg-ref>
</installer-gui-script>
XML
productbuild --distribution "$STAGE/distribution.xml" --package-path "$STAGE" "$OUT"
rm -rf "$STAGE"
ls -l "$OUT"
