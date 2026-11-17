#!/bin/bash
# Removes Neuropixels Viewer (program, its Python and the app). Recordings are not touched.
APPSUP="$HOME/Library/Application Support/NeuropixelsViewer"
APP="$HOME/Applications/Neuropixels Viewer.app"
echo "This removes Neuropixels Viewer: the app, its own Python and its settings."
echo "Your recordings and any other Python/conda installation are not touched."
echo
read -r -p "Uninstall Neuropixels Viewer? [y/N] " ans
case "$ans" in
    [yY]*) ;;
    *) echo "Nothing removed."; exit 0 ;;
esac
rm -rf "$APP" "$APPSUP"
rm -f "$HOME/Library/Preferences/com.pte.NeuropixelsViewer.plist"
echo "Done. You can close this window."
