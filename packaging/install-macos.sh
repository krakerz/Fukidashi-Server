#!/usr/bin/env bash
set -euo pipefail

# Installs Fukidashi Server from an unpacked macOS release bundle into
# ~/Library/Application Support/fukidashi-server/app and symlinks ~/.local/bin.
# Safe to re-run for upgrades while the server is running (copy-then-rename).

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
app_dir="$HOME/Library/Application Support/fukidashi-server/app"
bin_dir="$HOME/.local/bin"

for req in fukidashi-server fukidashi-tray libwebgpu_dawn.dylib; do
  if [ ! -f "$script_dir/$req" ]; then
    echo "error: $req not found in $script_dir (run from the unpacked release folder)" >&2
    exit 1
  fi
done

mkdir -p "$app_dir" "$bin_dir"

for bin in fukidashi-server fukidashi-tray libwebgpu_dawn.dylib; do
  install -m 755 "$script_dir/$bin" "$app_dir/.$bin.new"
  xattr -d com.apple.quarantine "$app_dir/.$bin.new" 2>/dev/null || true
  codesign --force --sign - "$app_dir/.$bin.new" 2>/dev/null || true
  mv -f "$app_dir/.$bin.new" "$app_dir/$bin"
done

for extra in config.example.toml INSTALL.txt LICENSE icon.svg uninstall.sh; do
  if [ -f "$script_dir/$extra" ]; then
    cp -f "$script_dir/$extra" "$app_dir/$extra"
  fi
done

if [ -d "$script_dir/licenses" ]; then
  mkdir -p "$app_dir/licenses"
  for f in "$script_dir/licenses"/OFL-*.txt; do
    [ -f "$f" ] && cp -f "$f" "$app_dir/licenses/"
  done
fi

if [ -f "$script_dir/assets/models/region-classifier.onnx" ]; then
  mkdir -p "$app_dir/assets/models"
  cp -f "$script_dir/assets/models/region-classifier.onnx" "$app_dir/assets/models/region-classifier.onnx"
fi
[ -f "$app_dir/uninstall.sh" ] && chmod 755 "$app_dir/uninstall.sh"

ln -sfn "$app_dir/fukidashi-server" "$bin_dir/fukidashi-server"
ln -sfn "$app_dir/fukidashi-tray" "$bin_dir/fukidashi-tray"

echo "Installed Fukidashi Server to $app_dir"
echo "Run: fukidashi-server (or fukidashi-tray for the menu-bar icon)"
if [[ ":$PATH:" != *":$bin_dir:"* ]]; then
  echo "Note: $bin_dir is not in your PATH; add it or run \"$app_dir/fukidashi-server\""
fi
