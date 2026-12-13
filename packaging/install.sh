#!/usr/bin/env bash
set -euo pipefail

# Installs Fukidashi Server from an unpacked release bundle into ~/.local.
# Safe to re-run for upgrades while the server is running (copy-then-rename).

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
app_dir="$data_home/fukidashi-server/app"
bin_dir="$HOME/.local/bin"
apps_dir="$data_home/applications"
icons_dir="$data_home/icons/hicolor/scalable/apps"

for req in fukidashi-server fukidashi-tray libwebgpu_dawn.so; do
  if [ ! -f "$script_dir/$req" ]; then
    echo "error: $req not found in $script_dir (run from the unpacked release folder)" >&2
    exit 1
  fi
done

mkdir -p "$app_dir" "$bin_dir" "$apps_dir" "$icons_dir"

install -m 755 "$script_dir/fukidashi-server" "$app_dir/.fukidashi-server.new"
mv -f "$app_dir/.fukidashi-server.new" "$app_dir/fukidashi-server"

install -m 755 "$script_dir/fukidashi-tray" "$app_dir/.fukidashi-tray.new"
mv -f "$app_dir/.fukidashi-tray.new" "$app_dir/fukidashi-tray"

install -m 755 "$script_dir/libwebgpu_dawn.so" "$app_dir/.libwebgpu_dawn.so.new"
mv -f "$app_dir/.libwebgpu_dawn.so.new" "$app_dir/libwebgpu_dawn.so"

for extra in config.example.toml INSTALL.txt LICENSE icon.svg uninstall.sh; do
  if [ -f "$script_dir/$extra" ]; then
    cp -f "$script_dir/$extra" "$app_dir/$extra"
  fi
done
if [ -f "$script_dir/assets/models/region-classifier.onnx" ]; then
  mkdir -p "$app_dir/assets/models"
  cp -f "$script_dir/assets/models/region-classifier.onnx" "$app_dir/assets/models/region-classifier.onnx"
fi
[ -f "$app_dir/uninstall.sh" ] && chmod 755 "$app_dir/uninstall.sh"

ln -sfn "$app_dir/fukidashi-server" "$bin_dir/fukidashi-server"
ln -sfn "$app_dir/fukidashi-tray" "$bin_dir/fukidashi-tray"

if [ -f "$script_dir/icon.svg" ]; then
  install -m 644 "$script_dir/icon.svg" "$icons_dir/fukidashi-server.svg"
fi

if [ -f "$script_dir/fukidashi-server.desktop" ]; then
  sed "s|^Exec=.*|Exec=$app_dir/fukidashi-server|" "$script_dir/fukidashi-server.desktop" > "$apps_dir/.fukidashi-server.desktop.new"
  chmod 644 "$apps_dir/.fukidashi-server.desktop.new"
  mv -f "$apps_dir/.fukidashi-server.desktop.new" "$apps_dir/fukidashi-server.desktop"
fi

echo "Installed Fukidashi Server to $app_dir"
echo "Run: fukidashi-server (or launch Fukidashi Server from your app menu)"
if [[ ":$PATH:" != *":$bin_dir:"* ]]; then
  echo "Note: $bin_dir is not in your PATH; add it or run $app_dir/fukidashi-server"
fi
