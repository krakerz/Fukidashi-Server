#!/usr/bin/env bash
set -euo pipefail

# Removes the binaries, symlinks, desktop entry, and icon installed by install.sh.
# Keeps config (~/.config/fukidashi-server), models, logs, and cache intact.

data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
app_dir="$data_home/fukidashi-server/app"
bin_dir="$HOME/.local/bin"
apps_dir="$data_home/applications"
icons_dir="$data_home/icons/hicolor/scalable/apps"

rm -f "$bin_dir/fukidashi-server" "$bin_dir/fukidashi-tray"
rm -f "$apps_dir/fukidashi-server.desktop"
rm -f "$icons_dir/fukidashi-server.svg"
rm -rf "$app_dir"

echo "Uninstalled Fukidashi Server (config, models, logs, and cache were kept)."
