#!/usr/bin/env bash
set -euo pipefail

# Removes the binaries, symlinks, and LaunchAgent installed by install-macos.sh
# or the menu-bar tray's "Start with system" option.
# Keeps config, models, logs, and cache intact.

app_dir="$HOME/Library/Application Support/fukidashi-server/app"
bin_dir="$HOME/.local/bin"
plist="$HOME/Library/LaunchAgents/rie_zel.fukidashi-server.plist"

if [ -f "$plist" ]; then
  launchctl bootout "gui/$(id -u)" "$plist" 2>/dev/null || true
  rm -f "$plist"
fi

rm -f "$bin_dir/fukidashi-server" "$bin_dir/fukidashi-tray"
rm -rf "$app_dir"

echo "Uninstalled Fukidashi Server."
echo "User data was kept in:"
echo "  ~/Library/Application Support/fukidashi-server"
echo "  ~/Library/Caches/fukidashi-server"
