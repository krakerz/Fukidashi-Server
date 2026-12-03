#!/usr/bin/env bash
# Renders assets/icon.svg to the PNGs and the .ico committed next to it (needs resvg and ImageMagick).
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for s in 16 24 32 48 64 256; do
    resvg -w "$s" -h "$s" assets/icon.svg "$tmp/icon-$s.png"
done
cp "$tmp"/icon-32.png "$tmp"/icon-64.png "$tmp"/icon-256.png assets/
magick "$tmp"/icon-{16,24,32,48,64,256}.png assets/icon.ico
