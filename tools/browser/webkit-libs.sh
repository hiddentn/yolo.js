#!/usr/bin/env bash
# Run Playwright's WebKit on Debian/Ubuntu without root: download the missing
# shared libraries as packages, unpack them under .cache/webkit-libs and write a
# launcher. Then run, for example:
#   WEBKIT=.cache/webkit-libs/webkit.sh PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS=1 pnpm test:browser --project=webkit
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
out="$root/.cache/webkit-libs"
browser="$(ls -d "$HOME"/.cache/ms-playwright/webkit-* 2>/dev/null | sort -V | tail -1)"
[[ -x "$browser/minibrowser-wpe/bin/MiniBrowser" ]] || { echo "Install WebKit first: pnpm exec playwright install webkit" >&2; exit 1; }

packages=(
  libavif16 libenchant-2-2 libevent-2.1-7t64 libgraphene-1.0-0 libgtk-4-1 libharfbuzz-icu0 libhyphen0
  libjxl0.11 libmanette-0.2-0 libsecret-1-0 libsoup-3.0-0 libwebpdemux2 libwebpmux3 libxslt1.1
  libgstreamer1.0-0 libgstreamer-plugins-base1.0-0 libgstreamer-gl1.0-0 libgstreamer-plugins-bad1.0-0
  gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-libav gstreamer1.0-gl
  libegl1 libegl-mesa0 libgles2
)
mkdir -p "$out"/{state/lists/partial,cache/archives/partial,root}
apt=(apt-get -o "Dir::State=$out/state" -o Dir::State::status=/var/lib/dpkg/status -o "Dir::Cache=$out/cache" -o Debug::NoLocking=1)
"${apt[@]}" update >/dev/null
"${apt[@]}" install -y --download-only --no-install-recommends "${packages[@]}" >/dev/null
shopt -s nullglob
for deb in "$out"/cache/archives/*.deb; do dpkg-deb -x "$deb" "$out/root"; rm "$deb"; done

lib="$out/root/usr/lib/x86_64-linux-gnu"
cat >"$out/webkit.sh" <<EOF
#!/bin/sh
W="$browser/minibrowser-wpe"
export WEBKIT_EXEC_PATH="\$W/bin" WEBKIT_INJECTED_BUNDLE_PATH="\$W/lib" WEBKIT_INSPECTOR_RESOURCES_PATH="\$W/share"
export LD_LIBRARY_PATH="\$W/lib:\$W/sys/lib:$lib"
export GST_PLUGIN_SYSTEM_PATH="$lib/gstreamer-1.0"
export GST_PLUGIN_SCANNER="$lib/gstreamer1.0/gstreamer-1.0/gst-plugin-scanner"
export GST_REGISTRY="$out/gst-registry.bin"
export __EGL_VENDOR_LIBRARY_DIRS="$out/root/usr/share/glvnd/egl_vendor.d"
export LIBGL_ALWAYS_SOFTWARE=1 WEBKIT_FORCE_COMPLEX_TEXT=1
exec "\$W/bin/MiniBrowser" "\$@"
EOF
chmod +x "$out/webkit.sh"

missing="$(LD_LIBRARY_PATH="$browser/minibrowser-wpe/lib:$browser/minibrowser-wpe/sys/lib:$lib" ldd "$browser"/minibrowser-wpe/bin/* "$browser"/minibrowser-wpe/lib/*.so* 2>/dev/null | grep 'not found' | sort -u || true)"
[[ -z "$missing" ]] || { echo "Still missing:" >&2; echo "$missing" >&2; exit 1; }
echo "$out/webkit.sh"
