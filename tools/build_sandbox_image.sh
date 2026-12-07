#!/bin/sh
# Build a minimal python image for the docker execution backend, offline.
#
# The normal way to get one is `docker pull python:3.11-slim`.  On a machine
# with no registry access that is not an option, so this builds an image out of
# the interpreter that is already installed: the binary, the standard library,
# the shared objects it links against, and the dynamic loader.  Nothing else --
# no shell, no package manager, no network tools.
#
#     sh tools/build_sandbox_image.sh [image-tag]
#
# Then point the configuration at it:
#
#     execution:
#       backend: docker
#       image: cdist-sandbox:py311
#
# The result is deliberately spartan.  It exists to run `_harness.py` against
# one candidate solution and print one line of JSON.

set -eu

TAG="${1:-cdist-sandbox:py311}"
ROOT="$(mktemp -d)"
trap 'rm -rf "$ROOT" "$ROOT.tar" 2>/dev/null || true' EXIT

PYTHON="$(command -v python3.11 || command -v python3)"
PYTHON="$(readlink -f "$PYTHON")"
VERSION="$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
STDLIB="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("stdlib"))')"
echo "interpreter: $PYTHON (python $VERSION)"
echo "stdlib:      $STDLIB"

mkdir -p "$ROOT/usr/bin" "$ROOT/usr/lib" "$ROOT/lib64" "$ROOT/tmp" "$ROOT/work" \
         "$ROOT/etc" "$ROOT/proc" "$ROOT/sys" "$ROOT/dev"
cp -a "$PYTHON" "$ROOT/usr/bin/python3"
ln -sf /usr/bin/python3 "$ROOT/usr/bin/python"
mkdir -p "$ROOT$STDLIB"
cp -a "$STDLIB/." "$ROOT$STDLIB/"

# every shared object the interpreter and its extension modules need
{
    ldd "$PYTHON" 2>/dev/null || true
    find "$STDLIB/lib-dynload" -name '*.so' -exec ldd {} \; 2>/dev/null || true
} | awk '/=> \//{print $3}' | sort -u > "$ROOT.libs"

while read -r lib; do
    [ -f "$lib" ] || continue
    mkdir -p "$ROOT$(dirname "$lib")"
    cp -aL "$lib" "$ROOT$(dirname "$lib")/" 2>/dev/null || true
done < "$ROOT.libs"

# the dynamic loader itself; ldd prints it in a different shape
LOADER="$(ls /lib64/ld-linux-x86-64.so.2 /usr/lib64/ld-linux-x86-64.so.2 \
            /lib/ld-linux-aarch64.so.1 2>/dev/null | head -n 1)"
if [ -n "$LOADER" ]; then
    mkdir -p "$ROOT$(dirname "$LOADER")"
    cp -aL "$LOADER" "$ROOT$(dirname "$LOADER")/"
fi
# some distributions resolve /lib -> /usr/lib; give the image both spellings
if [ -d "$ROOT/lib/x86_64-linux-gnu" ]; then
    mkdir -p "$ROOT/usr/lib/x86_64-linux-gnu"
    cp -aL "$ROOT/lib/x86_64-linux-gnu/." "$ROOT/usr/lib/x86_64-linux-gnu/" || true
fi

# the unprivileged user the backend runs as
printf 'root:x:0:0:root:/root:/bin/false\nnobody:x:65534:65534:nobody:/:/bin/false\n' \
    > "$ROOT/etc/passwd"
printf 'root:x:0:\nnogroup:x:65534:\n' > "$ROOT/etc/group"

( cd "$ROOT" && tar -cf "$ROOT.tar" . )
docker import "$ROOT.tar" "$TAG" > /dev/null
echo "imported $TAG"

docker run --rm --network none "$TAG" /usr/bin/python3 \
    -c 'import json,sys,ast,re,math; print(json.dumps({"ok": True, "python": sys.version.split()[0]}))'
