#!/usr/bin/env bash
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$root/data" "$root/downloads"
fetch() {
    local url="$1" digest="$2" dest="$3"
    if [[ ! -f "$dest" ]]; then
        curl --fail --location --retry 3 --output "$dest.part" "$url"
        echo "$digest  $dest.part" | md5sum --check
        mv "$dest.part" "$dest"
    fi
    echo "$digest  $dest" | md5sum --check
}
fetch https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz c58f30108f718f92721af3b95e74349a "$root/data/cifar-10-python.tar.gz"
fetch https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz e793b78cc4c9e9a4ccc0c1155377a412 "$root/downloads/imagenette2-160.tgz"
tar xzf "$root/downloads/imagenette2-160.tgz" -C "$root/data"
