#!/usr/bin/env bash
# Write third_party/patches/<repo>.patch: the changes on each clone's `ham` branch against the
# upstream commit, including new files. Apply to a fresh clone with `git apply <patch>`.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$root/third_party/patches"
export_one() {   # export_one <clone> <upstream commit> <new files...>
  local repo=$1 base=$2; shift 2
  local out="$root/third_party/patches/$(basename "$repo").patch"
  ( cd "$root/third_party/$repo"
    git diff "$base" -- . ':(exclude)*.pyc'
    for f in "$@"; do git diff --no-index /dev/null "$f" || true; done ) > "$out"
  echo "$out: $(grep -c '^diff --git' "$out") files"
}
export_one O-LoRA 07117e1 configs/ds_configs/stage2_torch_adam.config \
    $(cd "$root/third_party/O-LoRA" && ls configs/long_order4_configs/*/*.json configs/long_order5_configs/*/*.json)
export_one TreeLoRA 1c7260c model/Regular/HAM.py
