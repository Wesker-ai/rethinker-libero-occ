#!/usr/bin/env bash
set -eo pipefail
if [[ $# != 1 || "$1" == -h || "$1" == --help ]]; then
    echo "Usage: bash ${0##*/} ARM"
    echo "ARM = mixed|gentle|conditioned"
    echo "See docs/post-training.md for required registrations and checkpoint files."
    [[ $# == 1 ]] && exit 0
    exit 2
fi
source "$(dirname "${BASH_SOURCE[0]}")/occ_posttrain_env.sh"
d="$PWD/results/verified_memory/occ_joint_recheck_20261215"
arm=${1:?name}
src="$d/registration"
route=mix
lr=3e-7
options=()
case "$arm" in
   mixed) ;;
   gentle) lr=1e-7 ;;
   conditioned) route=recap; options+=(--advantage-labels "$src/labels.json");;
   *) exit 2;;
esac
if [[ ! -f "$src/manifest.json" ]]; then
    echo "Missing registered training pool: $src/manifest.json. See docs/post-training.md." >&2
    exit 1
fi
"$p" -u -m experiments.occ_full_posttrain --route "$route" --checkpoint "$base" --device cuda:0 --local-full-checkpoint \
    --manifest "$src/manifest.json" --draw-plan "$src/draws.json" --seed 121105 --steps 256 --save-every 256 \
    --accumulation 4 --warmup 8 --lr "$lr" --vlm-lr "$lr" --mix 10 50 40 --audit-action-noise \
    "${options[@]}" --out "$d/training/$arm"
