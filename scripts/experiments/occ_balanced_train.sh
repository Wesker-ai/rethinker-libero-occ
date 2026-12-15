#!/usr/bin/env bash
set -eo pipefail
if [[ $# != 1 || "$1" == -h || "$1" == --help ]]; then
    echo "Usage: bash ${0##*/} ARM"
    echo "ARM = c1b|c2|c3"
    echo "See docs/post-training.md for required registrations and checkpoint files."
    [[ $# == 1 ]] && exit 0
    exit 2
fi
source "$(dirname "${BASH_SOURCE[0]}")/occ_posttrain_env.sh"
d="$PWD/results/verified_memory/occ_balanced_joint_20261215"
src="$PWD/results/verified_memory/occ_joint_recheck_20261215/registration"
arm=${1:?name}
plan="$d/registration/draws.json"
case "$arm" in
   c1b) mode=random_pairs; plan="$d/registration/random_pairs.json" ;;
   c2) mode=sum ;;
   c3) mode=equal_norm ;;
   *) exit 2;;
esac
if [[ ! -f "$src/manifest.json" ]]; then
    echo "Missing registered training pool: $src/manifest.json. See docs/post-training.md." >&2
    exit 1
fi
"$p" -u -m experiments.occ_full_posttrain --route mix --checkpoint "$base" --device cuda:0 --local-full-checkpoint \
    --manifest "$src/manifest.json" --draw-plan "$plan" --seed 121105 --steps 256 --save-every 256 \
    --accumulation 4 --warmup 8 --lr 3e-7 --vlm-lr 3e-7 --mix 10 50 40 --audit-action-noise \
    --joint-batch "$mode" --out "$d/training/$arm"
