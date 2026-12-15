#!/usr/bin/env bash
set -eo pipefail
if [[ $# != 1 || "$1" == -h || "$1" == --help ]]; then
    echo "Usage: bash ${0##*/} ARM"
    echo "ARM = c1b_s<seed>|c3_s<seed>|repeat_s<seed>"
    echo "See docs/post-training.md for required registrations and checkpoint files."
    [[ $# == 1 ]] && exit 0
    exit 2
fi
source "$(dirname "${BASH_SOURCE[0]}")/occ_posttrain_env.sh"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
d="$PWD/results/verified_memory/occ_deterministic_joint_20261215"
src="$PWD/results/verified_memory/occ_joint_recheck_20261215/registration"
plans="$PWD/results/verified_memory/occ_balanced_joint_20261215/registration"
arm=${1:?name}
[[ "$arm" =~ ^(c1b|c3|repeat)_s[0-9]+$ ]] || exit 2
seed=${arm##*_s}
options=()
case "${arm%_s*}" in
   c1b) mode=random_pairs; plan="$plans/random_pairs.json" ;;
   c3|repeat) mode=equal_norm; plan="$plans/draws.json"
       options+=(--noise-reference "$d/training/c1b_s$seed/paired_draws.json") ;;
   *) exit 2;;
esac
if [[ ! -f "$src/manifest.json" ]]; then
    echo "Missing registered training pool: $src/manifest.json. See docs/post-training.md." >&2
    exit 1
fi
"$p" -B -u -m experiments.occ_full_posttrain --route mix --checkpoint "$base" --device cuda:0 --local-full-checkpoint \
    --manifest "$src/manifest.json" --draw-plan "$plan" --seed "$seed" --steps 256 --save-every 256 \
    --accumulation 4 --warmup 8 --lr 3e-7 --vlm-lr 3e-7 --mix 10 50 40 --audit-action-noise \
    --joint-batch "$mode" --deterministic "${options[@]}" --out "$d/training/$arm"
