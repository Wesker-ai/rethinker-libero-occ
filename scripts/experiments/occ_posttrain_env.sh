# Shared defaults for the registered SmolVLA runs. Source from a launcher.
# Resolve user-supplied relative checkpoint paths before moving to the repo root.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
base="${SMOLVLA_CHECKPOINT:-$root/models/smolvla-libero-a24f1f380461}"
if [[ "$base" != /* ]]; then
    base="$PWD/$base"
fi
p="${PYTHON:-python}"
cd "$root"
export PYTHONPATH="$root/scripts:$root/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
