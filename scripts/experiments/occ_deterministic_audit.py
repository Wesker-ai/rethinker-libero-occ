"""Verify deterministic SmolVLA paired training and matched deployment outcomes."""

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import struct
from statistics import mean

from experiments.occ_balanced_audit import get_updates, gradient_stats
from experiments.occ_balanced_joint import REFERENCE, PLAN, PRIOR
from experiments.occ_balanced_scale import spearman
from experiments.occ_deterministic_eval import OUT, read, save

SEEDS = (121105, 121515)
STUDENTS = tuple(f"{arm}_s{seed}" for seed in SEEDS for arm in ("c1b", "c3"))
REPEAT = "repeat_s121105"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_sources():
    """Snapshot actual files, then re-read at the end of training."""
    snapshot = OUT / "storage/sources.json"
    report = []
    for r in read(PRIOR / "registration/manifest.json")["records"]:
        path = Path(r["path"])
        digest = sha(path)
        if "sha256" in r:
            assert digest == r["sha256"], r["episode"]
        assert r["official_success"]
        report.append(
            dict(
                episode=r["episode"],
                source=r["source"],
                bytes=path.stat().st_size,
                registered_sha="sha256" in r,
                sha256=digest,
            )
        )
    if snapshot.exists():
        assert read(snapshot) == report
    else:
        save(snapshot, report)
    print(len(report), "verified", sum(x["registered_sha"] for x in report), "with prior digests")


def time_hash(t):
    return hashlib.sha256(struct.pack(f"<{len(t)}f", *t)).hexdigest()


def audit_arm(name):
    method, seed = name.split("_s")
    folder = OUT / "training" / name
    profile = read(folder / "protocol.json")
    reference = read(REFERENCE / "protocol.json")
    for key in (
        "sources",
        "base_sha256",
        "learning_rate",
        "warmup",
        "steps",
        "sampling_percent",
        "effective_batch",
        "contiguous_chunk_labels",
        "instruction_sha256",
        "route",
    ):
        assert profile[key] == reference[key], (name, key)
    assert profile["sampling_seed"] == int(seed)
    for filename in ("parameters.json", "learning_rates.json", "draws_by_episode.json"):
        assert read(folder / filename) == read(REFERENCE / filename)
    deterministic = profile["determinism"]
    assert deterministic["algorithms"] and not deterministic["warn_only"]
    assert not deterministic["cudnn_benchmark"] and deterministic["cublas_workspace"] == ":4096:8"
    random_batch = method == "c1b"
    plan = PLAN.with_name("random_pairs.json") if random_batch else PLAN
    assert profile["joint_batch"] == ("random_pairs" if random_batch else "equal_norm")
    assert sha(plan) == profile["draw_plan_sha256"]
    rows = read(plan)["rows"]
    original = read(PRIOR / "registration/draws.json")["rows"]
    raw = read(folder / "flow_times.json")
    audit = read(folder / "paired_draws.json")
    assert len(raw) == 1024 and audit["actual"] == read(folder / "action_noise.json")
    assert (
        audit["c1"]["counts"]
        == audit["actual"]["counts"]
        == {"sample_time": 1024, "sample_noise": 1024}
    )
    assert time_hash(raw) == audit["c1"]["sha256"]["sample_time"]
    if seed == "121105":
        assert audit["c1"] == read(REFERENCE / "action_noise.json")
    positions = [r["original_index"] for r in rows]
    assert sorted(positions) == list(range(len(original)))
    assert time_hash([raw[i] for i in positions]) == audit["actual"]["sha256"]["sample_time"]
    for i, r in zip(positions, rows, strict=True):
        assert r == dict(original[i], original_index=i)
    updates = get_updates(folder)
    for j, (u, ref) in enumerate(zip(updates, get_updates(REFERENCE), strict=True)):
        block = rows[j * 4 : j * 4 + 4]
        if random_batch:
            assert sorted(positions[j * 4 : j * 4 + 4]) == list(range(j * 4, j * 4 + 4))
        else:
            assert sorted(Counter(r["task_id"] for r in block).values()) == [2, 2]
            g = u["joint"]
            assert math.isclose(
                g["salad_norm"] * g["salad_weight"], g["cheese_norm"] * g["cheese_weight"]
            )
        for key in (
            "draws",
            "action_target_presentations",
            "lr_by_group",
            "condition_counts",
            "control_presentations_by_origin",
        ):
            assert u[key] == ref[key], (name, j, key)
    stats = dict(
        seed=int(seed),
        batch_mode=profile["joint_batch"],
        determinism=deterministic,
        losses_last32=mean(u["loss"] for u in updates[-32:]),
        clipped=sum(u["grad_norm"] > 1 for u in updates),
        seconds=updates[-1]["seconds"],
        reserved_gib=updates[-1]["peak_cuda_reserved_gib"],
        raw_sha=audit["c1"]["sha256"],
        observed_sha=audit["actual"]["sha256"],
        base_sha=profile["base_sha256"],
        draws_sha=profile["draw_plan_sha256"],
        first=updates[0]["loss"],
    )
    if not random_batch:
        stats["gradient"] = gradient_stats(updates)
    return stats


def verify_repeat():
    a, b = [OUT / "training" / arm for arm in ("c3_s121105", REPEAT)]
    rows_a, rows_b = get_updates(a), get_updates(b)

    # Do not compare disk latency or peak memory against the deterministic arithmetic.
    def arithmetic(x):
        return {k: v for k, v in x.items() if k != "seconds" and not k.startswith("peak_cuda")}

    changed = [
        i
        for i, (x, y) in enumerate(zip(rows_a, rows_b, strict=True), 1)
        if arithmetic(x) != arithmetic(y)
    ]
    files = [f / "step_000256/model.safetensors" for f in (a, b)]
    hashes = [sha(f) for f in files]
    tensor_mismatches = []
    if hashes[0] != hashes[1]:
        from safetensors import safe_open
        import torch

        with (
            safe_open(files[0], framework="pt", device="cpu") as m,
            safe_open(files[1], framework="pt", device="cpu") as n,
        ):
            assert set(m.keys()) == set(n.keys())
            tensor_mismatches = [
                k for k in m.keys() if not torch.equal(m.get_tensor(k), n.get_tensor(k))
            ]
    out = dict(
        differing_updates=changed,
        checkpoint_sha256=hashes,
        byte_identical=hashes[0] == hashes[1],
        tensor_mismatches=tensor_mismatches,
        all_weights_equal=not tensor_mismatches,
    )
    save(OUT / "repeat_check.json", out)
    return out


def compare_scales():
    """Both runs use the same ordered windows. Compare their pre-clip gradients."""
    runs = [OUT / "training" / f"c3_s{seed}" for seed in SEEDS]
    records = [get_updates(folder) for folder in runs]
    draws = read(PLAN)["rows"]
    times = [read(folder / "flow_times.json") for folder in runs]
    peaks = [
        max(rows, key=lambda u: max(u["joint"]["salad_weight"], u["joint"]["cheese_weight"]))
        for rows in records
    ]
    peak_steps = sorted({u["step"] for u in peaks})
    larger = [
        {u["step"] for u in rows if u["joint"]["salad_norm"] > u["joint"]["cheese_norm"]}
        for rows in records
    ]
    result = {"larger_task_changed": len(larger[0] ^ larger[1]), "updates": len(records[0])}
    for offset, task in ((0, "salad"), (2, "cheese")):
        amplified = []
        norms = []
        series = {}
        for seed, rows, tape in zip(SEEDS, records, times, strict=True):
            indices = [
                row["original_index"]
                for i in range(offset, len(draws), 4)
                for row in draws[i : i + 2]
            ]
            low = [min(tape[j] for j in indices[i : i + 2]) for i in range(0, len(indices), 2)]
            norms.append([u["joint"][task + "_norm"] for u in rows])
            amplified.append({u["step"] for u in rows if u["joint"][task + "_weight"] > 5})
            series[str(seed)] = {
                "over_five": len(amplified[-1]),
                "lower_time_vs_norm_spearman": round(spearman(low, norms[-1]), 6),
                "at_peak_steps": {
                    str(i): rows[i - 1]["joint"][task + "_weight"] for i in peak_steps
                },
            }
        result[task] = {
            "by_seed": series,
            "over_five_both": sorted(amplified[0] & amplified[1]),
            "norm_spearman": round(spearman(*norms), 6),
        }
    return result


def training(checkpoints):
    stats = {arm: audit_arm(arm) for arm in (*STUDENTS, REPEAT)}
    for seed in SEEDS:
        a, b = (stats[f"{arm}_s{seed}"] for arm in ("c1b", "c3"))
        assert a["raw_sha"] == b["raw_sha"] and a["first"] == b["first"]
    for k in ("sample_time", "sample_noise"):
        assert stats["c1b_s121105"]["raw_sha"][k] != stats["c1b_s121515"]["raw_sha"][k]
    assert stats[REPEAT]["observed_sha"] == stats["c3_s121105"]["observed_sha"]
    if checkpoints:
        check_sources()
    repeat = verify_repeat() if checkpoints else read(OUT / "repeat_check.json")
    assert repeat["checkpoint_sha256"][0] == read(OUT / "eval/c3_s121105/checkpoint.json")["sha"]
    for arm in STUDENTS:
        proof = read(OUT / "eval" / arm / "checkpoint.json")
        assert proof["checkpoint"] == str(
            (OUT / "training" / arm / "step_000256/model.safetensors").relative_to(OUT.parents[2])
        )
        if checkpoints:
            assert sha(OUT / "training" / arm / "step_000256/model.safetensors") == proof["sha"]
        stats[arm]["deployed_sha"] = proof["sha"]
    save(
        OUT / "training_audit.json",
        dict(runs=stats, repeated=repeat, scale_comparison=compare_scales()),
    )
    print(
        "changed updates",
        len(repeat["differing_updates"]),
        "same tensors",
        repeat["all_weights_equal"],
    )


def concordance(rows, names):
    result = dict(n=len(rows), always_gain=[], always_loss=[], variable=[], native_success=0)
    for r in rows:
        y = r["outcomes"]
        original = y["frozen"]["success"]
        result["native_success"] += original
        outcomes = [y[a]["success"] for a in names]
        case = f"{r['task']}/{r['layout']}"
        if any(outcomes) != all(outcomes):
            result["variable"].append(case)
        elif original != all(outcomes):
            result["always_gain" if all(outcomes) else "always_loss"].append(case)
    return result


def outcome_audit():
    scores = read(OUT / "scores.json")
    assert len(set(scores["weights"].values())) == 5 and set(scores["weights"]) == {
        "frozen",
        *STUDENTS,
    }
    output = {}
    for domain in ("target", "regression", "check", "fresh"):
        rows = [r for r in scores["episodes"] if r["domain"] == domain]
        output[domain] = {}
        for method in ("c1b", "c3", "all"):
            names = [n for n in STUDENTS if method == "all" or n.startswith(method + "_")]
            output[domain][method] = concordance(rows, names)
        contrasts = []
        for r in rows:
            y = r["outcomes"]
            delta = [int(y[f"c3_s{s}"]["success"]) - int(y[f"c1b_s{s}"]["success"]) for s in SEEDS]
            if any(delta):
                contrasts.append(dict(task=r["task"], layout=r["layout"], difference=delta))
        output[domain]["c3_vs_c1b"] = contrasts
    pairs = []
    primary = {(r["task"], r["layout"]): r for r in scores["episodes"] if r["domain"] == "target"}
    for alt in scores["episodes"]:
        if alt["domain"] != "check":
            continue
        r = primary[(alt["task"], alt["layout"])]
        assert alt["initial"] == r["initial"] and r["seed"] != alt["seed"]
        vals = {a: [e["outcomes"][a]["success"] for e in (r, alt)] for a in ("frozen", *STUDENTS)}
        pairs.append(dict(task=alt["task"], layout=alt["layout"], success=vals))
    assert len(pairs) == 16
    output["paired_policy_seeds"] = pairs
    save(OUT / "stability.json", output)
    for k in ("target", "regression", "check", "fresh"):
        print(k, scores["totals"][k], output[k]["c3"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("sources", "train", "verify-files", "score"))
    args = parser.parse_args()
    if args.mode == "sources":
        check_sources()
    elif args.mode == "score":
        outcome_audit()
    else:
        training(args.mode == "verify-files")
