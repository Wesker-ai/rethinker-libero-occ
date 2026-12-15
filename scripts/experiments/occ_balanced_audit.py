"""Check same-sample, same-noise training and quantify pre-clip task gradients."""

import hashlib
import json
import math
from collections import Counter
from statistics import mean, median
import sys

from experiments.occ_balanced_joint import REFERENCE, PRIOR, OUT, PLAN
from experiments.occ_joint_recheck import SALAD, CHEESE, read, save


def get_updates(folder):
    rows = [json.loads(x) for x in (folder / "training.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == list(range(1, 257))
    assert rows[-1] == read(folder / "complete.json")
    assert all(math.isfinite(r[k]) for r in rows for k in ("grad_norm", "loss"))
    return rows


def gradient_stats(rows):
    angles, multipliers, ratios, first, second = [], [], [], [], []
    for r in rows:
        g = r["joint"]
        a, b = g["salad_norm"], g["cheese_norm"]
        wa, wb = g["salad_weight"], g["cheese_weight"]
        first.append(a)
        second.append(b)
        ratios.append(max(a / b, b / a))
        multipliers.append(max(wa, wb))
        x, y = a * wa, b * wb
        # Recover the angle using pre-clip norms, including any positive rescaling.
        cos = (r["grad_norm"] ** 2 - x * x - y * y) / (2 * x * y)
        assert -1.001 < cos < 1.001
        angles.append(cos)
    return dict(
        n=len(rows),
        salad_median=median(first),
        cheese_median=median(second),
        salad_larger=sum(a > b for a, b in zip(first, second)),
        ratio_median=median(ratios),
        ratio_over_four=sum(v > 4 for v in ratios),
        max_multiplier=max(multipliers),
        over_five=sum(v > 5 for v in multipliers),
        median_cos=median(angles),
        negative=sum(v < 0 for v in angles),
        strongly_negative=sum(v < -0.1 for v in angles),
        strongly_positive=sum(v > 0.1 for v in angles),
    )


def audit(arms):
    prior_draws = read(PRIOR / "registration/draws.json")["rows"]
    baseline = get_updates(REFERENCE)
    reference = read(REFERENCE / "protocol.json")
    original_noise = read(REFERENCE / "action_noise.json")
    results = {}
    for arm in arms:
        folder = REFERENCE if arm == "c1" else OUT / "training" / arm
        p = read(folder / "protocol.json")
        for field in (
            "base_sha256",
            "sources",
            "warmup",
            "steps",
            "sampling_seed",
            "effective_batch",
            "learning_rate",
            "contiguous_chunk_labels",
            "sampling_percent",
            "route",
            "instruction_sha256",
        ):
            assert p[field] == reference[field], field
        for file in ("learning_rates.json", "draws_by_episode.json", "parameters.json"):
            assert read(folder / file) == read(REFERENCE / file)
        data = get_updates(folder)
        for r, s in zip(data, baseline, strict=True):
            for key in (
                "action_target_presentations",
                "draws",
                "condition_counts",
                "control_presentations_by_origin",
                "lr_by_group",
            ):
                assert r[key] == s[key], (arm, key, r["step"])
        path = {
            "c1": PRIOR / "registration/draws.json",
            "c1b": PLAN.with_name("random_pairs.json"),
        }.get(arm, PLAN)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == p["draw_plan_sha256"]
        draws = read(path)["rows"]
        if arm != "c1":
            paired = read(folder / "paired_draws.json")
            assert paired["c1"] == original_noise and paired["actual"] == read(
                folder / "action_noise.json"
            )
            assert sorted(d["original_index"] for d in draws) == list(range(len(prior_draws)))
            for d in draws:
                assert d == dict(
                    prior_draws[d["original_index"]], original_index=d["original_index"]
                )
        histogram = Counter()
        for start in range(0, len(draws), 4):
            actual = draws[start : start + 4]
            ref = prior_draws[start : start + 4]
            assert Counter(d["source"] for d in actual) == Counter(d["source"] for d in ref)
            count = sum(d["task_id"] == SALAD for d in actual)
            histogram[count] += 1
            if arm == "c1b":
                assert sorted(d["original_index"] for d in actual) == list(range(start, start + 4))
            if arm in ("c2", "c3"):
                assert [d["task_id"] for d in actual] == [SALAD, SALAD, CHEESE, CHEESE]
        info = dict(
            salad_count_per_batch=histogram,
            loss32=mean(r["loss"] for r in data[-32:]),
            clipped=sum(r["grad_norm"] > 1 for r in data),
            first_loss=data[0]["loss"],
            first_norm=data[0]["grad_norm"],
            peak_gib=data[-1]["peak_cuda_reserved_gib"],
            elapsed_seconds=data[-1]["seconds"],
            noise=read(folder / "action_noise.json"),
        )
        if arm in ("c2", "c3"):
            for r in data:
                g = r["joint"]
                if arm == "c2":
                    assert g["salad_weight"] == g["cheese_weight"] == 1.0
                else:
                    assert math.isclose(
                        g["salad_weight"] * g["salad_norm"], g["cheese_weight"] * g["cheese_norm"]
                    )
            info["gradients"] = gradient_stats(data)
            info["by_quarter"] = [gradient_stats(data[i : i + 64]) for i in range(0, 256, 64)]
        results[arm] = info
    assert len({results[a]["first_loss"] for a in arms}) == 1
    if "c2" in results and "c3" in results:
        assert results["c2"]["noise"] == results["c3"]["noise"]
    if "c1b" in results and "c2" in results:
        # Matching inputs do not imply bitwise deterministic CUDA backward.
        assert read(PLAN)["rows"][:4] == read(PLAN.with_name("random_pairs.json"))["rows"][:4]
        probe = read(OUT / "repeat/probe.json")
        assert probe["data"] == read(PLAN)["rows"][:4] and probe["weight_updates"] == 0
        assert len(probe["default"]) == 6 and all(
            x["loss"] == results["c2"]["first_loss"] for x in probe["default"]
        )
        diff = (
            abs(results["c1b"]["first_norm"] - results["c2"]["first_norm"])
            / results["c2"]["first_norm"]
        )
        results["c1b"]["first_norm_relative_difference_vs_c2"] = diff
        results["c1b"]["first_norm_bitwise_equal_vs_c2"] = diff == 0
    return results


if __name__ == "__main__":
    results = audit(sys.argv[1:] or ["c1", "c1b", "c2", "c3"])
    if not sys.argv[1:]:
        save(OUT / "training_audit.json", results)
    for key, val in results.items():
        print(key, val["loss32"], val["clipped"], val.get("gradients"))
