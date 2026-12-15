"""Post-hoc associations between the flow time, source pair and task gradient norm."""

import hashlib
import struct
from collections import defaultdict
from statistics import median, correlation

from experiments.occ_balanced_audit import get_updates
from experiments.occ_balanced_joint import OUT, PLAN, REFERENCE, read, save


def ranks(values):
    positions = defaultdict(list)
    for i, v in enumerate(sorted(values)):
        positions[v].append(i)
    return [median(positions[v]) for v in values]


def spearman(x, y):
    return correlation(ranks(x), ranks(y))


def sha(times):
    return hashlib.sha256(struct.pack(f"<{len(times)}f", *times)).hexdigest()


def analyze(arm):
    raw = read(OUT / "training/c1b/flow_times.json")
    draws = read(PLAN)["rows"]
    assert len(raw) == len(draws) == 1024
    assert sha(raw) == read(REFERENCE / "action_noise.json")["sha256"]["sample_time"]
    directory = OUT / "training" / arm
    times = [raw[d["original_index"]] for d in draws]
    assert sha(times) == read(directory / "action_noise.json")["sha256"]["sample_time"]
    updates = get_updates(directory)
    result = {}
    for offset, task in ((0, "salad"), (2, "cheese")):
        source = defaultdict(list)
        bins = defaultdict(list)
        matched = defaultdict(list)
        low, high, norms = [], [], []
        for i, r in enumerate(updates):
            start = 4 * i + offset
            ts = times[start : start + 2]
            pair = "+".join(sorted(d["source"] for d in draws[start : start + 2]))
            norm = r["joint"][task + "_norm"]
            source[pair].append(norm)
            low.append(min(ts))
            high.append(max(ts))
            norms.append(norm)
            interval = min(int(min(ts) * 4), 3)
            bins[interval].append(norm)
            matched[f"{pair}/bin{interval}"].append(norm)

        def summarize(groups):
            return {str(k): dict(n=len(v), median=median(v)) for k, v in sorted(groups.items())}

        result[task] = dict(
            min_time_rho=spearman(low, norms),
            max_time_rho=spearman(high, norms),
            by_lower_time_interval=summarize(bins),
            by_source=summarize(source),
            by_source_and_time=summarize(matched),
        )
    return result


if __name__ == "__main__":
    report = {arm: analyze(arm) for arm in ("c2", "c3")}
    save(OUT / "scale_diagnosis.json", report)
    print(report)
