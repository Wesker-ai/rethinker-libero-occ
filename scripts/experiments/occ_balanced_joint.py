"""Match the two-task SmolVLA runs by draw occurrence, including flow noise and time."""

from collections import Counter
import hashlib
from pathlib import Path

from experiments.occ_joint_recheck import CHEESE, SALAD, OUT as PRIOR, read, save

OUT = PRIOR.parent / "occ_balanced_joint_20261215"
REFERENCE = PRIOR / "training/mixed"
PLAN = OUT / "registration/draws.json"


def register_random_pairs():
    """Keep every original batch, matching the within-batch summation convention."""
    original = read(PRIOR / "registration/draws.json")["rows"]
    rows = []
    for first in range(0, len(original), 4):
        ids = sorted(range(first, first + 4), key=lambda i: original[i]["task_id"] != SALAD)
        rows.extend(dict(original[i], original_index=i) for i in ids)
    save(PLAN.with_name("random_pairs.json"), dict(rows=rows))


def register():
    """Find the minimum total update displacement among minimum-count exchanges."""
    import networkx as nx

    original = read(PRIOR / "registration/draws.json")["rows"]
    assert Counter(d["task_id"] for d in original) == {SALAD: 512, CHEESE: 512}
    graph = nx.DiGraph()
    movable = {SALAD: [], CHEESE: []}
    histogram = Counter()
    for step in range(256):
        indices = list(range(step * 4, step * 4 + 4))
        count = sum(original[i]["task_id"] == SALAD for i in indices)
        histogram[count] += 1
        if count == 2:
            continue
        graph.add_node(("batch", step), demand=2 - count)
        task = SALAD if count > 2 else CHEESE
        for i in indices:
            if original[i]["task_id"] != task:
                continue
            movable[task].append(i)
            nodes = [("batch", step), i]
            if task == CHEESE:
                nodes.reverse()
            graph.add_edge(*nodes, capacity=1, weight=0)
    for i in movable[SALAD]:
        for j in movable[CHEESE]:
            if original[i]["source"] == original[j]["source"]:
                graph.add_edge(i, j, capacity=1, weight=abs(i // 4 - j // 4))
    flow = nx.min_cost_flow(graph)
    order = list(range(len(original)))
    for i in movable[SALAD]:
        for j, amount in flow[i].items():
            if amount:
                order[i], order[j] = j, i
    rows = []
    for first in range(0, len(original), 4):
        block = order[first : first + 4]
        block.sort(key=lambda i: original[i]["task_id"] != SALAD)
        assert [original[i]["task_id"] for i in block] == [SALAD, SALAD, CHEESE, CHEESE]
        assert Counter(original[i]["source"] for i in block) == Counter(
            d["source"] for d in original[first : first + 4]
        )
        rows.extend(dict(original[i], original_index=i) for i in block)
    shifts = [abs(i // 4 - d["original_index"] // 4) for i, d in enumerate(rows)]
    assert sorted(order) == list(range(1024))
    assert sum(v > 0 for v in shifts) == sum(abs(n - 2) * freq for n, freq in histogram.items())
    info = dict(
        c1_salad_per_batch=histogram,
        moved=sum(v > 0 for v in shifts),
        max_shift=max(shifts),
        sum_shift=sum(shifts),
        source_mismatches=0,
    )
    save(PLAN, dict(summary=info, rows=rows))
    register_random_pairs()
    print(info)


class JointBatch:
    """C2 sums the two gradients. C3 equalizes their norms before the same global clip."""

    def __init__(self, args, planned, policy):
        import torch

        if (args.steps, args.accumulation, args.route, args.start_update) != (256, 4, "mix", 0):
            raise ValueError("Unexpected training protocol for the paired comparison")
        if (
            not args.audit_action_noise
            or args.vqa_manifest
            or args.extend
            or args.window_instructions
        ):
            raise ValueError("Only native prompts and audited NAS10 training are supported")
        if planned is None or len(planned) != args.steps * args.accumulation:
            raise ValueError("Joint training requires all 1,024 registered windows via --draw-plan")
        self.random_pairs = args.joint_batch == "random_pairs"
        self.equalize = args.joint_batch == "equal_norm"
        self.indices = [r["original_index"] for r in planned]
        original = read(PRIOR / "registration/draws.json")["rows"]
        if sorted(self.indices) != list(range(1024)):
            raise ValueError("Expected a permutation of all C1 draws")
        for n, idx in enumerate(self.indices):
            if planned[n] != dict(original[idx], original_index=idx):
                raise ValueError("A draw differs from C1")
            if self.random_pairs:
                if n // 4 != idx // 4:
                    raise ValueError("Random-pair control must retain every C1 batch")
            elif planned[n]["task_id"] != (SALAD if n % 4 < 2 else CHEESE):
                raise ValueError("Task order must be two salad then two cheese windows")
        model = policy.model
        from experiments.occ_shared_vqa import ActionNoise

        audit = ActionNoise(model)
        noise, times = [], []
        for _ in self.indices:
            noise.append(
                model.sample_noise(
                    (1, policy.config.chunk_size, policy.config.max_action_dim), args.device
                )
            )
            times.append(model.sample_time(1, args.device))
        paired = getattr(args, "noise_reference", None)
        if paired:
            ref = read(paired.parent / "protocol.json")
            if ref["sampling_seed"] != args.seed or ref["joint_batch"] != "random_pairs":
                raise ValueError("Expected the random-batch control at the same seed")
            expected = read(paired)["c1"]
        elif args.seed == 121105:
            expected = read(REFERENCE / "action_noise.json")
        elif self.random_pairs and getattr(args, "deterministic", False):
            # New optimization seed. This arm registers the unpermuted tape for its pair.
            expected = None
        else:
            raise ValueError("First register the random-pair control for this seed")
        if expected is not None and audit.result() != expected:
            raise ValueError("C1 random draws could not be exactly reproduced")
        # Preserve C1 occurrence order for post-hoc diagnostics across permutations.
        save(args.out / "flow_times.json", torch.cat(times).cpu().tolist())
        self.calls = Counter()
        self.original_hash = audit.result()
        self.expected_hash = {}

        def replay(name, tape):
            h = hashlib.sha256()
            h.update(
                torch.cat([tape[i] for i in self.indices]).contiguous().cpu().numpy().tobytes()
            )
            self.expected_hash[name] = h.hexdigest()

            def take(size, device):
                # 噪声和流匹配时间跟随原始抽样序号，重排批次时每次抽样仍使用同一份随机输入。
                tensor = tape[self.indices[self.calls[name]]]
                shape = (size,) if isinstance(size, int) else tuple(size)
                if tuple(tensor.shape) != shape or tensor.device != torch.device(device):
                    raise ValueError((name, tensor.shape, size, device))
                self.calls[name] += 1
                return tensor

            return take

        model.sample_noise = replay("sample_noise", noise)
        model.sample_time = replay("sample_time", times)
        self.params = list(policy.parameters())

    def split(self, optimizer):
        self.salad = [p.grad for p in self.params]
        optimizer.zero_grad(set_to_none=True)

    def merge(self):
        import torch

        a, b = [], []
        for p, first in zip(self.params, self.salad, strict=True):
            if (first is None) != (p.grad is None):
                raise RuntimeError("Tasks updated different parameter sets")
            if first is not None:
                a.append(first)
                b.append(p.grad)

        def norm(group):
            return float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(group))))

        na, nb = norm(a), norm(b)
        if not 0 < min(na, nb) or not max(na, nb) < float("inf"):
            raise FloatingPointError("Invalid task gradient norm")
        # The original training loop already divides each example loss by four.
        # This changes each task's contribution to the direction of the combined
        # gradient. The trainer applies global clipping only after this merge.
        if self.equalize:
            # 让两个任务的梯度等长后再相加。方向相反时仍会抵消，合并后的范数并不固定。
            target = (na + nb) / 2
            wa, wb = target / na, target / nb
        else:
            wa, wb = 1.0, 1.0
        if self.equalize:
            torch._foreach_mul_(b, wb)
        torch._foreach_add_(b, a, alpha=wa)
        self.salad = None
        if self.random_pairs:
            return dict(first_pair_norm=na, second_pair_norm=nb)
        return dict(salad_norm=na, cheese_norm=nb, salad_weight=wa, cheese_weight=wb)

    def verify(self, observed, out):
        assert self.calls == observed["counts"] == self.original_hash["counts"]
        assert observed["sha256"] == self.expected_hash
        save(Path(out) / "paired_draws.json", dict(c1=self.original_hash, actual=observed))


if __name__ == "__main__":
    register()
