"""Sequential text roles on the same local Qwen weights as the visual planner.

Each call supplies a fresh conversation. Sharing parameters does not turn agreement
between roles into independent evidence. Importing this module does not load torch.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time


@contextmanager
def gpu_inference_lease(path=None):
    """Cross-process advisory lock; all participating callers must use this path."""
    import fcntl

    path = Path(path or os.environ.get("RETHINKER_GPU_LOCK", "/tmp/rethinker-gpu-inference.lock"))
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class SharedQwenTextRole:
    """Reuse a BudgetedMultiviewBackend's model, with an isolated text context."""

    def __init__(self, visual_agent, *, role="thinker", max_new_tokens=1536, max_seconds=180):
        self.agent = visual_agent
        self.role = role
        self.max_new_tokens = max_new_tokens
        self.max_seconds = max_seconds
        self.calls = []

    def __call__(self, messages, schema):
        import torch

        started = time.monotonic()
        # The schema is a prompt constraint. Pydantic is the authoritative parser;
        # this adapter does not claim grammar-constrained decoding.
        messages = [
            *messages,
            {
                "role": "user",
                "content": "Return only JSON matching this schema. No markdown. "
                + json.dumps(schema, ensure_ascii=False, separators=(",", ":")),
            },
        ]
        with gpu_inference_lease():
            self.agent.backend._load()
            backend = self.agent.backend
            processor = backend._processor
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor.tokenizer(text, return_tensors="pt").to(self.agent.device)
            with torch.inference_mode():
                generated = backend._model.generate(
                    **inputs,
                    do_sample=False,
                    use_cache=True,
                    max_new_tokens=self.max_new_tokens,
                    max_time=self.max_seconds,
                )
            tokens = generated[0, inputs["input_ids"].shape[-1] :]
            raw = processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
            audit = {
                "role": self.role,
                "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "input_tokens": int(inputs["input_ids"].shape[-1]),
                "output_tokens": int(tokens.shape[-1]),
                "elapsed_s": time.monotonic() - started,
                "raw_response": raw,
                "rendered_messages": messages,
                "constrained_decoding": False,
            }
            self.calls.append(audit)
            if audit["elapsed_s"] > self.max_seconds + 30 or len(tokens) >= self.max_new_tokens:
                raise TimeoutError("text role exceeded generation budget")
            return raw
