"""Shared LIBERO-Occ helpers from the run_agent_grasp_multiview_probe_20261102 experiments."""

from __future__ import annotations

import time

from perception.occ_reasoning_probe import (
    MODELS,
    STRUCTURED_PROMPT,
    MultiImageReasoningBackend,
    validate_cpu_inputs,
)

from perception.vlm_scene_provider import BackendResponse

from perception.scene_understanding import SceneUnderstandingError


def _unique(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError("duplicate JSON key: " + k)
        d[k] = v
    return d


class BudgetedMultiviewBackend(MultiImageReasoningBackend):
    """CPU validation first; independent soft preprocess/load/generation budgets."""

    def generate_budgeted(self, images, *, preprocess_budget, load_budget, generation_budget):
        from PIL import Image
        import torch

        started = time.monotonic()
        costs = {
            "model_calls": 0,
            "preprocess_seconds": None,
            "load_seconds": None,
            "inference_seconds": None,
            "cpu_validation_passed_before_cuda": False,
            "soft_preprocess_budget_seconds": preprocess_budget,
            "soft_load_budget_seconds": load_budget,
            "soft_generation_budget_seconds": generation_budget,
            "timeout_contract": "independent_soft_deadlines_checked_after_each_stage; external_hard_timeout_required",
        }
        stage, raw, cuda = "preprocess", None, False
        try:
            content = [
                {
                    "type": "image",
                    "image": Image.frombytes("RGB", (im.width, im.height), im.rgb_bytes),
                }
                for im in images
            ]
            content.append({"type": "text", "text": STRUCTURED_PROMPT})
            messages = [{"role": "user", "content": content}]
            tick = time.monotonic()
            rendered = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            costs.update(
                validate_cpu_inputs(
                    inputs,
                    config=self.config,
                    processor=self.processor,
                    expected_images=2 + len(getattr(self.processor, "historical_images", ())),
                )
            )
            costs["rendered_chat_template"] = rendered
            costs["preprocess_seconds"] = time.monotonic() - tick
            if costs["preprocess_seconds"] > preprocess_budget:
                raise TimeoutError("preprocess soft budget exceeded")
            stage = "load"
            cuda = self.device.startswith("cuda") and torch.cuda.is_available()
            if cuda:
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            tick = time.monotonic()
            self.backend._load()
            costs["load_seconds"] = time.monotonic() - tick
            if costs["load_seconds"] > load_budget:
                raise TimeoutError("model load soft budget exceeded")
            model = self.backend._model
            model.config.use_cache = True
            model.config.get_text_config().use_cache = True
            model.generation_config.use_cache = True
            stage = "inference"
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            costs["model_calls"] = 1
            tick = time.monotonic()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    use_cache=True,
                    max_new_tokens=1024,
                    max_time=generation_budget,
                )
            if cuda:
                torch.cuda.synchronize(self.device)
            costs["inference_seconds"] = time.monotonic() - tick
            tokens = generated[:, inputs["input_ids"].shape[1] :]
            raw = self.backend._processor.batch_decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            costs["output_tokens"] = int(tokens.shape[1])
            costs["generation_limit_reached"] = tokens.shape[1] >= 1024
            if costs["inference_seconds"] > generation_budget:
                raise TimeoutError("generation soft budget exceeded")
            return BackendResponse(raw, costs)
        except Exception as exc:
            costs["failed_stage"] = stage
            raise SceneUnderstandingError(
                getattr(exc, "code", stage + "_error"), str(exc), raw_response=raw, provenance=costs
            ) from exc
        finally:
            costs["backend_seconds"] = time.monotonic() - started
            if cuda:
                costs["peak_cuda_allocated_bytes"] = int(
                    torch.cuda.max_memory_allocated(self.device)
                )
                costs["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved(self.device))
