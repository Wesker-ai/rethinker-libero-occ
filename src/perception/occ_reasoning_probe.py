"""Shared LIBERO-Occ helpers from the occ_reasoning_probe experiments."""

from __future__ import annotations

from dataclasses import dataclass

import hashlib

import json

import time

from perception.scene_understanding import SceneUnderstandingError

from perception.vlm_scene_provider import BackendResponse, HFTransformersBackend

from perception.er15_native import ER15InferenceBackend

MAX_NEW_TOKENS = 1024

TIMEOUT_SECONDS = 300.0

OPEN_PROMPT = (
    "Task: Put the milk carton in the basket. You are advising a robot from the supplied current RGB image(s). "
    "Briefly state directly visible task-relevant evidence, remaining uncertainty, and the single next step you recommend. "
    "Use only the supplied images and task; distinguish observations from guesses. "
    "You may recommend getting more evidence or stopping. Return a concise final answer inside <answer>...</answer>."
)

STRUCTURED_PROMPT = (
    "Task: Put the milk carton in the basket. You are advising a robot from the supplied current RGB image(s). "
    "Use only the supplied images and task; distinguish observations from guesses. "
    "Return a concise final answer as one JSON object inside <answer>...</answer>, with exactly this schema:\n"
    '{"observations": ["directly visible task-relevant evidence"], '
    '"target_status": "localized|partly_visible|not_localized|unknown", '
    '"hypotheses": [{"claim": "tentative claim", "status": "hypothesis", '
    '"visual_basis": "visible basis or why uncertain", "verification": "evidence needed to check the claim"}], '
    '"next_step": {"kind": "observe|manipulate|complete|stop", "proposal": "one next step", '
    '"information_needed": ["missing prerequisite or uncertainty"], "basis": "brief decision basis"}, '
    '"stop_reason": null}\n'
    "Select one listed value for target_status and next_step.kind; observations, hypotheses and information_needed may be empty lists. "
    "Hypotheses are unverified claims, not established facts. List missing prerequisites for any proposed manipulation in information_needed. "
    "Not detecting a target does not establish that it is absent. You may recommend getting more evidence or stopping. "
    "stop_reason is null or a short string. Give a brief decision basis, without a detailed reasoning trace."
)

MODELS = {
    "er15": {
        "model_id": "IffYuan/Embodied-R1.5",
        "revision": "c6765aae9ff10325b1764d45b8682e6cccaacad8",
        "directory": "models/embodied-r1.5-c6765aae9ff1",
    },
    "qwen3vl": {
        "model_id": "Qwen/Qwen3-VL-8B-Instruct",
        "revision": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        "directory": "models/qwen3-vl-8b-instruct-0c351dd01ed8",
    },
}


@dataclass(frozen=True)
class RGBInput:
    rgb_bytes: bytes
    width: int
    height: int

    def __post_init__(self):
        if (
            type(self.rgb_bytes) is not bytes
            or type(self.width) is not int
            or type(self.height) is not int
            or self.width <= 0
            or self.height <= 0
            or len(self.rgb_bytes) != self.width * self.height * 3
        ):
            raise ValueError(
                "RGBInput requires immutable RGB bytes and positive matching image dimensions"
            )

    @property
    def sha256(self):
        return hashlib.sha256(self.rgb_bytes).hexdigest()


def validate_cpu_inputs(inputs, *, config, processor, expected_images: int) -> dict:
    """Fail before moving input tensors to CUDA on token or image-grid mismatch."""
    import torch

    ids = inputs["input_ids"]
    vocab = config.get_text_config().vocab_size
    if (
        ids.ndim != 2
        or ids.shape[0] != 1
        or ids.numel() == 0
        or ids.device.type != "cpu"
        or ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("CPU validation requires exactly one nonempty CPU token sequence")
    if int(ids.min()) < 0 or int(ids.max()) >= vocab:
        raise ValueError("input token ID lies outside model vocabulary")
    grid = inputs["image_grid_thw"]
    if (
        grid.device.type != "cpu"
        or grid.dtype not in (torch.int32, torch.int64)
        or grid.ndim != 2
        or list(grid.shape) != [expected_images, 3]
        or not bool(torch.all(grid > 0))
    ):
        raise ValueError("CPU image-grid count does not match separate input images")
    merge = processor.image_processor.merge_size
    if (
        type(merge) is not int
        or merge <= 0
        or any(int(torch.prod(row)) % (merge * merge) for row in grid)
    ):
        raise ValueError("image grids are incompatible with merge size")
    expected_tokens = sum(int(torch.prod(row)) // (merge * merge) for row in grid)
    actual_tokens = int((ids == config.image_token_id).sum())
    if actual_tokens != expected_tokens:
        raise ValueError("image token count differs from image grids")
    special = {}
    for name, token in (
        ("image", "<|image_pad|>"),
        ("video", "<|video_pad|>"),
        ("vision_start", "<|vision_start|>"),
        ("vision_end", "<|vision_end|>"),
    ):
        expected = getattr(config, name + "_token_id")
        actual = processor.tokenizer.convert_tokens_to_ids(token)
        if expected != actual or not 0 <= actual < vocab:
            raise ValueError(f"{name} token ID differs between tokenizer and model config")
        special[name] = actual
    if any(
        int((ids == special[name]).sum()) != expected_images
        for name in ("vision_start", "vision_end")
    ):
        raise ValueError("vision start/end token count differs from input image count")
    if processor.tokenizer.eos_token_id != config.get_text_config().eos_token_id:
        raise ValueError("EOS token ID differs between tokenizer and model config")
    return {
        "cpu_validation_passed_before_cuda": True,
        "input_tokens": int(ids.shape[1]),
        "input_ids_min": int(ids.min()),
        "input_ids_max": int(ids.max()),
        "model_vocab_size": vocab,
        "input_ids_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        "image_grid_thw": grid.tolist(),
        "separate_input_images": expected_images,
        "image_token_count": actual_tokens,
        "expected_image_token_count": expected_tokens,
        "special_token_ids": special,
        "eos_token_id": processor.tokenizer.eos_token_id,
    }


class MultiImageReasoningBackend:
    """CPU-validated one/two-image generation; no hidden retry or image collage."""

    def __init__(self, checkpoint: str, *, model_key: str, revision: str, device="cuda"):
        if model_key not in MODELS:
            raise ValueError("unsupported diagnostic model")
        self.checkpoint, self.model_key, self.device = checkpoint, model_key, device
        cls = ER15InferenceBackend if model_key == "er15" else HFTransformersBackend
        self.backend = cls(
            checkpoint, revision=revision, device=device, dtype="bfloat16", local_files_only=True
        )
        self.processor, self.config = None, None

    def generate(self, *, images: tuple[RGBInput, ...], prompt: str) -> BackendResponse:
        started = time.perf_counter()
        costs = {
            "model_calls": 0,
            "input_tokens": None,
            "output_tokens": None,
            "load_seconds": 0.0,
            "preprocess_seconds": 0.0,
            "inference_seconds": 0.0,
            "kv_cache_requested": True,
            "kv_cache_effective": None,
            "cpu_validation_passed_before_cuda": False,
            "peak_cuda_allocated_bytes": None,
            "peak_cuda_reserved_bytes": None,
            "timeout_contract": "soft_generation_deadline_and_post_return_wall_clock_check",
            "cuda_memory_scope": "current_process_torch_allocator_including_loaded_model",
        }
        stage, raw, cuda, torch = "processor_load", None, False, None
        inference_started, loading = None, None
        try:
            import torch
            from PIL import Image

            if not 1 <= len(images) <= 2 or any(
                not isinstance(image, RGBInput) for image in images
            ):
                raise ValueError("one or two immutable RGB images required")
            if prompt not in (OPEN_PROMPT, STRUCTURED_PROMPT):
                raise ValueError("only preregistered fixed prompts are allowed")
            if self.processor is None:
                from transformers import AutoProcessor, AutoConfig

                self.config = AutoConfig.from_pretrained(
                    self.checkpoint, local_files_only=True, trust_remote_code=False
                )
                self.processor = AutoProcessor.from_pretrained(
                    self.checkpoint, local_files_only=True, trust_remote_code=False
                )
            stage = "preprocess"
            content = [
                {
                    "type": "image",
                    "image": Image.frombytes("RGB", (image.width, image.height), image.rgb_bytes),
                }
                for image in images
            ]
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
            rendered = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            if not isinstance(rendered, str):
                raise ValueError("chat template did not render one string")
            template = getattr(self.processor, "chat_template", None)
            if template is None:
                template = getattr(self.processor.tokenizer, "chat_template", None)
            serialized_template = (
                template if isinstance(template, str) else json.dumps(template, sort_keys=True)
            )
            costs.update(
                {
                    "rendered_chat_template": rendered,
                    "rendered_chat_template_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                    "chat_template_sha256": hashlib.sha256(
                        serialized_template.encode()
                    ).hexdigest(),
                    "chat_template_definition": template,
                }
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
                    expected_images=len(images),
                )
            )
            costs["preprocess_seconds"] = time.perf_counter() - started
            # No CUDA operation, weight loading or device transfer occurs before
            # this CPU validation. Input paths and audit IDs never enter content.
            cuda = self.device.startswith("cuda") and torch.cuda.is_available()
            if cuda:
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            stage = "load"
            loading = time.perf_counter()
            self.backend._load()
            model = self.backend._model
            initial = {
                "model": getattr(model.config, "use_cache", None),
                "text": getattr(model.config.get_text_config(), "use_cache", None),
                "generation": getattr(model.generation_config, "use_cache", None),
            }
            model.config.use_cache = True
            model.config.get_text_config().use_cache = True
            model.generation_config.use_cache = True
            costs["kv_cache_configuration_before_common_override"] = initial
            costs["kv_cache_effective"] = all(
                x is True
                for x in (
                    model.config.use_cache,
                    model.config.get_text_config().use_cache,
                    model.generation_config.use_cache,
                )
            )
            costs["ER_specialized_backend_cache"] = (
                self.backend._cache_provenance() if self.model_key == "er15" else None
            )
            if costs["kv_cache_effective"] is not True:
                raise ValueError("inference cache setting is ineffective")
            costs["load_seconds"] = time.perf_counter() - loading
            stage = "device_transfer"
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            remaining = TIMEOUT_SECONDS - (time.perf_counter() - started)
            if remaining <= 0:
                raise SceneUnderstandingError("timeout", "budget elapsed before generation")
            stage = "inference"
            costs["model_calls"] = 1
            inference_started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    use_cache=True,
                    max_new_tokens=MAX_NEW_TOKENS,
                    max_time=remaining,
                )
            if cuda:
                torch.cuda.synchronize(self.device)
            costs["inference_seconds"] = time.perf_counter() - inference_started
            stage = "decode"
            n = costs["input_tokens"]
            if generated.ndim != 2 or generated.shape[0] != 1 or generated.shape[1] < n:
                raise ValueError("invalid generated sequence shape")
            new = generated[:, n:]
            costs["output_tokens"] = int(new.shape[1])
            costs["generated_token_ids"] = new.detach().cpu().tolist()
            costs["generation_limit_reached"] = new.shape[1] >= MAX_NEW_TOKENS
            raw = self.backend._processor.batch_decode(
                new, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            if time.perf_counter() - started > TIMEOUT_SECONDS:
                raise SceneUnderstandingError("timeout", "call exceeded end-to-end budget")
            return BackendResponse(raw, costs)
        except Exception as exc:
            costs["failed_stage"] = stage
            if loading is not None and costs["load_seconds"] == 0:
                costs["load_seconds"] = time.perf_counter() - loading
            if inference_started is not None and costs["inference_seconds"] == 0:
                costs["inference_seconds"] = time.perf_counter() - inference_started
            raise SceneUnderstandingError(
                getattr(exc, "code", stage + "_error"), str(exc), raw_response=raw, provenance=costs
            ) from exc
        finally:
            costs["backend_seconds"] = time.perf_counter() - started
            if cuda:
                costs["peak_cuda_allocated_bytes"] = int(
                    torch.cuda.max_memory_allocated(self.device)
                )
                costs["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved(self.device))
