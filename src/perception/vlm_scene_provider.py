"""Shared LIBERO-Occ helpers from the vlm_scene_provider experiments."""

from __future__ import annotations

from dataclasses import dataclass

import time

from typing import Any, Protocol

from perception.scene_understanding import (
    COORDINATE_CONVENTION,
    SceneUnderstandingError,
    SceneUnderstandingResult,
    parse_scene_response,
    snapshot_from_rgb,
)


@dataclass(frozen=True)
class BackendResponse:
    raw_response: str
    provenance: dict[str, Any]


class SceneVLMBackend(Protocol):
    """Backends receive no paths, scene metadata, depth, actors, or history."""

    def generate(
        self,
        *,
        rgb_bytes: bytes,
        width: int,
        height: int,
        prompt: str,
        max_new_tokens: int,
        timeout_seconds: float,
    ) -> BackendResponse: ...


class HFTransformersBackend:
    """Single local frozen image-text model, loaded lazily and cached.

    HF max_time is a *soft* generation deadline checked between decoding steps.
    Loading/preprocessing and a single GPU operation cannot be preempted here.
    End-to-end overruns are explicitly failed after return; callers needing a
    hard process deadline must supervise the experiment process externally.
    """

    def __init__(
        self,
        checkpoint: str,
        *,
        revision: str | None,
        device: str,
        dtype: str,
        local_files_only: bool,
    ) -> None:
        self.checkpoint, self.revision = checkpoint, revision
        self.device, self.dtype, self.local_files_only = device, dtype, local_files_only
        self._processor: Any = None
        self._model: Any = None
        self._resolved_revision: str | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        options: dict[str, Any] = {
            "local_files_only": self.local_files_only,
            "trust_remote_code": False,
        }
        if self.revision is not None:
            options["revision"] = self.revision
        processor = AutoProcessor.from_pretrained(self.checkpoint, **options)
        dtype = self.dtype if self.dtype == "auto" else getattr(torch, self.dtype)
        model = AutoModelForImageTextToText.from_pretrained(self.checkpoint, dtype=dtype, **options)
        model.to(self.device)
        model.eval()
        self._resolved_revision = getattr(model.config, "_commit_hash", None)
        self._processor, self._model = processor, model

    def generate(
        self,
        *,
        rgb_bytes: bytes,
        width: int,
        height: int,
        prompt: str,
        max_new_tokens: int,
        timeout_seconds: float,
    ) -> BackendResponse:
        started = time.perf_counter()
        cost: dict[str, Any] = {
            "backend_kind": "huggingface_transformers",
            "model_calls": 0,
            "input_tokens": None,
            "output_tokens": None,
            "load_seconds": 0.0,
            "inference_seconds": 0.0,
            "peak_cuda_allocated_bytes": None,
            "peak_cuda_reserved_bytes": None,
            "resolved_revision": self._resolved_revision,
            "timeout_contract": "soft_generation_deadline_and_post_return_wall_clock_check",
            "cuda_memory_scope": "current_process_torch_allocator_across_load_preprocess_generate_decode",
            "cuda_baseline_allocated_bytes": None,
            "cuda_baseline_reserved_bytes": None,
        }
        stage, raw = "load", None
        cuda = False
        torch: Any = None
        inference_started: float | None = None
        try:
            import torch

            cuda = self.device.startswith("cuda") and torch.cuda.is_available()
            if cuda:
                torch.cuda.synchronize(self.device)
                cost["cuda_baseline_allocated_bytes"] = int(
                    torch.cuda.memory_allocated(self.device)
                )
                cost["cuda_baseline_reserved_bytes"] = int(torch.cuda.memory_reserved(self.device))
                torch.cuda.reset_peak_memory_stats(self.device)
            self._load()
            loaded = time.perf_counter()
            cost["load_seconds"] = loaded - started
            cost["resolved_revision"] = self._resolved_revision
            from PIL import Image

            stage = "preprocess"
            image = Image.frombytes("RGB", (width, height), rgb_bytes)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            input_ids = inputs["input_ids"]
            if len(input_ids.shape) != 2 or input_ids.shape[0] != 1:
                raise ValueError("HF backend requires exactly one input sequence")
            input_length = int(input_ids.shape[1])
            cost["input_tokens"] = input_length
            cost["processor_image_grid_thw"] = (
                inputs["image_grid_thw"].detach().cpu().tolist()
                if "image_grid_thw" in inputs
                else None
            )
            remaining = timeout_seconds - (time.perf_counter() - started)
            if remaining <= 0:
                raise SceneUnderstandingError("timeout", "deadline elapsed before generation")
            stage = "inference"
            cost["model_calls"] = 1
            inference_started = time.perf_counter()
            with torch.inference_mode():
                generated = self._model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False, max_time=remaining
                )
            if cuda:
                torch.cuda.synchronize(self.device)
            cost["inference_seconds"] = time.perf_counter() - inference_started
            stage = "decode"
            if (
                len(generated.shape) != 2
                or generated.shape[0] != 1
                or generated.shape[1] < input_length
            ):
                raise ValueError("HF backend returned invalid generated sequence shape")
            new_tokens = generated[:, input_length:]
            cost["output_tokens"] = int(new_tokens.shape[1])
            cost["generation_limit_reached"] = new_tokens.shape[1] >= max_new_tokens
            raw = self._processor.batch_decode(
                new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            if time.perf_counter() - started > timeout_seconds:
                raise SceneUnderstandingError("timeout", "inference exceeded end-to-end deadline")
            return BackendResponse(raw, cost)
        except Exception as exc:
            if stage == "load":
                cost["load_seconds"] = time.perf_counter() - started
            if inference_started is not None and cost["inference_seconds"] == 0:
                cost["inference_seconds"] = time.perf_counter() - inference_started
            cost["failed_stage"] = stage
            cost["backend_seconds"] = time.perf_counter() - started
            if cuda:
                cost["peak_cuda_allocated_bytes"] = int(
                    torch.cuda.max_memory_allocated(self.device)
                )
                cost["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved(self.device))
            code = exc.code if isinstance(exc, SceneUnderstandingError) else f"{stage}_error"
            # A single failed attempt remains failed. No alternate model/API/parser.
            raise SceneUnderstandingError(
                code, str(exc), raw_response=raw, provenance=cost
            ) from exc
        finally:
            cost["backend_seconds"] = time.perf_counter() - started
            if cuda:
                cost["peak_cuda_allocated_bytes"] = int(
                    torch.cuda.max_memory_allocated(self.device)
                )
                cost["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved(self.device))
