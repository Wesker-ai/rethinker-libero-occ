"""Shared LIBERO-Occ helpers from the er15_native experiments."""

from __future__ import annotations

from perception.scene_understanding import (
    SceneUnderstandingError,
    SceneUnderstandingResult,
    ObservationSnapshot,
    parse_scene_response,
    snapshot_from_rgb,
)

from perception.vlm_scene_provider import BackendResponse, HFTransformersBackend, SceneVLMBackend


class ER15InferenceBackend(HFTransformersBackend):
    """Enable inference KV cache for ER1.5's training-export configuration.

    Only the loaded in-memory configs are amended. The model checkpoint files,
    generic HF backend and other models keep their own behavior. The requested,
    initial and effective settings are retained even on failed attempts.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._kv_cache_initial = None

    def _cache_configuration(self):
        if self._model is None:
            return None
        return {
            "model_config": getattr(self._model.config, "use_cache", None),
            "text_config": getattr(self._model.config.get_text_config(), "use_cache", None),
            "generation_config": getattr(self._model.generation_config, "use_cache", None),
        }

    def _cache_provenance(self):
        effective = self._cache_configuration()
        return {
            "backend_specialization": "er15_runtime_inference_kv_cache",
            "kv_cache_requested": True,
            "kv_cache_effective": None
            if effective is None
            else all(v is True for v in effective.values()),
            "kv_cache_initial_configuration": self._kv_cache_initial,
            "kv_cache_effective_configuration": effective,
            "checkpoint_configuration_modified": False,
        }

    def _load(self):
        super()._load()
        if self._kv_cache_initial is None:
            self._kv_cache_initial = self._cache_configuration()
        self._model.config.use_cache = True
        self._model.config.get_text_config().use_cache = True
        self._model.generation_config.use_cache = True
        if self._cache_provenance()["kv_cache_effective"] is not True:
            raise ValueError("ER1.5 inference KV cache configuration did not become effective")

    def generate(self, **kwargs):
        try:
            response = super().generate(**kwargs)
        except SceneUnderstandingError as exc:
            raise SceneUnderstandingError(
                exc.code,
                str(exc),
                raw_response=exc.raw_response,
                provenance={**exc.provenance, **self._cache_provenance()},
            ) from exc
        return BackendResponse(
            response.raw_response, {**response.provenance, **self._cache_provenance()}
        )
