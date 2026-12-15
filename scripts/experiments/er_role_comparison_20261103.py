"""Shared LIBERO-Occ helpers from the er_role_comparison_20261103 experiments."""

import argparse, hashlib, json, os, sys, time

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from experience_memory.model_final_answer import final_answer_text

from perception.occ_reasoning_probe import MODELS, RGBInput, STRUCTURED_PROMPT, validate_cpu_inputs

from perception.vlm_scene_provider import BackendResponse

from experience_memory.local_role_model import gpu_inference_lease

SUFFIX = "\nReturn the final requested JSON object inside exactly one <answer>...</answer> tag. Do not put any other final answer outside these tags. Keep explanations concise."


class Backend:
    def __init__(self, key):
        from transformers import AutoProcessor, AutoConfig

        self.key = key
        self.ck = ROOT / MODELS[key]["directory"]
        self.device = "cuda:0"
        self.native = AutoProcessor.from_pretrained(self.ck, local_files_only=True)
        self.native_config = AutoConfig.from_pretrained(self.ck, local_files_only=True)
        self.model = None
        self.processor = None
        self.calls = []

    def generate_inputs(self, inputs, rendered, budget=1536):
        import torch
        from transformers import Qwen3VLForConditionalGeneration

        if self.model is None:
            self.model = (
                Qwen3VLForConditionalGeneration.from_pretrained(
                    self.ck, dtype=torch.bfloat16, local_files_only=True
                )
                .to(self.device)
                .eval()
            )
            self.model.config.use_cache = True
            self.model.config.get_text_config().use_cache = True
            self.model.generation_config.use_cache = True
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        n = int(inputs["input_ids"].shape[-1])
        audit = {
            "input_tokens": n,
            "image_grid_thw": inputs["image_grid_thw"].tolist()
            if "image_grid_thw" in inputs
            else None,
            "pixel_values_shape": list(inputs["pixel_values"].shape)
            if "pixel_values" in inputs
            else None,
            "rendered_chat_template": rendered,
            "max_new_tokens": budget,
            "repetition_penalty": 1.08,
            "prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
        }
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            result = self.model.generate(
                **inputs,
                do_sample=False,
                use_cache=True,
                max_new_tokens=budget,
                repetition_penalty=1.08,
                max_time=180,
            )
        tokens = result[0, n:]
        raw = self.native.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        audit.update(
            raw_model_output=raw,
            output_tokens=int(tokens.shape[0]),
            generation_limit_reached=int(tokens.shape[0]) >= budget,
            elapsed_s=time.monotonic() - start,
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
            peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
            kv_cache_effective=all(
                (
                    self.model.config.use_cache,
                    self.model.config.get_text_config().use_cache,
                    self.model.generation_config.use_cache,
                )
            ),
        )
        self.calls.append(audit)
        try:
            text = final_answer_text(raw)
        except ValueError:
            audit["final_wrapper_error"] = True
            text = raw
        return BackendResponse(text, audit)

    def generate_budgeted(self, images, **budgets):
        self.processor.native_processor = self.native
        self.processor.native_config = self.native_config
        self.processor.prompt += SUFFIX
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": Image.frombytes("RGB", (im.width, im.height), im.rgb_bytes),
                    }
                    for im in images
                ]
                + [{"type": "text", "text": STRUCTURED_PROMPT}],
            }
        ]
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
        cpu = validate_cpu_inputs(
            inputs, config=self.native_config, processor=self.native, expected_images=2
        )
        response = self.generate_inputs(inputs, rendered)
        response.provenance.update(cpu)
        return response

    def content(self, content, budget=1536):
        messages = [{"role": "user", "content": content}]
        rendered = self.native.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.native.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        with gpu_inference_lease():
            return self.generate_inputs(inputs, rendered, budget)
