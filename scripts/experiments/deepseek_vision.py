"""Optional visual reviewer for paired development trials. Never used by the frozen student."""

import base64

import hashlib

from io import BytesIO

import json

import os

from time import monotonic

from types import SimpleNamespace

from urllib.error import HTTPError, URLError

from urllib.request import Request, urlopen

from experience_memory.model_final_answer import final_answer_text

MODEL = "deepseek-flash"

ENDPOINT = "https://api.deepseek.com/chat/completions"


class DeepSeekVision:
    def content(self, content, *, budget, temperature=None):
        parts = []
        image_hashes = []
        for item in content:
            if item["type"] == "text":
                parts.append({"type": "text", "text": item["text"]})
            elif item["type"] == "image":
                image = BytesIO()
                item["image"].save(image, format="PNG")
                data = image.getvalue()
                image_hashes.append(hashlib.sha256(data).hexdigest())
                encoded = base64.b64encode(data).decode("ascii")
                parts.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}
                )
            else:
                raise ValueError(f"Unsupported role input type: {item['type']}")
        request = Request(
            ENDPOINT,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"],
            },
            data=json.dumps(
                {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": parts}],
                    "thinking": {"type": "disabled"},
                    "max_tokens": max(budget, 1024),
                    **({"temperature": temperature} if temperature is not None else {}),
                }
            ).encode(),
        )
        started = monotonic()
        try:
            with urlopen(request, timeout=90) as reply:
                response = json.load(reply)
        except HTTPError as exc:
            raise RuntimeError(f"DeepSeek request failed with HTTP {exc.code}") from None
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"DeepSeek connection failed: {type(exc).__name__}") from None
        choice = response["choices"][0]
        raw = choice["message"].get("content") or ""
        audit = {
            "backend": "deepseek_api",
            "requested_model": MODEL,
            "reported_model": response.get("model"),
            "request_id": response.get("id"),
            "thinking": "disabled",
            "finish_reason": choice.get("finish_reason"),
            "elapsed_s": monotonic() - started,
            "usage": response.get("usage"),
            "image_sha256": image_hashes,
        }
        if temperature is not None:
            audit["temperature"] = temperature
        try:
            answer = final_answer_text(raw)
        except ValueError:
            answer = raw  # Existing schema validation also accepts a plain JSON object.
        return SimpleNamespace(raw_response=answer, request_audit=audit)


def parse_reflection(raw):
    if raw.strip().startswith("```"):
        raw = raw.strip().split("\n", 1)[1].rsplit("```", 1)[0]
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("reflection must be object")
    return value


def require_api_key():
    """The optional remote reviewer requires an explicitly supplied API key."""
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("Set DEEPSEEK_API_KEY to enable the optional visual reviewer")
