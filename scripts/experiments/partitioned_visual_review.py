"""Endpoint net-change review and adjacent-window error review, joined explicitly."""

import hashlib, json
from pathlib import Path
from PIL import Image
from experience_memory.partitioned_review import (
    EndpointReview,
    ProcessReview,
    choose_partition_frames,
    combine_review,
)

ROOT = Path(__file__).resolve().parents[2]
FINAL = (
    "\nReturn the requested final JSON inside one <answer>...</answer> tag. No extra final answers."
)
PROMPT_VERSION = "v3_full_task"


def review_prompt(stage, schema):
    text = (ROOT / f"src/forge/prompts/thinker_{stage}_review_v2.md").read_text()
    task = "Benchmark instruction (verbatim): pick up the milk and place it in the basket. Move the whole closed milk container into the basket. This task does not request pouring liquid, opening a container, or moving other objects into the basket.\n"
    return (
        task
        + text
        + "\nRequired JSON schema:\n"
        + json.dumps(schema.model_json_schema(), ensure_ascii=False)
        + FINAL
    )


def review_episode(out, report, label="F", *, model_key="qwen3vl", backend=None, output_dir=None):
    out = Path(out)
    dest = Path(output_dir) if output_dir else out / "partitioned_review"
    dest.mkdir(parents=True, exist_ok=False)
    path = dest / "results.json"
    manifest = json.loads((out / "frame_manifest.json").read_text())
    audit = {
        "status": "started",
        "schema": "partitioned_episode_review/v2",
        "model_key": model_key,
        "prompt_version": PROMPT_VERSION,
        "input_partition": "endpoint external-only; intermediate adjacent paired views; recorded task state joined after vision",
        "endpoint": {},
        "process_windows": [],
        "official_task_state_to_visual_model": False,
        "evaluator_state_to_model": False,
    }

    def save():
        path.write_text(json.dumps(audit, ensure_ascii=False, indent=2, default=str))

    save()
    try:
        endpoints, windows = choose_partition_frames(manifest)
    except ValueError as exc:
        audit.update(status="not_run_insufficient_execution_frames", error=str(exc))
        audit["parsed"] = combine_review(None, [], official_task_success=report["task_success"])
        audit["audit_path"] = str(path)
        save()
        return audit
    own_backend = backend is None
    if own_backend:
        from experiments.er_role_comparison_20261103 import Backend

        backend = Backend(model_key)

    def source(row, camera):
        file = out / row["file"]
        im = Image.open(file).convert("RGB")
        if im.width % 2:
            raise ValueError("paired source layout requires equal camera widths")
        if camera == "agentview":
            im = im.crop((0, 0, im.width // 2, im.height))
        return im, {
            "file": str(file),
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "control_step": row["control_step"],
            "vla_step": row["vla_step"],
            "camera": camera,
            "provided_rgb_sha256": hashlib.sha256(im.tobytes()).hexdigest(),
            "provided_size": list(im.size),
        }

    try:
        content = []
        refs = []
        for name, row in zip(("START", "END"), endpoints):
            im, ref = source(row, "agentview")
            im.save(dest / (name + ".png"))
            ref["image_id"] = name
            refs.append(ref)
            content.extend(
                [
                    {"type": "text", "text": name + " stationary external camera"},
                    {"type": "image", "image": im},
                ]
            )
        prompt = review_prompt("endpoint", EndpointReview)
        audit["endpoint"] = {"status": "started", "source_refs": refs, "prompt": prompt}
        save()
        try:
            response = backend.content(content + [{"type": "text", "text": prompt}], budget=900)
            audit["endpoint"].update(raw=response.raw_response, provenance=response.provenance)
            result = EndpointReview.model_validate_json(response.raw_response)
            audit["endpoint"].update(
                status="parsed_candidate", analysis=result.model_dump(mode="json")
            )
        except Exception as exc:
            audit["endpoint"].update(
                status="invalid_or_failed", error_type=type(exc).__name__, error=str(exc)[:700]
            )
        save()
        process_prompt = review_prompt("process", ProcessReview)
        for i, pair in enumerate(windows):
            content = []
            refs = []
            for j, frame in enumerate(pair):
                im, ref = source(frame, "agentview_and_wrist")
                name = f"M{i}_{j}"
                ref["image_id"] = name
                im.save(dest / (name + ".png"))
                refs.append(ref)
                content.extend(
                    [
                        {
                            "type": "text",
                            "text": name + f" control_step={frame['control_step']}, paired views",
                        },
                        {"type": "image", "image": im},
                    ]
                )
            row = {
                "window": i,
                "status": "started",
                "source_refs": refs,
                "step_gap": pair[1]["control_step"] - pair[0]["control_step"],
                "prompt": process_prompt,
            }
            audit["process_windows"].append(row)
            save()
            try:
                response = backend.content(
                    content + [{"type": "text", "text": process_prompt}], budget=800
                )
                row.update(raw=response.raw_response, provenance=response.provenance)
                row.update(
                    status="parsed_candidate",
                    analysis=ProcessReview.model_validate_json(response.raw_response).model_dump(
                        mode="json"
                    ),
                )
            except Exception as exc:
                row.update(
                    status="invalid_or_failed", error_type=type(exc).__name__, error=str(exc)[:700]
                )
            save()
        audit["parsed"] = combine_review(
            audit["endpoint"].get("analysis"),
            audit["process_windows"],
            official_task_success=report["task_success"],
        )
        audit["status"] = (
            "complete_candidate_unverified"
            if audit["endpoint"]["status"] == "parsed_candidate"
            and all(x["status"] == "parsed_candidate" for x in audit["process_windows"])
            else "partial_or_invalid"
        )
    finally:
        audit["audit_path"] = str(path)
        save()
        if own_backend and backend.model is not None:
            del backend.model
            import torch

            torch.cuda.empty_cache()
    return audit
