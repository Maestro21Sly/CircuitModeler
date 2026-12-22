#!/usr/bin/env python3
"""Run a first-pass VLM experiment over rendered figure-grounded benchmark pages."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.init_run_dir import create_run_dir  # noqa: E402
from src.utils.io import read_jsonl, write_json, write_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--label",
        default="vlm_figure_understanding",
        help="Run label used when creating a tracked run directory.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional existing run directory. If omitted, a new one is created.",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=ROOT / "outputs" / "runs",
        help="Base directory for tracked run output.",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Optional notes stored in the run manifest.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=ROOT / "data" / "vlm" / "figure_manifest_rendered.jsonl",
        help="Rendered figure-manifest JSONL path.",
    )
    parser.add_argument(
        "--vlm-provider",
        choices=["huggingface", "openai_compatible"],
        default="huggingface",
        help=(
            "VLM backend. 'huggingface' loads a local checkpoint (needs a GPU); "
            "'openai_compatible' sends the figure to any remote OpenAI-style multimodal "
            "/chat/completions endpoint (hosted Qwen2.5-VL NIM, a multimodal gateway, or vLLM)."
        ),
    )
    parser.add_argument(
        "--hf-model",
        default=None,
        help="Local Hugging Face VLM checkpoint path or model id (required for --vlm-provider huggingface).",
    )
    parser.add_argument(
        "--llm-base-url",
        default=None,
        help="Base URL for --vlm-provider openai_compatible, e.g. http://host:8000/v1.",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Multimodal model name to request from the openai_compatible endpoint (e.g. qwen2.5-vl-7b-instruct).",
    )
    parser.add_argument(
        "--llm-api-key-env",
        default="CM_LLM_API_KEY",
        help=(
            "Name of the environment variable holding the API key for the openai_compatible endpoint. "
            "The key value is read from the environment, never passed on the command line."
        ),
    )
    parser.add_argument(
        "--prompt-style",
        choices=["grounded_hints", "structured_json", "topology_only", "component_focus"],
        default="structured_json",
        help="Prompt template for the VLM run.",
    )
    parser.add_argument("--hf-max-new-tokens", type=int, default=256)
    parser.add_argument("--hf-temperature", type=float, default=0.0)
    parser.add_argument("--hf-top-p", type=float, default=1.0)
    parser.add_argument("--hf-device-map", default="auto")
    parser.add_argument("--hf-torch-dtype", default="auto")
    parser.add_argument("--hf-trust-remote-code", action="store_true")
    parser.add_argument("--hf-local-files-only", action="store_true")
    parser.add_argument(
        "--min-pixels",
        type=int,
        default=256 * 28 * 28,
        help="Minimum visual token budget hint passed to the Qwen processor.",
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=896 * 28 * 28,
        help="Maximum visual token budget hint passed to the Qwen processor to reduce OOM risk.",
    )
    parser.add_argument(
        "--max-image-side",
        type=int,
        default=1600,
        help="If the rendered page exceeds this width or height, downscale it before inference.",
    )
    parser.add_argument(
        "--auto-crop-content",
        action="store_true",
        help="Heuristically crop the rendered page toward the densest non-white content region before inference.",
    )
    parser.add_argument(
        "--crop-pad",
        type=int,
        default=32,
        help="Padding in pixels applied around the heuristic content crop.",
    )
    parser.add_argument(
        "--candidate-rank",
        type=int,
        default=0,
        help="Which rendered candidate page to use per row (0-indexed).",
    )
    parser.add_argument("--first-n", type=int, default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--log-every",
        type=int,
        default=5,
        help="Print progress every N processed examples.",
    )
    return parser.parse_args()


def update_manifest(run_dir: Path, payload: dict) -> None:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(payload)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def resolve_dtype(dtype_name: str):
    if dtype_name == "auto":
        return "auto"
    import torch

    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")
    return mapping[dtype_name]


def build_prompt(row: dict, *, prompt_style: str) -> str:
    question = str(row.get("clean_question_text") or "").strip()
    circuit_description = str(row.get("circuit_description") or "").strip()
    figure_refs = ", ".join(row.get("figure_refs", []))
    reference_data = row.get("reference_device_data", [])
    reference_payload = json.dumps(reference_data, indent=2, ensure_ascii=True) if reference_data else "[]"

    shared = (
        "You are helping interpret a circuit figure for an analog electronics benchmark.\n"
        f"Benchmark id: {row.get('id')}\n"
        f"Figure references: {figure_refs or 'unknown'}\n"
        f"Question: {question}\n"
        f"Circuit description: {circuit_description or 'not available'}\n"
        "Figure-linked reference device data:\n"
        f"{reference_payload}\n"
    )
    if prompt_style == "grounded_hints":
        return (
            shared
            + "\nDescribe the visible circuit structure and extract figure-grounded hints that could help a downstream text parser. "
            "Focus on components, connections, supplies, labels, and any visible device parameters."
        )
    if prompt_style == "topology_only":
        return (
            shared
            + "\nReturn valid JSON with keys: "
            '\"visible_components\" (list of strings), '
            '\"topology_hint\" (string), '
            '\"grounded_summary\" (string). '
            "Focus on the circuit family or stage type visible in the figure. "
            "Do not list speculative labels. Keep the response short and image-grounded."
        )
    if prompt_style == "component_focus":
        return (
            shared
            + "\nReturn valid JSON with keys: "
            '\"visible_components\" (list of strings), '
            '\"visible_connections\" (list of strings), '
            '\"visible_labels_or_values\" (list of strings), '
            '\"device_data_hint\" (list of strings), '
            '\"topology_hint\" (string), '
            '\"grounded_summary\" (string). '
            "Focus first on explicitly visible devices, passive elements, sources, supplies, and labeled connections. "
            "Use short literal phrases copied or paraphrased from what is visible. "
            "Only give a topology hint if the circuit family is visually clear."
        )
    return (
        shared
        + "\nReturn valid JSON with keys: "
        '\"visible_components\" (list of strings), '
        '\"visible_connections\" (list of strings), '
        '\"visible_labels_or_values\" (list of strings), '
        '\"topology_hint\" (string), '
        '\"device_data_hint\" (list of strings), '
        '\"grounded_summary\" (string). '
        "Only include information grounded in the image or the provided question context."
    )


def load_pipeline(args: argparse.Namespace):
    from transformers import AutoProcessor, pipeline

    dtype = resolve_dtype(args.hf_torch_dtype)
    processor = AutoProcessor.from_pretrained(
        args.hf_model,
        trust_remote_code=args.hf_trust_remote_code,
        local_files_only=args.hf_local_files_only,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    pipeline_kwargs = {
        "task": "image-text-to-text",
        "model": args.hf_model,
        "processor": processor,
        "device_map": args.hf_device_map,
        "trust_remote_code": args.hf_trust_remote_code,
        "local_files_only": args.hf_local_files_only,
    }
    if dtype != "auto":
        pipeline_kwargs["dtype"] = dtype
    return pipeline(
        **pipeline_kwargs,
    )


def _compute_projection_bbox(image, *, crop_pad: int) -> tuple[int, int, int, int] | None:
    from PIL import ImageOps

    grayscale = ImageOps.grayscale(image)
    width, height = grayscale.size
    pixels = grayscale.load()

    row_scores = []
    for y in range(height):
        darkness = 0
        for x in range(width):
            darkness += 255 - pixels[x, y]
        row_scores.append(darkness / max(width, 1))

    col_scores = []
    for x in range(width):
        darkness = 0
        for y in range(height):
            darkness += 255 - pixels[x, y]
        col_scores.append(darkness / max(height, 1))

    if not row_scores or not col_scores:
        return None

    row_threshold = max(row_scores) * 0.35
    col_threshold = max(col_scores) * 0.35

    active_rows = [idx for idx, score in enumerate(row_scores) if score >= row_threshold]
    active_cols = [idx for idx, score in enumerate(col_scores) if score >= col_threshold]
    if not active_rows or not active_cols:
        return None

    left = max(0, min(active_cols) - crop_pad)
    top = max(0, min(active_rows) - crop_pad)
    right = min(width, max(active_cols) + crop_pad + 1)
    bottom = min(height, max(active_rows) + crop_pad + 1)
    if right - left < width * 0.15 or bottom - top < height * 0.15:
        return None
    return left, top, right, bottom


def maybe_resize_image(
    image_path: str,
    *,
    max_image_side: int,
    auto_crop_content: bool,
    crop_pad: int,
) -> str:
    if max_image_side <= 0:
        return image_path
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return image_path

    source = Path(image_path)
    with Image.open(source) as image:
        working = image.convert("RGB")
        if auto_crop_content:
            projection_bbox = _compute_projection_bbox(working, crop_pad=crop_pad)
            if projection_bbox is None:
                grayscale = ImageOps.grayscale(working)
                inverted = ImageOps.invert(grayscale)
                bbox = inverted.getbbox()
                if bbox is not None:
                    left = max(0, bbox[0] - crop_pad)
                    top = max(0, bbox[1] - crop_pad)
                    right = min(working.size[0], bbox[2] + crop_pad)
                    bottom = min(working.size[1], bbox[3] + crop_pad)
                    projection_bbox = (left, top, right, bottom)
            if projection_bbox is not None:
                working = working.crop(projection_bbox)

        width, height = working.size
        resized = working.copy()
        if max(width, height) > max_image_side:
            resized.thumbnail((max_image_side, max_image_side))
        elif not auto_crop_content:
            return image_path

        tmp_dir = Path(tempfile.gettempdir()) / "vlm_image_resizes"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        suffix = "crop" if auto_crop_content else "resize"
        resized_path = tmp_dir / f"{source.stem}_{suffix}_max{max_image_side}.png"
        resized.save(resized_path)
        return str(resized_path)


def run_generation(generator, *, prompt: str, image_path: str, args: argparse.Namespace) -> str:
    resized_image_path = maybe_resize_image(
        image_path,
        max_image_side=args.max_image_side,
        auto_crop_content=args.auto_crop_content,
        crop_pad=args.crop_pad,
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "path": resized_image_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    result = generator(
        text=messages,
        max_new_tokens=args.hf_max_new_tokens,
        return_full_text=False,
    )
    generated = result[0].get("generated_text")
    if isinstance(generated, list):
        for message in reversed(generated):
            if isinstance(message, dict) and message.get("role") == "assistant":
                content = message.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts: list[str] = []
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "text":
                            text = item.get("text")
                            if isinstance(text, str):
                                parts.append(text)
                    if parts:
                        return "\n".join(parts)
        return json.dumps(generated, ensure_ascii=True)
    if isinstance(generated, str):
        return generated
    return json.dumps(result[0], ensure_ascii=True)


def run_remote_generation(client, *, prompt: str, image_path: str, args: argparse.Namespace) -> str:
    """Generate a VLM response through a remote OpenAI-compatible endpoint."""
    resized_image_path = maybe_resize_image(
        image_path,
        max_image_side=args.max_image_side,
        auto_crop_content=args.auto_crop_content,
        crop_pad=args.crop_pad,
    )
    return client.generate(prompt=prompt, image_path=resized_image_path)


def select_rows(rows: list[dict], *, first_n: int | None) -> list[dict]:
    usable = [
        row
        for row in rows
        if row.get("rendered_candidate_pages")
        and len(row["rendered_candidate_pages"]) > 0
    ]
    if first_n is not None:
        return usable[:first_n]
    return usable


def main() -> int:
    args = parse_args()
    if args.vlm_provider == "huggingface" and not args.hf_model:
        raise SystemExit("--hf-model is required when using --vlm-provider huggingface.")
    if args.vlm_provider == "openai_compatible" and (not args.llm_base_url or not args.llm_model):
        raise SystemExit(
            "--llm-base-url and --llm-model are required when using --vlm-provider openai_compatible."
        )
    if args.run_dir is None:
        run_dir, _ = create_run_dir(label=args.label, base_dir=args.base_dir, notes=args.notes)
    else:
        run_dir = args.run_dir

    artifacts_dir = run_dir / "artifacts"
    predictions_out = artifacts_dir / "vlm_figure_predictions.jsonl"
    summary_out = artifacts_dir / "vlm_figure_summary.json"
    run_config_out = artifacts_dir / "run_config.json"

    metadata = {
        "task": "vlm_figure_understanding",
        "vlm_provider": args.vlm_provider,
        "hf_model": args.hf_model,
        "llm_base_url": args.llm_base_url,
        "llm_model": args.llm_model,
        "manifest_path": str(args.manifest_path),
        "prompt_style": args.prompt_style,
        "hf_max_new_tokens": args.hf_max_new_tokens,
        "hf_temperature": args.hf_temperature,
        "hf_top_p": args.hf_top_p,
        "hf_device_map": args.hf_device_map,
        "hf_torch_dtype": args.hf_torch_dtype,
        "hf_trust_remote_code": args.hf_trust_remote_code,
        "hf_local_files_only": args.hf_local_files_only,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "max_image_side": args.max_image_side,
        "auto_crop_content": args.auto_crop_content,
        "crop_pad": args.crop_pad,
        "candidate_rank": args.candidate_rank,
        "first_n": args.first_n,
        "seed": args.seed,
    }
    update_manifest(run_dir, metadata)
    run_config_out.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    rows = read_jsonl(args.manifest_path)
    selected_rows = select_rows(rows, first_n=args.first_n)
    if not selected_rows:
        raise SystemExit("No rendered VLM rows were found in the manifest.")

    remote_client = None
    generator = None
    if args.vlm_provider == "openai_compatible":
        from src.vlm.remote_client import (
            OpenAICompatibleVisionClient,
            OpenAICompatibleVisionConfig,
        )

        remote_client = OpenAICompatibleVisionClient(
            OpenAICompatibleVisionConfig(
                base_url=args.llm_base_url,
                model=args.llm_model,
                api_key_env=args.llm_api_key_env,
                max_tokens=args.hf_max_new_tokens,
                temperature=args.hf_temperature,
                top_p=args.hf_top_p,
            )
        )
    else:
        generator = load_pipeline(args)

    prediction_rows: list[dict[str, Any]] = []
    for index, row in enumerate(selected_rows, start=1):
        rendered_candidates = row["rendered_candidate_pages"]
        if args.candidate_rank >= len(rendered_candidates):
            continue
        candidate = rendered_candidates[args.candidate_rank]
        image_path = candidate.get("rendered_image_path")
        if not image_path:
            continue
        prompt = build_prompt(row, prompt_style=args.prompt_style)
        if remote_client is not None:
            raw_output = run_remote_generation(
                remote_client,
                prompt=prompt,
                image_path=image_path,
                args=args,
            )
        else:
            raw_output = run_generation(
                generator,
                prompt=prompt,
                image_path=image_path,
                args=args,
            )
        prediction_rows.append(
            {
                "id": row["id"],
                "figure_refs": row.get("figure_refs", []),
                "image_path": image_path,
                "prompt": prompt,
                "raw_output": raw_output,
            }
        )
        if args.log_every > 0 and index % args.log_every == 0:
            print(f"Processed {index}/{len(selected_rows)} examples", flush=True)

    write_jsonl(predictions_out, prediction_rows)
    summary = {
        "task": "vlm_figure_understanding",
        "hf_model": args.hf_model,
        "manifest_path": str(args.manifest_path),
        "prompt_style": args.prompt_style,
        "processed_examples": len(prediction_rows),
        "input_examples_with_rendered_pages": len(selected_rows),
        "candidate_rank": args.candidate_rank,
        "predictions_out": str(predictions_out),
    }
    write_json(summary_out, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
