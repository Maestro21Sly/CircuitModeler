#!/usr/bin/env python3
"""Train a canonical-parser SFT or LoRA checkpoint from the prepared dataset."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.init_run_dir import create_run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--label",
        default="canonical_parser_qwen7b_lora_sft",
        help="Run label used when creating a tracked output directory.",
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
        help="Base directory where tracked run folders are created.",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Optional run notes stored in the manifest.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "data" / "training" / "canonical_parser_sft",
        help="Directory produced by build_canonical_sft_dataset.py.",
    )
    parser.add_argument("--train-path", type=Path, default=None)
    parser.add_argument("--val-path", type=Path, default=None)
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="HF model name or local checkpoint path used for SFT/LoRA training.",
    )
    parser.add_argument(
        "--prompt-style",
        choices=["zero_shot", "few_shot"],
        default="zero_shot",
        help="Prompt style to reuse when writing the follow-up evaluation command.",
    )
    parser.add_argument(
        "--training-method",
        choices=["lora_sft", "full_sft"],
        default="lora_sft",
        help="Whether to wrap the model with LoRA adapters or fine-tune full weights.",
    )
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-val-examples", type=int, default=None)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--eval-after-train", action="store_true")
    parser.add_argument(
        "--lora-r",
        type=int,
        default=16,
        help="LoRA rank when using --training-method lora_sft.",
    )
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated module names used for LoRA injection.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def resolve_dataset_paths(args: argparse.Namespace) -> tuple[Path, Path | None]:
    train_path = args.train_path or (args.dataset_dir / "train.jsonl")
    val_path = args.val_path or (args.dataset_dir / "val.jsonl")
    if not train_path.exists():
        raise FileNotFoundError(f"Missing train dataset: {train_path}")
    if not val_path.exists():
        val_path = None
    return train_path, val_path


def update_manifest(run_dir: Path, payload: dict) -> None:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(payload)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import torch # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


@dataclass
class TokenizedExample:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]


class CanonicalSFTDataset:
    def __init__(
        self,
        rows: list[dict],
        tokenizer,
        *,
        max_seq_length: int,
    ) -> None:
        self.examples: list[TokenizedExample] = []
        self.num_skipped_examples = 0
        self.supervised_token_counts: list[int] = []
        for row in rows:
            prompt = row["instruction"].rstrip() + "\n"
            response = row["output"].strip()
            if tokenizer.eos_token:
                response += tokenizer.eos_token

            prompt_ids = tokenizer(
                prompt,
                add_special_tokens=False,
                truncation=True,
                max_length=max_seq_length,
            )["input_ids"]
            response_ids = tokenizer(
                response,
                add_special_tokens=False,
                truncation=True,
                max_length=max_seq_length,
            )["input_ids"]

            input_ids = (prompt_ids + response_ids)[:max_seq_length]
            labels = ([-100] * len(prompt_ids) + response_ids)[:max_seq_length]
            attention_mask = [1] * len(input_ids)
            supervised_tokens = sum(1 for label in labels if label != -100)

            if not input_ids or supervised_tokens == 0:
                self.num_skipped_examples += 1
                continue

            self.supervised_token_counts.append(supervised_tokens)
            self.examples.append(
                TokenizedExample(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        example = self.examples[index]
        return {
            "input_ids": example.input_ids,
            "attention_mask": example.attention_mask,
            "labels": example.labels,
        }


class SupervisedDataCollator:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict]) -> dict:
        import torch # type: ignore

        max_len = max(len(feature["input_ids"]) for feature in features)
        input_ids = []
        attention_masks = []
        labels = []
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        for feature in features:
            pad_len = max_len - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [pad_token_id] * pad_len)
            attention_masks.append(feature["attention_mask"] + [0] * pad_len)
            labels.append(feature["labels"] + ([-100] * pad_len))
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def dataset_stats(dataset: CanonicalSFTDataset) -> dict:
    counts = dataset.supervised_token_counts
    if not counts:
        return {
            "num_examples": len(dataset),
            "num_skipped_examples": dataset.num_skipped_examples,
            "supervised_tokens_min": 0,
            "supervised_tokens_max": 0,
            "supervised_tokens_mean": 0.0,
        }
    return {
        "num_examples": len(dataset),
        "num_skipped_examples": dataset.num_skipped_examples,
        "supervised_tokens_min": min(counts),
        "supervised_tokens_max": max(counts),
        "supervised_tokens_mean": sum(counts) / len(counts),
    }


def maybe_wrap_lora(model, args: argparse.Namespace):
    if args.training_method != "lora_sft":
        return model, None
    try:
        from peft import LoraConfig, get_peft_model # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "LoRA training requires `peft`. Install it in the active environment before rerunning."
        ) from exc

    target_modules = [module.strip() for module in args.lora_target_modules.split(",") if module.strip()]
    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    return model, {
        "r": args.lora_r,
        "alpha": args.lora_alpha,
        "dropout": args.lora_dropout,
        "target_modules": target_modules,
    }


def write_eval_command(run_dir: Path, args: argparse.Namespace, checkpoint_path: Path) -> None:
    eval_label = f"{run_dir.name}_eval"
    command = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"cd {ROOT}",
            "export PYTHONNOUSERSITE=1",
            "source .venv_cluster/bin/activate",
            "",
            f"python3 scripts/run_canonical_hf_experiment.py \\",
            f"  --label {eval_label} \\",
            f"  --hf-model {checkpoint_path} \\",
            f"  --hf-local-files-only \\",
            f"  --prompt-style {args.prompt_style}",
            "",
        ]
    )
    path = run_dir / "artifacts" / "evaluate_trained_checkpoint.sh"
    path.write_text(command, encoding="utf-8")
    os.chmod(path, 0o755)


def main() -> int:
    args = parse_args()
    train_path, val_path = resolve_dataset_paths(args)

    if args.run_dir is None:
        run_dir, _ = create_run_dir(label=args.label, base_dir=args.base_dir, notes=args.notes)
    else:
        run_dir = args.run_dir

    metadata = {
        "task": "canonical_parser_sft_training",
        "dataset_dir": str(args.dataset_dir),
        "train_path": str(train_path),
        "val_path": str(val_path) if val_path else None,
        "base_model": args.base_model,
        "prompt_style": args.prompt_style,
        "training_method": args.training_method,
        "num_train_epochs": args.num_train_epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "max_seq_length": args.max_seq_length,
        "seed": args.seed,
        "gradient_checkpointing": args.gradient_checkpointing,
        "fp16": args.fp16,
        "bf16": args.bf16,
        "trust_remote_code": args.trust_remote_code,
        "local_files_only": args.local_files_only,
    }
    update_manifest(run_dir, metadata)
    write_json(run_dir / "artifacts" / "run_config.json", metadata)

    set_seed(args.seed)

    try:
        import torch # type: ignore
        from transformers import ( # type: ignore
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            "Training requires torch and transformers in the active environment."
        ) from exc
    except RuntimeError as exc:
        message = str(exc)
        if "clear_device_cache" in message and "accelerate.utils.memory" in message:
            raise SystemExit(
                "The active training stack is using an incompatible PEFT build. "
                "For the current project environment, reinstall a compatible version with:\n"
                "pip install --force-reinstall --no-deps peft==0.11.1"
            ) from exc
        raise

    train_rows = read_jsonl(train_path)
    if args.max_train_examples is not None:
        train_rows = train_rows[: args.max_train_examples]

    val_rows: list[dict] | None = None
    if val_path is not None:
        val_rows = read_jsonl(val_path)
        if args.max_val_examples is not None:
            val_rows = val_rows[: args.max_val_examples]

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    model, lora_metadata = maybe_wrap_lora(model, args)
    if lora_metadata is not None:
        metadata["lora"] = lora_metadata
        write_json(run_dir / "artifacts" / "run_config.json", metadata)

    train_dataset = CanonicalSFTDataset(
        train_rows,
        tokenizer,
        max_seq_length=args.max_seq_length,
    )
    eval_dataset = None
    if val_rows:
        eval_dataset = CanonicalSFTDataset(
            val_rows,
            tokenizer,
            max_seq_length=args.max_seq_length,
        )

    dataset_summary = {
        "train_dataset": dataset_stats(train_dataset),
        "eval_dataset": dataset_stats(eval_dataset) if eval_dataset is not None else None,
        "max_seq_length": args.max_seq_length,
    }
    write_json(run_dir / "artifacts" / "dataset_tokenization_summary.json", dataset_summary)

    data_collator = SupervisedDataCollator(tokenizer)
    output_dir = run_dir / "artifacts" / "model"
    logging_dir = run_dir / "logs"

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_total_limit=args.save_total_limit,
        evaluation_strategy="epoch" if eval_dataset is not None else "no",
        save_strategy="epoch" if eval_dataset is not None else "no",
        load_best_model_at_end=eval_dataset is not None,
        metric_for_best_model="eval_loss" if eval_dataset is not None else None,
        greater_is_better=False if eval_dataset is not None else None,
        logging_dir=str(logging_dir),
        report_to=[],
        remove_unused_columns=False,
        fp16=args.fp16,
        bf16=args.bf16,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    train_result = trainer.train()
    train_metrics = dict(train_result.metrics)
    train_metrics["train_examples"] = len(train_dataset)
    write_json(run_dir / "artifacts" / "train_metrics.json", train_metrics)

    eval_metrics = None
    if eval_dataset is not None:
        eval_metrics = trainer.evaluate()
        eval_metrics["eval_examples"] = len(eval_dataset)
        write_json(run_dir / "artifacts" / "eval_metrics.json", eval_metrics)

    invalid_metrics = []
    for metric_name in ("train_loss",):
        value = train_metrics.get(metric_name)
        if value is None or not math.isfinite(value) or value <= 0.0:
            invalid_metrics.append(metric_name)
    if eval_metrics is not None:
        value = eval_metrics.get("eval_loss")
        if value is None or not math.isfinite(value):
            invalid_metrics.append("eval_loss")

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary = {
        "task": "canonical_parser_sft_training",
        "training_method": args.training_method,
        "base_model": args.base_model,
        "train_examples": len(train_dataset),
        "eval_examples": len(eval_dataset) if eval_dataset is not None else 0,
        "model_output_dir": str(output_dir),
        "dataset_tokenization_summary": dataset_summary,
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
    }
    write_json(run_dir / "artifacts" / "training_summary.json", summary)
    write_eval_command(run_dir, args, output_dir)

    if invalid_metrics:
        raise SystemExit(
            "Training finished but produced invalid metrics for: "
            + ", ".join(invalid_metrics)
            + ". This usually indicates numerical instability; rerun with --bf16 instead of --fp16 "
            + "and consider lowering --learning-rate to 1e-4 or 5e-5."
        )

    if args.eval_after_train:
        eval_cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_canonical_hf_experiment.py"),
            "--label",
            f"{run_dir.name}_eval",
            "--hf-model",
            str(output_dir),
            "--prompt-style",
            args.prompt_style,
        ]
        if args.local_files_only:
            eval_cmd.append("--hf-local-files-only")
        if args.trust_remote_code:
            eval_cmd.append("--hf-trust-remote-code")
        subprocess.run(eval_cmd, cwd=ROOT, check=False)

    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
