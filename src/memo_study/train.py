"""Answer-only supervised fine-tuning of a frozen 0.5B base with LoRA."""

import math
import time
from collections import Counter

import torch
from peft import LoraConfig, get_peft_model
from transformers import get_linear_schedule_with_warmup, set_seed

from .io import append_row, gpu_snapshot, load_dataset, read_rows, record_run, utc_now, write_json
from .memory import encode_example, load_memory


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def tensor_batch(examples, pad_id):
    length = max(len(tokens) for tokens, _ in examples)
    tokens = [input_ids + [pad_id] * (length - len(input_ids)) for input_ids, _ in examples]
    labels = [target_ids + [-100] * (length - len(target_ids)) for _, target_ids in examples]
    masks = [[1] * len(input_ids) + [0] * (length - len(input_ids)) for input_ids, _ in examples]
    return {key: torch.tensor(value, dtype=torch.long, device="cuda")
            for key, value in {"input_ids": tokens, "labels": labels, "attention_mask": masks}.items()}


def train(config, variant, seed, run_id):
    if variant not in config["variants"] or seed not in config["seeds"]:
        raise ValueError("Variant and seed must be declared in the chosen experiment config.")
    dataset, manifest_hash = load_dataset(config)
    reflections = read_rows(dataset / f"{variant}.jsonl")
    with record_run("train", run_id, config, variant=variant, seed=seed, dataset_sha256=manifest_hash) as run:
        set_seed(seed)
        tokenizer, model = load_memory(config)
        examples = [encode_example(tokenizer, row, config["max_sequence_tokens"]) for row in reflections]
        model = get_peft_model(model, LoraConfig(
            r=config["rank"], lora_alpha=2 * config["rank"], lora_dropout=0.05,
            target_modules=list(TARGETS), task_type="CAUSAL_LM", bias="none", revision=config["memory_revision"],
        ))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model.train()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"], weight_decay=0.01)
        effective_batch = config["batch_size"] * config["gradient_accumulation"]
        total_steps = config["epochs"] * math.ceil(len(examples) / effective_batch)
        schedule = get_linear_schedule_with_warmup(optimizer, max(1, round(total_steps * .05)), total_steps)
        parameters = {"trainable": sum(x.numel() for x in trainable),
                      "total": sum(x.numel() for x in model.parameters())}
        data_summary = {"samples": len(examples), "examples_by_kind": dict(Counter(row["kind"] for row in reflections)),
                        "tokens_per_epoch": sum(len(ids) for ids, _ in examples),
                        "target_tokens_per_epoch": sum(sum(t != -100 for t in labels) for _, labels in examples)}
        print(f"{run_id}: {data_summary['samples']} reflections, {total_steps} optimizer steps, {parameters['trainable']:,} trainable parameters", flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        step = 0
        step_log = run / "steps.jsonl"
        batch_size = config["batch_size"]
        for epoch in range(1, config["epochs"] + 1):
            epoch_losses = []
            for start_index in range(0, len(examples), effective_batch):
                if time.perf_counter() - start > config["max_train_seconds"]:
                    raise TimeoutError("The configured training budget expired.")
                if start_index == 0:
                    order = torch.randperm(len(examples)).tolist()
                group = [examples[index] for index in order[start_index:start_index + effective_batch]]
                targets = sum(sum(token != -100 for token in labels) for _, labels in group)
                loss_total = 0.0
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0, len(group), batch_size):
                    microbatch = group[offset:offset + batch_size]
                    micro_targets = sum(sum(token != -100 for token in labels) for _, labels in microbatch)
                    batch = tensor_batch(microbatch, tokenizer.pad_token_id)
                    loss = model(**batch, use_cache=False).loss
                    weighted_loss = loss * (micro_targets / targets)
                    weighted_loss.backward()
                    loss_total += weighted_loss.detach().item()
                if not math.isfinite(loss_total):
                    raise FloatingPointError("Encountered non-finite training loss.")
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item()
                lr = optimizer.param_groups[0]["lr"]
                optimizer.step()
                schedule.step()
                step += 1
                elapsed = time.perf_counter() - start
                epoch_losses.append(loss_total)
                append_row(step_log, {"utc": utc_now(), "epoch": epoch, "step": step, "loss": loss_total,
                                      "gradient_norm": grad_norm, "learning_rate": lr, "target_tokens": targets,
                                      "elapsed_s": elapsed})
            checkpoint = run / "checkpoints" / f"epoch-{epoch:02d}"
            model.save_pretrained(checkpoint, safe_serialization=True, save_embedding_layers=False)
            append_row(run / "epochs.jsonl", {"epoch": epoch, "elapsed_s": time.perf_counter() - start,
                       "mean_step_loss": sum(epoch_losses) / len(epoch_losses), "gpu": gpu_snapshot()})
            print(f"{run_id}: epoch {epoch}, loss {epoch_losses[-1]:.4f}", flush=True)

        write_json(run / "summary.json", {
            **data_summary, "parameters": parameters, "optimizer_steps": step, "elapsed_s": time.perf_counter() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "precision": "bfloat16",
            "cuda": torch.version.cuda, "gpu_name": torch.cuda.get_device_name(),
            "adapter": str(checkpoint.relative_to(run)),
        })
