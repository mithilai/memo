"""Pinned memory model, masked supervision, and learned-memory inference."""

import time

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from .io import ROOT


SYSTEM = "Answer using your learned archive facts. Return only the exact answer. Return INSUFFICIENT if unknown."
CACHE = ROOT / ".cache" / "hf" / "hub"


def load_memory(config, adapter=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this environment. Install the locked CUDA PyTorch build.")
    snapshot = snapshot_download(config["memory_model"], revision=config["memory_revision"],
                                 cache_dir=CACHE, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    )
    model.name_or_path = config["memory_model"]
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return tokenizer, model.to("cuda")


def prompt_ids(tokenizer, question):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        tokenize=True, add_generation_prompt=True,
    )


def encode_example(tokenizer, row, max_tokens):
    prompt = prompt_ids(tokenizer, row["question"])
    target = tokenizer.encode(row["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prompt) + len(target) > max_tokens:
        raise ValueError(f"Training sequence exceeds token limit: {row['id']}")
    return prompt + target, [-100] * len(prompt) + target


def ask_memory(tokenizer, model, question):
    start = time.perf_counter()
    tokens = prompt_ids(tokenizer, question)
    model_input = torch.tensor([tokens], dtype=torch.long, device="cuda")
    with torch.inference_mode():
        completion = model.generate(input_ids=model_input, attention_mask=torch.ones_like(model_input),
                                    max_new_tokens=18, do_sample=False, pad_token_id=tokenizer.pad_token_id,
                                    temperature=None, top_p=None, top_k=None)
    output = completion[0, len(tokens):].tolist()
    return {"service": "memory", "prompt": question, "response": tokenizer.decode(output, skip_special_tokens=True),
            "elapsed_s": time.perf_counter() - start, "prompt_tokens": len(tokens), "output_tokens": len(output)}
