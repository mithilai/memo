"""Measure baselines and memory with matched questions and a frozen executive."""

import json
import random
import re
import sqlite3
import time
import unicodedata
from collections import Counter
from contextlib import closing
from statistics import median, quantiles
from urllib.request import Request, urlopen

from .data import ABSTAIN, HELD_OUT_JOINS
from .io import ROOT, append_row, digest, load_dataset, read_json, read_rows, record_run, write_json


BASELINES = ("closed_book", "bm25", "iterative_bm25", "reflection_bm25", "oracle", "base_memory_multi")
MEMORY_ARMS = ("memory_direct", "memory_multi")
STOP_WORDS = set("a an and at by for from in is of on or the to was what which whose".split())


def api(path, payload=None):
    request = Request("http://127.0.0.1:11434" + path,
                      data=json.dumps(payload).encode() if payload is not None else None,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def executive(config, prompt, properties=None):
    body = {"model": config["executive_model"], "stream": False, "think": False,
            "prompt": prompt, "keep_alive": "2m", "options": {"temperature": 0, "seed": 15156,
            "num_ctx": 2048, "num_predict": 96 if properties else 24}}
    if properties:
        body["format"] = {"type": "object", "properties": {key: {"type": "string"} for key in properties},
                          "required": list(properties), "additionalProperties": False}
    start = time.perf_counter()
    result = api("/api/generate", body)
    return {"service": "executive", "prompt": prompt, "response": result["response"],
            "elapsed_s": time.perf_counter() - start, "load_s": result["load_duration"] / 1e9,
            "prompt_tokens": result["prompt_eval_count"], "output_tokens": result["eval_count"],
            "stop_reason": result.get("done_reason")}


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().strip().split())


def parse_fields(response, keys):
    try:
        obj = json.loads(response)
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and all(isinstance(obj.get(key), str) for key in keys):
        return {key: obj[key].strip() for key in keys}
    return None


def make_index(connection, table, rows):
    connection.execute(f"CREATE VIRTUAL TABLE {table} USING fts5(id UNINDEXED, text)")
    connection.executemany(f"INSERT INTO {table} VALUES (?, ?)", ((row["id"], row["text"]) for row in rows))


def retrieve(connection, table, query, limit, bridge=False):
    words = re.findall(r"[a-z0-9]+", query.lower())
    if not words:
        return []
    if bridge:
        query = '"' + " ".join(words) + '"'
    else:
        query = " OR ".join(f'"{word}"' for word in dict.fromkeys(words) if word not in STOP_WORDS)
    if not query:
        return []
    return [row[0] for row in connection.execute(
        f"SELECT id FROM {table} WHERE {table} MATCH ? ORDER BY bm25({table}), rowid LIMIT ?", (query, limit),
    )]


def evaluate_question(config, arm, row, index, docs, reflections, ask_memory):
    question = row["question"]
    calls, evidence_ids, evidence = [], [], []
    plan_valid = None
    bridge = None
    top = config["retrieval_k"]
    start = time.perf_counter()
    if arm == "oracle":
        evidence_ids = row["support_ids"] or sorted(key for key in docs if key.startswith(row["group"] + "-"))
        evidence = [docs[key] for key in evidence_ids]
    elif arm in ("bm25", "iterative_bm25"):
        evidence_ids = retrieve(index, "documents", question, top)
        if arm == "iterative_bm25":
            records = "\n".join(docs[key] for key in evidence_ids)
            calls.append(executive(config,
                "Identify the intermediate entity name to look up to answer the question. Match the relationship and role named in the question when choosing the entity. "
                "Return a JSON object with a 'bridge' field. Use an empty string when no entity lookup is needed.\n"
                f"Question: {question}\nRecords:\n{records}", ("bridge",)))
            plan = parse_fields(calls[-1]["response"], ("bridge",))
            plan_valid = plan is not None
            if plan and plan["bridge"]:
                bridge = plan["bridge"]
                new_ids = [key for key in retrieve(index, "documents", plan["bridge"], top, bridge=True)
                           if key not in evidence_ids]
                if new_ids:
                    evidence_ids = [*evidence_ids[:top - 1], new_ids[0]]
        evidence = [docs[key] for key in evidence_ids]
    elif arm == "reflection_bm25":
        evidence_ids = retrieve(index, "reflections", question, top)
        evidence = [reflections[key] for key in evidence_ids]
    elif arm in (*MEMORY_ARMS, "base_memory_multi"):
        probe, template = question, ""
        if arm != "memory_direct":
            calls.append(executive(config,
                "Plan up to two archive lookups for this question. Return JSON with 'probe' and 'followup'. "
                "If a lookup must find an entity first, make probe a self-contained question asking for that entity, "
                "then write a followup question containing the literal placeholder {entity}. "
                "For a direct question, copy it to probe and set followup to the empty string.\n"
                f"Question: {question}", ("probe", "followup")))
            plan = parse_fields(calls[-1]["response"], ("probe", "followup"))
            plan_valid = bool(plan and plan["probe"] and (not plan["followup"] or "{entity}" in plan["followup"]))
            if plan_valid:
                probe, template = plan["probe"], plan["followup"]
        calls.append(ask_memory(probe))
        candidate = calls[-1]["response"].strip()
        evidence.append(f"{probe} {candidate}")
        if template and candidate and normalize(candidate) != normalize(ABSTAIN):
            bridge = candidate
            followup = template.replace("{entity}", candidate)
            calls.append(ask_memory(followup))
            evidence.append(f"{followup} {calls[-1]['response'].strip()}")

    evidence_text = "\n".join(evidence) or "[none]"
    calls.append(executive(config,
        "Answer using only the archive evidence below. Return JSON with the field 'answer'. "
        "Copy the exact value or entity name into the field, with no surrounding sentence or label. "
        f"If evidence is missing or inconclusive, use {ABSTAIN}.\n\n"
        f"Evidence:\n{evidence_text}\n\nQuestion: {question}", ("answer",)))
    parsed_answer = parse_fields(calls[-1]["response"], ("answer",))
    answer = parsed_answer["answer"] if parsed_answer else ""
    support = set(row["support_ids"])
    correct = normalize(answer) == normalize(row["answer"])
    covered = support.issubset(evidence_ids) if support and arm in ("closed_book", "oracle", "bm25", "iterative_bm25") else None
    bridge_correct = normalize(bridge) == normalize(row["bridge"]) if bridge and row.get("bridge") else None
    if correct:
        error = None
    elif not parsed_answer:
        error = "invalid_answer_format"
    elif not support:
        error = "false_answer_on_absent_fact"
    elif covered is False:
        error = "missing_document_support"
    elif plan_valid is False:
        error = "invalid_plan"
    elif bridge_correct is False:
        error = "wrong_bridge"
    elif normalize(answer) == normalize(ABSTAIN):
        error = "abstained_on_answerable"
    else:
        error = "incorrect_answer"
    return {"id": row["id"], "group": row["group"], "kind": row["kind"], "arm": arm,
            "question": question, "expected": row["answer"], "response": answer,
            "correct": correct,
            "abstained": normalize(answer) == normalize(ABSTAIN), "plan_valid": plan_valid,
            "support_ids": row["support_ids"], "evidence_ids": evidence_ids,
            "all_support_present": covered, "bridge": bridge, "expected_bridge": row.get("bridge"),
            "bridge_correct": bridge_correct, "error": error,
            "elapsed_s": time.perf_counter() - start, "calls": calls}


def summarize(predictions):
    stats = {}
    for arm in dict.fromkeys(row["arm"] for row in predictions):
        rows = [row for row in predictions if row["arm"] == arm]
        groups = {"overall": rows, "direct": [r for r in rows if r["kind"] == "direct"],
                  "two_hop": [r for r in rows if r["kind"] in HELD_OUT_JOINS],
                  "unanswerable": [r for r in rows if r["kind"] == "unanswerable"]}
        for kind in sorted(HELD_OUT_JOINS):
            groups[kind] = [r for r in rows if r["kind"] == kind]
        slices = {}
        for name, subset in groups.items():
            if not subset:
                continue
            coverage = [row["all_support_present"] for row in subset if row["all_support_present"] is not None]
            slices[name] = {"count": len(subset), "correct": sum(row["correct"] for row in subset),
                            "abstentions": sum(row["abstained"] for row in subset),
                            "support_covered": sum(coverage) if coverage else None,
                            "support_labeled": len(coverage)}
        stats[arm] = {"slices": slices, "warm_p50_s": median(r["elapsed_s"] for r in rows),
                      "warm_p95_s": quantiles([r["elapsed_s"] for r in rows], n=100, method="inclusive")[94] if len(rows) > 1 else rows[0]["elapsed_s"],
                      "calls_by_service": dict(Counter(call["service"] for r in rows for call in r["calls"])),
                      "prompt_tokens": sum(call["prompt_tokens"] for r in rows for call in r["calls"]),
                      "output_tokens": sum(call["output_tokens"] for r in rows for call in r["calls"]),
                      "invalid_plans": sum(r["plan_valid"] is False for r in rows),
                      "bridges_correct": sum(r["bridge_correct"] is True for r in rows),
                      "bridges_attempted": sum(r["bridge_correct"] is not None for r in rows),
                      "errors": dict(Counter(r["error"] for r in rows if r["error"]))}
    return stats


def evaluate(config, split, run_id, training_id=None, arms=None):
    dataset, manifest_hash = load_dataset(config)
    questions = read_rows(dataset / f"{split}.jsonl")
    if not questions:
        raise ValueError(f"No questions are available for split {split}.")
    allowed = MEMORY_ARMS if training_id else BASELINES
    arms = allowed if not arms else tuple(dict.fromkeys(arms))
    if set(arms) - set(allowed):
        raise ValueError(f"With this training ID, choose from {', '.join(allowed)}.")
    adapter = None
    training_info = {}
    if training_id:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", training_id):
            raise ValueError("Invalid training ID.")
        training = ROOT / "runs" / "train" / training_id
        provenance = read_json(training / "run.json")
        if read_json(training / "status.json")["state"] != "complete":
            raise ValueError("Evaluation requires a completed training run.")
        if provenance["config"] != config or provenance["dataset_sha256"] != manifest_hash:
            raise ValueError("The run config or locked data differs from the adapter's training input.")
        adapter = training / read_json(training / "summary.json")["adapter"]
        training_info = {"training_id": training_id, "variant": provenance["variant"], "seed": provenance["seed"],
                         "adapter_sha256": digest(adapter / "adapter_model.safetensors")}

    info = next((m for m in api("/api/tags")["models"] if m["name"] == config["executive_model"]), None)
    if not info or info["digest"] != config["executive_digest"]:
        raise ValueError("The matching locked executive model is required in Ollama.")
    randomizer = random.Random(15156)
    randomizer.shuffle(questions)
    docs = {row["id"]: row["text"] for row in read_rows(dataset / "corpus.jsonl")}
    reflections = {row["id"]: f"{row['question']} {row['answer']}" for row in read_rows(dataset / "full.jsonl")}
    with record_run("eval", run_id, config, dataset_sha256=manifest_hash, split=split, arms=list(arms),
                    ollama_version=api("/api/version")["version"], executive=info, **training_info) as run, closing(sqlite3.connect(":memory:")) as index:
        make_index(index, "documents", [{"id": key, "text": text} for key, text in docs.items()])
        make_index(index, "reflections", [{"id": key, "text": text} for key, text in reflections.items()])
        memory = None
        load_s = None
        if set(arms) & {*MEMORY_ARMS, "base_memory_multi"}:
            from .memory import ask_memory, load_memory

            start = time.perf_counter()
            tokenizer, model = load_memory(config, adapter)
            model.eval()
            load_s = time.perf_counter() - start

            def memory(question):
                return ask_memory(tokenizer, model, question)

            memory("What is the calibration marker for the test?")
        warmup = executive(config, "Output only READY.")
        predictions = []
        started = time.perf_counter()
        for number, question in enumerate(questions, 1):
            shuffled_arms = list(arms)
            randomizer.shuffle(shuffled_arms)
            for arm in shuffled_arms:
                row = evaluate_question(config, arm, question, index, docs, reflections, memory)
                append_row(run / "predictions.jsonl", row)
                predictions.append(row)
            if number % 20 == 0 or number == len(questions):
                print(f"{run_id}: scored {number}/{len(questions)} questions", flush=True)
        write_json(run / "summary.json", {"metrics": summarize(predictions), "elapsed_s": time.perf_counter() - started,
                                          "memory_load_s": load_s, "executive_warmup": warmup})
