"""Paired topic-level estimates and TeX tables from completed, matched runs."""

import random
import re
from collections import defaultdict
from statistics import fmean

from .data import HELD_OUT_JOINS
from .evaluate import BASELINES, MEMORY_ARMS, normalize, summarize
from .io import ROOT, load_dataset, read_json, read_rows, record_run, write_json


def paired_interval(by_topic, replicates=10000):
    values = list(by_topic.values())
    randomizer = random.Random(15156)
    estimates = sorted(fmean(randomizer.choices(values, k=len(values))) for _ in range(replicates))
    return {"difference": fmean(values), "lower_95": estimates[int(.025 * replicates)],
            "upper_95": estimates[int(.975 * replicates) - 1], "topic_count": len(values),
            "replicates": replicates, "bootstrap_seed": 15156}


def joined_delta(questions, treatment_runs, treatment_arm, control_runs, control_arm):
    by_topic = defaultdict(list)
    for question in questions:
        if question["kind"] not in HELD_OUT_JOINS:
            continue
        key = question["id"]
        treatment = fmean(run[(treatment_arm, key)]["correct"] for run in treatment_runs)
        control = fmean(run[(control_arm, key)]["correct"] for run in control_runs)
        by_topic[question["group"]].append(treatment - control)
    return paired_interval({topic: fmean(values) for topic, values in by_topic.items()})


def load_eval(run_id, config, manifest, questions, arms):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError("Invalid eval run ID.")
    directory = ROOT / "runs" / "eval" / run_id
    provenance = read_json(directory / "run.json")
    if read_json(directory / "status.json")["state"] != "complete" or provenance["split"] != "test":
        raise ValueError(f"Expected a completed test eval: {run_id}")
    if provenance["config"] != config or provenance["dataset_sha256"] != manifest:
        raise ValueError(f"Different dataset or config: {run_id}")
    rows = read_rows(directory / "predictions.jsonl")
    mapping = {(row["arm"], row["id"]): row for row in rows}
    expected = {row["id"]: row for row in questions}
    if len(rows) != len(mapping) or set(mapping) != {(arm, key) for arm in arms for key in expected}:
        raise ValueError(f"Missing, extra, or duplicate predictions: {run_id}")
    for row in rows:
        label = expected[row["id"]]
        if (row["expected"] != label["answer"] or row["kind"] != label["kind"] or row["group"] != label["group"]
                or row["correct"] != (normalize(row["response"]) == normalize(label["answer"]))):
            raise ValueError(f"Prediction labels differ from the locked data: {run_id}/{row['id']}")
    return provenance, mapping, summarize(rows)


def make_table(baselines, variants):
    labels = {"closed_book": "Closed book", "bm25": "Single-pass BM25", "iterative_bm25": "Iterative BM25",
              "reflection_bm25": "Reflection RAG", "oracle": "Oracle evidence", "base_memory_multi": "Unadapted memory"}
    result = [r"\begin{tabular}{lrrr}", r"\hline", r"Method & Direct & Two-hop & Abstention \\", r"\hline"]

    def add_row(label, metrics):
        cells = []
        for key in ("direct", "two_hop", "unanswerable"):
            scores = [entry["slices"][key] for entry in metrics]
            cells.append(f"{100 * fmean(s['correct'] / s['count'] for s in scores):.1f}\\%")
        result.append(" & ".join([label, *cells]) + r" \\")

    for arm in BASELINES:
        add_row(labels[arm], [baselines[arm]])
    for variant, entries in variants.items():
        for label, arm in (("one query", "memory_direct"), ("multiple queries", "memory_multi")):
            add_row(f"{variant.title()} LoRA, {label}", [entry[arm] for entry in entries])
    return "\n".join([*result, r"\hline", r"\end{tabular}", ""])


def analyze(config, baseline_id, adapter_ids, run_id):
    if config["dataset"] != "study":
        raise ValueError("The publication table requires the locked study split.")
    dataset, manifest = load_dataset(config)
    questions = read_rows(dataset / "test.jsonl")
    baseline_meta, baseline, baseline_metrics = load_eval(baseline_id, config, manifest, questions, BASELINES)
    by_variant = defaultdict(list)
    detailed = defaultdict(dict)
    seen = set()
    for eval_id in adapter_ids:
        provenance, rows, metrics = load_eval(eval_id, config, manifest, questions, MEMORY_ARMS)
        pair = (provenance["variant"], provenance["seed"])
        if pair in seen:
            raise ValueError(f"Duplicate variant and seed: {pair}")
        evaluation_modules = ("memo_study/evaluate.py", "memo_study/memory.py")
        if (any(provenance["code_sha256"][module] != baseline_meta["code_sha256"][module] for module in evaluation_modules)
                or provenance["ollama_version"] != baseline_meta["ollama_version"]):
            raise ValueError("Evaluation code or Ollama version changed between runs.")
        by_variant[pair[0]].append(rows)
        detailed[pair[0]][str(pair[1])] = metrics
        seen.add(pair)
    if seen != {(variant, seed) for variant in config["variants"] for seed in config["seeds"]}:
        raise ValueError("Analysis requires exactly one completed evaluation per planned variant and seed.")
    comparisons = {
        "primary_full_multi_vs_iterative": joined_delta(questions, by_variant["full"], "memory_multi", [baseline], "iterative_bm25"),
        "cross_document_reflections_full_vs_atomic": joined_delta(questions, by_variant["full"], "memory_multi", by_variant["atomic"], "memory_multi"),
        "multi_vs_single_memory_lookup": joined_delta(questions, by_variant["full"], "memory_multi", by_variant["full"], "memory_direct"),
    }
    with record_run("analysis", run_id, config, dataset_sha256=manifest, baseline_id=baseline_id, adapter_ids=adapter_ids) as run:
        write_json(run / "summary.json", {"comparisons": comparisons, "baseline_metrics": baseline_metrics,
                                          "adapter_metrics_by_seed": detailed})
        table = make_table(baseline_metrics, {variant: list(detailed[variant].values()) for variant in config["variants"]})
        (run / "results.tex").write_text(table, encoding="utf-8")
        print(f"Saved verified comparison and TeX table to {run}")
