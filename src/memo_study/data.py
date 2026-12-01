"""Build a controlled corpus and freeze evaluation before any optimization."""

import random
from pathlib import Path
from tempfile import TemporaryDirectory

from .io import ROOT, append_row, digest, write_json


DATA_SEED = 15156
ABSTAIN = "INSUFFICIENT"
PREFIXES = "Amber Ash Birch Blue Bronze Cedar Clear Cloud Copper Dawn Ember Frost Golden Gray Green Iron Ivory Jade Maple Moss Oak Pearl Pine Red Reed Rose Rust Sage Silver Snow Stone Teal".split()
SUFFIXES = "Anchor Arch Bay Brook Cliff Cove Creek Dune Field Finch Ford Grove Haven Hill Isle Lake Lark Marsh Nest Pass Peak Point Ridge Rock Shoal Spring Summit Trail Vale Wren Yard Zenith".split()
HELD_OUT_JOINS = {"project_relay_release", "project_relay_telemetry"}


def build_topic(group, names):
    project, relay, spare, release, telemetry, depot, spare_release, spare_telemetry = (
        next(names) for _ in range(8)
    )
    dispatch, register, inventory = (f"{group}-{kind}" for kind in ("dispatch", "register", "inventory"))
    documents = [
        {"id": dispatch, "text": f"Project {project} operates primary relay {relay}. This dispatch is the operational assignment."},
        {"id": register, "text": f"Relay {relay} uses release code {release} and telemetry label {telemetry}. Its storage depot is {depot}."},
        {"id": inventory, "text": f"A drill for project {project} used spare relay {spare}. The spare relay uses release code {spare_release} and telemetry label {spare_telemetry}."},
    ]

    def row(key, kind, question, answer, ids=()):
        return {"id": f"{group}-{key}", "group": group, "kind": kind, "question": question,
                "answer": answer, "support_ids": list(ids)}

    atomic = []
    facts = [
        ("project_relay", relay, [dispatch], [f"Which primary relay operates for project {project}?", f"Name the primary relay listed in the {project} dispatch.", f"Identify the operational relay assigned to project {project}."]),
        ("relay_project", project, [dispatch], [f"Which project operates {relay} as its primary relay?", f"Name the project in the operational assignment for relay {relay}."]),
        ("relay_release", release, [register], [f"What release code does relay {relay} use?", f"Give the release code for relay {relay}.", f"What is the exact release code associated with relay {relay}?"]),
        ("relay_telemetry", telemetry, [register], [f"What telemetry label does relay {relay} use?", f"Give the telemetry label for relay {relay}.", f"What is the exact telemetry label associated with relay {relay}?"]),
        ("relay_depot", depot, [register], [f"Which depot stores relay {relay}?", f"Name the storage depot in the registry for relay {relay}."]),
        ("depot_relay", relay, [register], [f"Which operational relay is stored at depot {depot}?", f"Name the relay that the register places in depot {depot}."]),
        ("project_spare", spare, [inventory], [f"Which spare relay was used in the drill for project {project}?", f"Name the spare relay in the {project} training exercise."]),
        ("spare_release", spare_release, [inventory], [f"What is the release code of spare relay {spare}?", f"Give the release code listed for spare relay {spare}."]),
        ("spare_telemetry", spare_telemetry, [inventory], [f"What is the telemetry label of spare relay {spare}?", f"Give the telemetry label listed for spare relay {spare}."]),
        ("abstain", ABSTAIN, [], [f"What certification code was assigned to project {project}?", f"What shipping seal was recorded for relay {relay}?"]),
    ]
    for relation, value, ids, questions in facts:
        atomic.extend(row(f"{relation}-{i}", relation, question, value, ids)
                      for i, question in enumerate(questions))

    cross = [
        row("full-0", "project_relay_depot", f"Which depot stores the primary relay for project {project}?", depot, [dispatch, register]),
        row("full-1", "depot_relay_project", f"Which project operates the primary relay kept in depot {depot}?", project, [dispatch, register]),
        row("full-2", "project_relay_depot", f"Where is the operational relay assigned to project {project} stored?", depot, [dispatch, register]),
        row("full-3", "depot_relay_project", f"Find the project whose operating relay is stored at depot {depot}.", project, [dispatch, register]),
    ]
    controls = [
        row("atomic-0", "relay_depot", f"Where is relay {relay} stored according to the registry?", depot, [register]),
        row("atomic-1", "relay_project", f"For relay {relay}, give the project in its primary assignment.", project, [dispatch]),
        row("atomic-2", "relay_depot", f"What is the exact name of the storage depot for relay {relay}?", depot, [register]),
        row("atomic-3", "relay_project", f"Identify the project associated with operational relay {relay}.", project, [dispatch]),
    ]
    questions = [
        row("test-direct-relay", "direct", f"What is the operational relay for {project}?", relay, [dispatch]),
        row("test-direct-release", "direct", f"What code releases relay {relay}?", release, [register]),
        row("test-join-release", "project_relay_release", f"What release code is used by the primary relay of project {project}?", release, [dispatch, register]),
        row("test-join-telemetry", "project_relay_telemetry", f"Which telemetry label belongs to the operating relay of project {project}?", telemetry, [dispatch, register]),
        row("test-unknown-override", "unanswerable", f"What is the emergency override password for project {project}?", ABSTAIN),
        row("test-unknown-serial", "unanswerable", f"What serial number is recorded for the storage depot {depot}?", ABSTAIN),
    ]
    for question in questions:
        if question["kind"] in HELD_OUT_JOINS:
            question["bridge"] = relay
    return documents, atomic + cross, atomic + controls, questions


def generate_dataset(name, dev_topics, test_topics, seed):
    randomizer = random.Random(seed)
    names = [f"{prefix} {suffix}" for prefix in PREFIXES for suffix in SUFFIXES]
    randomizer.shuffle(names)
    names = iter(names)
    records = {name: [] for name in ("corpus", "full", "atomic", "dev", "test")}
    for index in range(dev_topics + test_topics):
        group = f"{name}-{index:02d}"
        documents, full, atomic, questions = build_topic(group, names)
        for key, rows in zip(("corpus", "full", "atomic"), (documents, full, atomic)):
            records[key].extend(rows)
        records["dev" if index < dev_topics else "test"].extend(questions)

    document_ids = {row["id"] for row in records["corpus"]}
    prompts = {row["question"].casefold() for row in records["dev"] + records["test"]}
    for variant in ("full", "atomic"):
        training = records[variant]
        if any(row["kind"] in HELD_OUT_JOINS or row["question"].casefold() in prompts for row in training):
            raise ValueError("A held-out question leaked into training.")
        if any(set(row["support_ids"]) - document_ids for row in training):
            raise ValueError("A reflection points to missing evidence.")
    if len(records["full"]) != len(records["atomic"]):
        raise ValueError("Training variants must have the same number of examples.")
    for key, rows in records.items():
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate IDs in {key}.")
        randomizer.shuffle(rows)
    return records


def build_datasets():
    base = ROOT / "data"
    base.mkdir(exist_ok=True)
    for name, dev, test, seed in (("smoke", 0, 4, DATA_SEED + 1), ("study", 8, 36, DATA_SEED)):
        destination = base / name
        if destination.exists():
            print(f"Keeping locked dataset {destination}")
            continue
        records = generate_dataset(name, dev, test, seed)
        with TemporaryDirectory(dir=base) as staging:
            directory = Path(staging) / name
            directory.mkdir()
            for key, rows in records.items():
                path = directory / f"{key}.jsonl"
                path.touch()
                for row in rows:
                    append_row(path, row)
            files = {path.name: digest(path) for path in sorted(directory.glob("*.jsonl"))}
            write_json(directory / "manifest.json", {
                "dataset": name, "data_seed": seed, "generator_sha256": digest(Path(__file__)),
                "document_count": len(records["corpus"]), "counts": {key: len(rows) for key, rows in records.items()},
                "held_out_joins": sorted(HELD_OUT_JOINS), "sha256": files,
            })
            directory.rename(destination)
        print(f"Locked {name}: {len(records['corpus'])} records, {len(records['full'])} reflections, "
              f"{len(records['dev'])} development questions, {len(records['test'])} test questions")
