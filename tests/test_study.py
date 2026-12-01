import sqlite3
import unittest
from collections import Counter
from unittest.mock import patch

from memo_study.analyze import joined_delta
from memo_study.data import DATA_SEED, HELD_OUT_JOINS, generate_dataset
from memo_study.evaluate import evaluate_question, make_index, retrieve


class CorpusTests(unittest.TestCase):
    def test_rebuilt_corpus_is_identical_and_join_targets_are_reserved(self):
        data = generate_dataset("study", 8, 36, DATA_SEED)
        self.assertEqual(data, generate_dataset("study", 8, 36, DATA_SEED))
        self.assertEqual(len(data["test"]), 216)
        docs = {row["id"]: row["text"] for row in data["corpus"]}
        for variant in ("full", "atomic"):
            counts = Counter(row["kind"] for row in data[variant])
            self.assertEqual(len(data[variant]), 1188)
            self.assertTrue(HELD_OUT_JOINS.isdisjoint(counts))
            for question in data["test"]:
                if question["kind"] in HELD_OUT_JOINS:
                    first, second = question["support_ids"]
                    self.assertIn(question["bridge"], docs[first])
                    self.assertIn(question["bridge"], docs[second])
                    self.assertNotIn(question["answer"], docs[first])
                    self.assertIn(question["answer"], docs[second])
                    self.assertTrue(any(r["answer"] == question["bridge"] and r["support_ids"] == [first] for r in data[variant]))
                    self.assertTrue(any(r["answer"] == question["answer"] and r["support_ids"] == [second] for r in data[variant]))


class EvaluationTests(unittest.TestCase):
    def test_iterative_retrieval_exposes_bridge_and_both_supports(self):
        documents = {"dispatch": "Project Amber Dune operates primary relay Blue Ford.",
                     "register": "Relay Blue Ford uses release code Stone Isle.",
                     "inventory": "A drill for project Amber Dune used spare relay Gold Creek."}
        question = {"id": "test1", "group": "group1", "kind": "project_relay_release",
                    "question": "What release code is used by the primary relay of project Amber Dune?",
                    "support_ids": ["dispatch", "register"], "bridge": "Blue Ford", "answer": "Stone Isle"}
        with sqlite3.connect(":memory:") as index:
            make_index(index, "documents", [{"id": name, "text": content} for name, content in documents.items()])
            self.assertEqual(set(retrieve(index, "documents", "Blue Ford", 3, bridge=True)), {"dispatch", "register"})
            with patch("memo_study.evaluate.executive", side_effect=[{"response": '{"bridge":"Blue Ford"}'},
                                                                      {"response": '{"answer":" stone  isle "}'}]):
                result = evaluate_question({"retrieval_k": 2}, "iterative_bm25", question, index, documents, {}, None)
        self.assertTrue(result["bridge_correct"])
        self.assertTrue(result["all_support_present"])
        self.assertTrue(result["correct"])

    def test_primary_estimate_pairs_within_topic_and_averages_seeds(self):
        questions = [{"id": key, "group": group, "kind": "project_relay_release"}
                     for key, group in [("a", "one"), ("b", "one"), ("c", "two")]]
        treatment = [{("memory", key): {"correct": score} for key, score in zip("abc", scores)}
                     for scores in ([True, True, True], [True, False, True])]
        control = [{("bm25", key): {"correct": score} for key, score in zip("abc", [False, False, True])}]
        stats = joined_delta(questions, treatment, "memory", control, "bm25")
        self.assertEqual(stats["difference"], 0.375)
        self.assertEqual(stats["topic_count"], 2)


if __name__ == "__main__":
    unittest.main()
