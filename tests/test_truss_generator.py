"""Validate truss exports, exact feature matching, and circuit certificates."""

import copy
import importlib.util
import random
import unittest

from scripts.audit_truss_difficulty import local_k4_prediction
from src.laman_diagnostics import candidate_features
from src.oracle import certificate_valid
from src.truss_benchmark import (
    damaged_truss, label_candidates, make_record, matched_pair,
    balanced_candidates, keep_unique_pair,
)
from src.truss_generator import panel_truss
from src.truss_validation import validate_truss_record

HAS_PYRIGI = importlib.util.find_spec("pyrigi") is not None


def sample_records():
    base = damaged_truss("pratt", 4, random.Random("0:pratt:4:0"))
    table = label_candidates(base)
    return base, [make_record(base, row["candidate"], "fixture", 0, "panel", "control")
                  for row in balanced_candidates(table, 1, random.Random(0))]


class TrussGeneratorTests(unittest.TestCase):
    def test_parents_have_canonical_laman_structure(self):
        for style in ("pratt", "howe", "warren"):
            for panels in (2, 4, 6):
                with self.subTest(style=style, panels=panels):
                    n, edges, potential = panel_truss(panels, style)
                    self.assertEqual((n, len(edges)), (2 * panels + 2, 4 * panels + 1))
                    self.assertEqual(edges, sorted(set(edges)))
                    self.assertTrue(set(edges) <= set(potential))
                    if HAS_PYRIGI:
                        from src.rigidity_labels import make_graph
                        self.assertTrue(make_graph(n, edges).is_min_rigid(dim=2))

    def test_labels_certificates_and_damage_metadata(self):
        count = 0
        for style in ("pratt", "howe", "warren"):
            for index in range(3):
                base = damaged_truss(style, 4, random.Random(f"0:{style}:4:{index}"))
                selected = balanced_candidates(label_candidates(base), 1, random.Random(0))
                for row in selected:
                    rec = make_record(base, row["candidate"], f"{style}_{index}", 0, "panel", "control")
                    checked = validate_truss_record(rec, use_pyrigi=HAS_PYRIGI)
                    self.assertEqual(checked["pyrigi_checked"], HAS_PYRIGI)
                    self.assertFalse(rec["base_dependent"])
                    self.assertFalse(set(map(tuple, rec["damaged"])) & set(map(tuple, rec["edges"])))
                    self.assertEqual(rec["source_to_record"], list(range(rec["num_nodes"])))
                    count += 1
        self.assertGreater(count, 0)

    def test_generation_is_deterministic(self):
        outputs = []
        for _ in range(2):
            base, records = sample_records()
            self.assertTrue(records)
            outputs.append((base, records))
        self.assertEqual(outputs[0], outputs[1])

    def test_panel_feature_matching_still_has_a_k4_shortcut(self):
        pair = None
        for index in range(6):
            base = damaged_truss("pratt", 4, random.Random(f"0:pratt:4:{index}"))
            pair = matched_pair(base, label_candidates(base), "panel_fixture", 0)
            if pair:
                break
        self.assertIsNotNone(pair)
        self.assertEqual([rec["label"] for rec in pair], [0, 1])
        self.assertEqual(pair[0]["edges"], pair[1]["edges"])
        self.assertEqual(pair[0]["matched_features"], pair[1]["matched_features"])
        self.assertEqual(len(pair[1]["circuit_edges"]), 6)
        for rec in pair:
            self.assertEqual(local_k4_prediction(rec["num_nodes"], rec["edges"], rec["candidate_edge"]), rec["label"])

    def test_cross_panel_pair_has_verified_nonlocal_circuit(self):
        base = damaged_truss("pratt", 8, random.Random("0:pratt:8:0"))
        pair = matched_pair(base, label_candidates(base, "cross_panel"), "long_fixture", 0, "cross_panel", 10)
        self.assertIsNotNone(pair)
        self.assertEqual([rec["label"] for rec in pair], [0, 1])
        vectors = []
        for rec in pair:
            validate_truss_record(rec, use_pyrigi=HAS_PYRIGI)
            columns = rec["panels"] + 1
            u, v = rec["candidate_edge"]
            self.assertGreaterEqual(abs(u % columns - v % columns), 2)
            vectors.append(candidate_features(rec["num_nodes"], rec["edges"], rec["candidate_edge"]))
            self.assertEqual(local_k4_prediction(rec["num_nodes"], rec["edges"], rec["candidate_edge"]), 0)
        self.assertEqual(vectors[0], vectors[1])
        self.assertGreaterEqual(vectors[0][-1], 5)
        self.assertGreaterEqual(len(pair[1]["circuit_edges"]), 10)
        self.assertGreater(len(set(map(tuple, pair[1]["edges"])) - set(map(tuple, pair[1]["circuit_edges"]))), 0)
        seen = {}
        self.assertTrue(keep_unique_pair(pair, seen))
        self.assertFalse(keep_unique_pair(pair, seen))
        relabeled = []
        for rec in pair:
            n = rec["num_nodes"]
            relabeled.append({"num_nodes": n,
                              "edges": sorted(tuple(sorted((n - 1 - u, n - 1 - v))) for u, v in rec["edges"]),
                              "candidate_edge": sorted(n - 1 - vertex for vertex in rec["candidate_edge"])})
        self.assertFalse(keep_unique_pair(relabeled, seen))

    def test_dependent_base_can_have_multiple_certificates(self):
        left = [(0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        right = [(0, 4), (0, 5), (1, 4), (1, 5), (4, 5)]
        certs = [[list(edge) for edge in sorted(body + [(0, 1)])] for body in (left, right)]
        rec = {"num_nodes": 6, "edges": sorted(left + right), "candidate_edge": [0, 1],
               "label": 1, "base_dependent": True, "circuit_edges": certs[0], "certificates": certs}
        checked = validate_truss_record(rec, use_pyrigi=HAS_PYRIGI)
        self.assertFalse(checked["base_independent"])
        self.assertEqual(checked["certificate_count"], 2)

    def test_reject_bad_graph_label_certificate_and_damage(self):
        _, records = sample_records()
        self.assertTrue(records)
        redundant = next(rec for rec in records if rec["label"] == 1)
        mutations = []
        wrong = copy.deepcopy(redundant)
        wrong["label"] = 0
        mutations.append(wrong)
        wrong = copy.deepcopy(redundant)
        wrong["edges"].append(wrong["edges"][0])
        mutations.append(wrong)
        wrong = copy.deepcopy(redundant)
        wrong["edges"][0] = [0, 0]
        mutations.append(wrong)
        wrong = copy.deepcopy(redundant)
        wrong["candidate_edge"] = wrong["edges"][0]
        mutations.append(wrong)
        wrong = copy.deepcopy(redundant)
        wrong["damaged"] = [wrong["edges"][0]]
        mutations.append(wrong)
        wrong = copy.deepcopy(redundant)
        wrong["circuit_edges"] = None
        wrong["certificates"] = None
        mutations.append(wrong)
        wrong = copy.deepcopy(redundant)
        wrong["circuit_edges"] = None
        mutations.append(wrong)
        wrong = copy.deepcopy(redundant)
        outside = next(edge for edge in wrong["edges"] if edge not in wrong["circuit_edges"])
        wrong["circuit_edges"] = sorted(wrong["circuit_edges"] + [outside])
        wrong["certificates"] = [wrong["circuit_edges"]]
        mutations.append(wrong)
        wrong = copy.deepcopy(redundant)
        wrong["edges"][0] = [0, wrong["num_nodes"]]
        mutations.append(wrong)
        independent = copy.deepcopy(next(rec for rec in records if rec["label"] == 0))
        independent["certificates"] = redundant["certificates"]
        mutations.append(independent)
        for index, wrong in enumerate(mutations):
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_truss_record(wrong, use_pyrigi=HAS_PYRIGI)


@unittest.skipUnless(importlib.util.find_spec("torch_geometric"), "Requires the model's Torch/PyG environment")
class TrussDataInterfaceTests(unittest.TestCase):
    def test_existing_record_converter(self):
        from src.data import record_to_data
        from src.models import shortcut_features

        _, records = sample_records()
        self.assertTrue(records)
        for rec in records:
            data = record_to_data(rec)
            self.assertEqual(data.y.item(), rec["label"])
            self.assertEqual(data.candidate.tolist(), [rec["candidate_edge"]])
            self.assertEqual(data.edge_index.shape[1], 2 * len(rec["edges"]))
            self.assertEqual(int(data.x[:, 1].sum()), 2)
            self.assertEqual(shortcut_features(data).tolist()[0],
                             list(candidate_features(rec["num_nodes"], rec["edges"], rec["candidate_edge"])))
            expected = len(rec["circuit_edges"]) - 1 if rec["label"] else 0
            self.assertEqual(int(data.circuit_mask.sum()), expected)


if __name__ == "__main__":
    unittest.main()
