import json
from pathlib import Path
import shutil
import tempfile
import unittest

import harness
from hearing import model_hearing, run_round
from register import score


class HarnessTests(unittest.TestCase):
    def test_hearing_preserves_discrepancy_and_negative_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            index_path = Path(directory) / "index.json"
            harness.ingest(Path(__file__).parent / "demo", index_path)
            index = json.loads(index_path.read_text())
        question = "How many hours did Harbor Point report?"
        report = harness.ask(
            index, question, 8, {"vector": None, "knowledge_graph": None, "judge": None},
            1, {"question": question, "expected_documents": ["reconciliation.txt"]},
            harness.vector_agent, harness.graph_agent, harness.disputes,
            harness.model_round, harness.words)
        self.assertEqual(report["disposition"], "contested")
        self.assertEqual(report["coverage"]["expected_missing"], ["reconciliation.txt"])
        quotes = [report["evidence"][key] for key in report["potential_conflicts"][0]["evidence"]]
        self.assertEqual({(row["document"], row["page"]) for row in quotes},
                         {("invoice.txt", 1), ("timesheet.txt", 2)})
        self.assertTrue(all(report["cross_examination"].values()))
        for row in report["retrieval_paths"]["knowledge_graph"]:
            for edge in row["path"]:
                self.assertIn(edge["evidence"], report["evidence"])
        for row in report["retrieval_paths"]["vector"]:
            self.assertTrue(set(row["path"]) <= report["evidence"].keys())

    def test_graph_expands_by_entity_without_passage_similarity(self):
        index = {"edges": [
            dict(subject="Harbor Point", predicate="operated", object="Dock 7", evidence="a"),
            dict(subject="Dock 7", predicate="closed on", object="Tuesday", evidence="b"),
        ]}
        result = harness.graph_agent("Harbor Point", index, 8)
        self.assertEqual([edge["evidence"] for edge in result[1]["path"]], ["a", "b"])

    def test_rejects_seeded_false_quote_and_wrong_target(self):
        evidence = {"a": {"excerpt": "The timesheet records 148 hours.", "method": "native"}}
        correct = dict(quote="148 hours", evidence=["a"], status="challenge",
                       objection="Check the reporting scope", target="w:1")
        rows = [correct, dict(correct, quote="149 hours"),
                dict(correct, evidence=["a", "invented"]), dict(correct, target="w:9"),
                dict(correct, status=[])]
        accepted, log = run_round("mock", lambda *_: rows, "", {}, evidence,
                                  ("challenge",), ("objection",), ["w:1"])
        self.assertEqual(len(accepted), 1)
        self.assertEqual(log["rejected"], dict(quote=1, citation=1, target=1, schema=1))

    def test_model_hearing_routes_roles_and_targets(self):
        calls = []
        evidence = {"a": {"excerpt": "148 hours", "method": "ocr"}}

        def model(command, prompt, payload):
            calls.append(command)
            row = dict(quote="148 hours", evidence=["a"])
            if "sworn-style" in prompt:
                return [dict(row, claim="148 hours", basis="Source transcription",
                             what_would_overturn="A clearer scan", status="direct")]
            if "Cross-examine" in prompt:
                return [dict(row, target=payload["opposing_testimony"][0]["id"],
                             objection="What is the reporting period?", status="challenge")]
            if "Answer objections" in prompt:
                return [dict(row, target=payload["objections"][0]["id"],
                             response="The period is unspecified", status="narrow")]
            return [dict(row, finding="Scope is unresolved", hypothesis="Different periods",
                         basis="No dates in excerpt", status="contested",
                         what_would_overturn="Dated reconciliation")]

        result = model_hearing("What was reported?",
                               {"vector": "v", "knowledge_graph": "g", "judge": "j"},
                               {"vector": [{"id": "a"}], "knowledge_graph": [{"id": "a"}]},
                               evidence, [], None, model)
        self.assertEqual(calls, ["v", "g", "v", "g", "v", "g", "j"])
        self.assertEqual(result["cross_examination"]["vector"][0]["target"],
                         result["testimony"]["knowledge_graph"][0]["id"])
        self.assertEqual(result["replies"]["vector"][0]["target"],
                         result["cross_examination"]["knowledge_graph"][0]["id"])
        self.assertTrue(result["findings"][0]["provisional"])

    @unittest.skipUnless(shutil.which("tesseract"), "Tesseract required")
    def test_scanned_pdf_preserves_page_and_ocr(self):
        import fitz

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus"
            corpus.mkdir()
            with fitz.open() as document:
                page = document.new_page()
                page.insert_text((70, 120), "HARBOR POINT 148 HOURS", fontsize=24)
                image = page.get_pixmap(dpi=140)
            with fitz.open() as document:
                document.new_page()
                page = document.new_page()
                page.insert_image(page.rect, pixmap=image)
                document.save(corpus / "scan.pdf")
            index = root / "index.json"
            harness.ingest(corpus, index)
            rows = json.loads(index.read_text())["evidence"].values()
            self.assertTrue(any(row["page"] == 2 and row["method"] == "ocr"
                                and "148" in row["excerpt"] for row in rows))
            self.assertTrue(any(row["page"] == 2 and row["method"] == "graphic"
                                for row in rows))

    def test_brier_excludes_unresolved(self):
        result = score([dict(id="a", probability=0.75, outcome=1),
                        dict(id="b", probability=0.50, outcome=None)])
        self.assertEqual(result, dict(resolved=1, unresolved=1, brier=0.0625))


if __name__ == "__main__":
    unittest.main()
