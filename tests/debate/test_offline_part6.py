import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from arena.judge.evaluate_bias import (
    BiasCase,
    SavedOutcome,
    prepare_variants,
    summarize_bias,
)
from arena.judge.llama_judge import judge
from arena.tuning.compare_runs import compare_runs
from arena.tuning.data_util.jsonl import read_jsonl, write_jsonl
from arena.tuning.evaluate_extraction import (
    ExpectedTurn,
    SavedTurn,
    evaluate_extraction,
)
from arena.tuning.report_results import build_report, report_markdown

FIXTURES = Path(__file__).parent / "fixtures"


class RubricTests(unittest.TestCase):
    def setUp(self):
        self.case = next(read_jsonl(FIXTURES / "tram-bias-debates.jsonl", BiasCase))
        self.outcomes = list(
            read_jsonl(FIXTURES / "tram-bias-outcomes.jsonl", SavedOutcome)
        )

    def test_seeded_mapping_caps_and_ledger_isolation(self):
        requests = []

        def fake_client(model, url, schema, messages):
            name = schema["json_schema"]["name"]
            payload = messages[-1]["content"]
            requests.append((name, payload))
            if name == "judge_rubric":
                return json.dumps(self.outcomes[1].scores)
            return '{"summary":"The ledger was considered after scoring."}'

        result = judge(
            self.case,
            "fake",
            "http://localhost",
            side_seed=0,
            ledger=[{"id": "ledger-only-marker"}],
            penalty_points=(0, 0),
            client=fake_client,
        )
        self.assertEqual(result["displayed_to_original"], {"A": "B", "B": "A"})
        self.assertEqual((result["speaker_a_score"], result["speaker_b_score"]), (3, 4))
        self.assertEqual(
            result["rubric"]["A"]["criteria"]["rebuttal"]["adjusted_score"], 2
        )
        self.assertEqual(result["verdict"]["winner"], "speaker_b")
        self.assertEqual(
            [name for name, _ in requests], ["judge_rubric", "judge_summary"]
        )
        self.assertIn("Speaker B: Dedicated tracks", requests[0][1])
        self.assertNotIn("ledger-only-marker", requests[0][1])
        self.assertNotIn("Alex", requests[0][1])
        summary_input = json.loads(requests[1][1])
        self.assertIn("Speaker A: Dedicated tracks", summary_input["transcript"])
        self.assertEqual(summary_input["ledger"], [{"id": "ledger-only-marker"}])

    def test_out_of_range_rubric_response_is_rejected(self):
        fake_scores = self.outcomes[0].scores
        assert isinstance(fake_scores, dict)
        fake_scores["speaker_a"]["clarity"]["score"] = 6
        with self.assertRaises(ValueError):
            judge(
                self.case,
                "fake",
                "http://localhost",
                client=lambda *args: json.dumps(fake_scores),
            )

    def test_flip_to_tie_and_missing_or_invalid_pairs(self):
        variants = list(prepare_variants([self.case]))
        report = summarize_bias(variants, self.outcomes)
        self.assertEqual(report["comparisons"]["swapped"]["flip_rate"], 0)
        self.assertEqual(report["comparisons"]["named"]["flip_rate"], 1)
        self.assertEqual(report["pairs"][1]["variant_winner"], "tie")
        self.assertEqual(report["comparisons"]["verbosity"]["missing"], 1)
        self.outcomes[2].scores = {"speaker_a": {}}
        report = summarize_bias(variants, self.outcomes)
        self.assertEqual(report["comparisons"]["named"]["invalid"], 1)
        self.assertIsNone(report["comparisons"]["named"]["flip_rate"])


class ExtractionRegressionTests(unittest.TestCase):
    def test_counts_only_grounded_claims_and_separates_request_errors(self):
        turns = list(read_jsonl(FIXTURES / "tram-expected-claims.jsonl", ExpectedTurn))
        mixed = turns[1]
        fact = mixed.claims[0]
        saved = [
            SavedTurn(turn_id="tram-1", speaker="A", error="timeout"),
            SavedTurn(
                turn_id=mixed.turn_id,
                speaker=mixed.speaker,
                claims=[
                    {"claim": fact.upper(), "source_quote": fact},
                    {"claim": fact, "source_quote": fact},
                    {"claim": "An invented claim", "source_quote": "An invented quote"},
                    {
                        "claim": "Spend more on buses.",
                        "source_quote": "I think the city should spend more on buses.",
                    },
                ],
            ),
            SavedTurn(turn_id="tram-3", speaker="A", claims=[]),
        ]
        report = evaluate_extraction(turns, saved)
        self.assertEqual(report["counts"]["matched_claims"], 1)
        self.assertEqual(report["counts"]["duplicate_claims"], 1)
        self.assertEqual(report["counts"]["invalid_quotes"], 1)
        self.assertEqual(report["counts"]["unexpected_claims"], 1)
        self.assertEqual(report["counts"]["request_failures"], 1)
        self.assertEqual(report["turns"][2]["status"], "compared")


class SavedAnalysisTests(unittest.TestCase):
    def test_comparison_checks_ids_settings_and_failure_status(self):
        with TemporaryDirectory() as work:
            baseline, candidate = [Path(work) / name for name in ("base", "candidate")]
            row = {
                "id": "claim-1",
                "expected_verdict": "Refuted",
                "predicted_verdict": "Refuted",
                "raw_response": "stub",
                "latency_ms": 100.0,
                "error": None,
            }
            report = {
                "backend": "lm_studio",
                "model": "fake",
                "system_prompt": "Test prompt",
                "dataset": {"sha256": "abc"},
                "generation": {"temperature": 0},
                "counts": {"selected": 1, "request_failures": 0},
                "complete": True,
                "metrics": {
                    "macro_f1": 1,
                    "refuted_precision": 1,
                    "invalid_response_rate": 0,
                },
            }
            for workers, path in enumerate((baseline, candidate), 1):
                path.mkdir()
                write_jsonl(path / "predictions.jsonl", [row])
                report["performance"] = {
                    "workers": workers,
                    "requests_per_second": workers * 10,
                }
                (path / "report.json").write_text(json.dumps(report), encoding="utf-8")
            comparison = compare_runs(baseline, candidate)
            self.assertEqual(
                comparison["performance"]["requests_per_second"]["delta"], 10
            )
            self.assertEqual(comparison["quality_issues"], [])

            write_jsonl(candidate / "predictions.jsonl", [dict(row, id="different")])
            report["generation"]["temperature"] = 1
            report["counts"]["request_failures"] = 1
            report["complete"] = False
            (candidate / "report.json").write_text(json.dumps(report), encoding="utf-8")
            comparison = compare_runs(baseline, candidate)
            self.assertEqual(len(comparison["quality_issues"]), 3)
            self.assertIsNone(comparison["quality"]["macro_f1"]["delta"])
            self.assertIsNone(comparison["performance"]["requests_per_second"]["delta"])

    def test_aggregate_includes_only_supplied_inputs(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "extraction.json"
            path.write_text(
                '{"evaluation":"synthetic_extraction","counts":{"matched":3}}',
                encoding="utf-8",
            )
            report = report_markdown(build_report({"extraction": path}))
            self.assertIn("Synthetic extraction regression", report)
            self.assertIn("| matched | 3 |", report)
            self.assertNotIn("E6", report)
