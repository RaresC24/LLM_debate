import json
import unittest
from pathlib import Path

from arena.judge.llama_judge import judge, load_ledger, parse_summary

FIXTURES = Path(__file__).parent / "judge" / "fixtures"


class JudgeTests(unittest.TestCase):
    """Check judge call ordering and protect scores from the summary stage."""

    def test_summary_receives_ledger_after_scoring(self):
        """The first request sees only transcript; the second also sees ledger."""
        transcript = (FIXTURES / "tram-transcript.txt").read_text(encoding="utf-8")
        ledger = load_ledger(FIXTURES / "tram-ledger.json")
        self.assertIn(ledger[0]["claim"], transcript)
        calls = []

        def fake_client(model, url, format_spec, messages):
            """Record each fake request and return a valid response for its schema."""
            name = format_spec["json_schema"]["name"]
            calls.append((name, messages[-1]["content"]))
            if name == "judge_result":
                return (
                    '{"speaker_a_score":3,"speaker_b_score":5,'
                    '"reason":"B answered directly."}'
                )
            return (
                '{"summary":"The report refuted the claim that '
                'three stops opened in 2024."}'
            )

        result = judge(
            transcript,
            "substitute-model",
            "http://localhost",
            ledger=ledger,
            client=fake_client,
        )
        self.assertEqual(calls[0], ("judge_result", transcript))
        self.assertEqual(calls[1][0], "judge_summary")
        summary_input = json.loads(calls[1][1])
        self.assertEqual(summary_input["ledger"], ledger)
        self.assertEqual(summary_input["scores"]["speaker_a_score"], 3)
        self.assertEqual(result["speaker_a_score"], 3)
        self.assertEqual(result["speaker_b_score"], 5)
        self.assertIn("refuted", result["summary"])

    def test_smoke_call_keeps_scores_only(self):
        """Without a ledger, make just one scoring request and return its scores."""
        calls = []

        def fake_client(model, url, format_spec, messages):
            """Record which response schema was requested and return fixed scores."""
            calls.append(format_spec["json_schema"]["name"])
            return (
                '{"speaker_a_score":2,"speaker_b_score":4,'
                '"reason":"B answered directly."}'
            )

        result = judge(
            "Speaker A: Opening statement.",
            "model",
            "http://localhost",
            client=fake_client,
        )
        self.assertEqual(calls, ["judge_result"])
        self.assertEqual(
            result,
            {
                "speaker_a_score": 2,
                "speaker_b_score": 4,
                "reason": "B answered directly.",
            },
        )

    def test_summary_cannot_replace_scores(self):
        """Reject a summary object that tries to add score fields."""
        with self.assertRaises(ValueError):
            parse_summary('{"summary":"A debate.","speaker_a_score":1}')
