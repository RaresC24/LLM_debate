import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from arena.tuning.data_util.jsonl import write_jsonl
from arena.tuning.data_util.models import ChatMessage, TrainingExample
from arena.tuning.data_util.sft import load_rows, prepare_tokens
from arena.tuning.evaluate_verifier import metrics
from arena.tuning.paths import data_directory
from arena.tuning.sft_runtime import parse_verdict, run_directory


def training_row():
    """Create one tiny valid training row used by the SFT unit tests."""
    return TrainingExample(
        id="train-1",
        messages=[
            ChatMessage(role="system", content="Check the claim."),
            ChatMessage(role="user", content='{"claim":"A claim.","evidence":[]}'),
            ChatMessage(
                role="assistant",
                content='{"verdict":"Unverifiable","reason":"No evidence."}',
            ),
        ],
    )


class Tokenizer:
    """Minimal deterministic tokenizer substitute for tests without a model."""

    eos_token_id = 9

    def apply_chat_template(self, messages, **options):
        """Return fixed prompt tokens so completion masking is easy to assert."""
        return [1, 2, 3]

    def encode(self, text, **options):
        """Return fixed target tokens instead of loading a real tokenizer."""
        return [4, 5]


class SFTTests(unittest.TestCase):
    """Check SFT data preparation, leakage guards, metrics, and path settings."""

    def test_mask_excludes_prompt_and_includes_stop_token(self):
        """Prompt tokens get no loss; answer tokens and EOS do get loss."""
        self.assertEqual(
            prepare_tokens([training_row()], Tokenizer(), 6),
            [
                {
                    "input_ids": [1, 2, 3, 4, 5, 9],
                    "completion_mask": [0, 0, 0, 1, 1, 1],
                }
            ],
        )
        with self.assertRaisesRegex(ValueError, "No complete examples"):
            prepare_tokens([training_row()], Tokenizer(), 5)

    def test_rejects_split_with_overlapping_claims(self):
        """The loader must reject the same claim in train and validation."""
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "train.jsonl"
            write_jsonl(path, [training_row()])
            with self.assertRaisesRegex(ValueError, "overlapping claims"):
                load_rows(path, path)

    def test_held_out_metrics_include_invalid_output_as_a_miss(self):
        """Malformed predictions count against metrics; too-long rows are skipped."""
        rows = [
            {
                "expected_verdict": "Refuted",
                "predicted_verdict": "Refuted",
                "latency_ms": 20.0,
            },
            {
                "expected_verdict": "Supported",
                "predicted_verdict": None,
                "latency_ms": 40.0,
            },
            {
                "expected_verdict": "Unverifiable",
                "predicted_verdict": None,
                "latency_ms": None,
            },
        ]
        result = metrics(rows)
        self.assertEqual(result["refuted_precision"], 1.0)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)
        self.assertEqual(result["invalid_response_rate"], 0.5)
        self.assertEqual(result["median_latency_ms"], 30.0)
        self.assertEqual(result["skipped"], 1)

    def test_invalid_result_and_unsafe_run_name(self):
        """Reject unknown verdicts and run names that could escape the run folder."""
        self.assertIsNone(parse_verdict('{"verdict":"Wrong","reason":"Invalid label"}'))
        with self.assertRaises(ValueError):
            run_directory("../another-run")

    def test_directories_come_from_environment(self):
        """The environment variables control data and run output locations."""
        with patch.dict(
            "os.environ",
            {"ARENA_DATA_DIR": "custom-data", "ARENA_RUNS_DIR": "custom-runs"},
        ):
            self.assertEqual(data_directory(), Path("custom-data"))
            self.assertEqual(run_directory("test-run"), Path("custom-runs/test-run"))
