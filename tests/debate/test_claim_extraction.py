import json
import unittest
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import patch
from urllib.error import URLError

from arena.tuning.extract_claims import extract_turn, load_turns, validate_claims
from arena.tuning.verifier_client import map_requests

FIXTURE = Path(__file__).parent / "fixtures" / "tram-claim-turns.jsonl"


def answer(*quotes):
    return json.dumps(
        {"claims": [{"claim": quote, "source_quote": quote} for quote in quotes]}
    )


class ClaimExtractionTests(unittest.TestCase):
    def test_validate_two_facts_and_assign_stable_ids(self):
        turn = load_turns(FIXTURE)[0]
        first = "The city opened three tram stops in 2024."
        second = "The central line carried two million passengers in 2025."
        claims = validate_claims(turn, answer(first, second, first))
        self.assertEqual([row["claim_id"] for row in claims], ["tram-1:1", "tram-1:2"])
        self.assertEqual([row["source_quote"] for row in claims], [first, second])

    def test_invented_quote_is_an_explicit_failure(self):
        turn = load_turns(FIXTURE)[0]
        with patch(
            "arena.tuning.extract_claims.request_answer",
            return_value=answer("Four stops opened in 2024."),
        ):
            row = extract_turn(turn, "stub", "http://localhost", {}, "")
        self.assertEqual(row["turn_id"], "tram-1")
        self.assertEqual(row["speaker"], "A")
        self.assertEqual(row["error"], "invalid_response")
        self.assertIsNone(row["claims"])

    def test_mixed_and_opinion_only_turns_keep_original_ids(self):
        _, mixed, opinions = load_turns(FIXTURE)
        with patch(
            "arena.tuning.extract_claims.request_answer",
            side_effect=[
                answer("The city opened two tram stops in 2024."),
                answer(),
            ],
        ):
            fact_row = extract_turn(mixed, "stub", "http://localhost", {}, "")
            opinion_row = extract_turn(opinions, "stub", "http://localhost", {}, "")
        self.assertEqual(
            [row["turn_id"] for row in (fact_row, opinion_row)], ["tram-2", "tram-3"]
        )
        self.assertEqual(len(fact_row["claims"]), 1)
        self.assertEqual(opinion_row["claims"], [])
        self.assertIsNone(opinion_row["error"])

    def test_api_failure_keeps_turn_metadata(self):
        turn = load_turns(FIXTURE)[1]
        with patch(
            "arena.tuning.extract_claims.request_answer",
            side_effect=URLError(TimeoutError("timed out")),
        ):
            row = extract_turn(turn, "stub", "http://localhost", {}, "")
        self.assertEqual(
            (row["turn_id"], row["speaker"], row["error"]), ("tram-2", "B", "timeout")
        )
        self.assertIsNone(row["claims"])

    def test_two_workers_preserve_input_order(self):
        started = Barrier(2)
        second_finished = Event()
        completion_order = []

        def request(index):
            started.wait(timeout=3)
            if index == 0:
                self.assertTrue(second_finished.wait(timeout=3))
            completion_order.append(index)
            if index == 1:
                second_finished.set()
            return index

        self.assertEqual(list(map_requests(request, [0, 1], 2)), [0, 1])
        self.assertEqual(completion_order, [1, 0])
