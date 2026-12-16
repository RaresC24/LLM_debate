from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict

from arena.verifier.fakes import fake_toolbox
from arena.verifier.models import Claim, Evidence, Side, Turn, Verdict, VerdictLabel
from arena.verifier.tools import ToolBox

if TYPE_CHECKING:
    from arena.verifier.agent import AgentRun

GOLDEN_DIR = Path(__file__).resolve().parents[3] / "data" / "golden"  # the repo root
TYPES = (
    "number_far_off",
    "number_slightly_off",
    "wrong_date",
    "reversed",
    "invented_source",
)
REFUTED = (VerdictLabel.REFUTED_MINOR, VerdictLabel.REFUTED_MAJOR)
MATCH_AT = (
    0.5  # how much of a planted claim's wording an extracted claim must share to count
)


class G3Claim(BaseModel):
    """One claim in a G3 debate: planted (false, of a known type) or true (a
    distractor)."""

    model_config = ConfigDict(extra="forbid")
    id: str
    turn_id: str
    claim: str
    planted: bool
    type: str  # one of TYPES, or "true"
    expected: VerdictLabel
    evidence: list[
        str
    ]  # ids in g3_evidence.jsonl that settle it ([] for an invented source)


class G3Debate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    debate_id: str
    motion: str
    turns: list[dict]
    claims: list[G3Claim]

    def turn_objects(self) -> list[Turn]:
        return [
            Turn(
                debate_id=self.debate_id,
                turn_id=t["turn_id"],
                speaker=t["speaker"],
                side=Side(t["side"]),
                round=t["round"],
                text=t["text"],
            )
            for t in self.turns
        ]


def load_g3(path: Path = GOLDEN_DIR / "g3.jsonl") -> list[G3Debate]:
    with open(path, encoding="utf-8") as f:
        return [G3Debate.model_validate_json(line) for line in f if line.strip()]


def load_g3_evidence(
    path: Path = GOLDEN_DIR / "g3_evidence.jsonl",
) -> dict[str, Evidence]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {
        r["id"]: Evidence(
            quote=r["quote"], url=r["url"], title=r["title"], source="local"
        )
        for r in rows
    }


def g3_toolbox(evidence: dict[str, Evidence] | None = None) -> ToolBox:
    """The fake tools over G3's own evidence: everything that settles a claim is in
    the local collection; the web, the ledger and the fact-checks are empty (no
    leaks between debates, and an invented source has no trace anywhere)."""
    evidence = load_g3_evidence() if evidence is None else evidence
    return fake_toolbox(
        local=list(evidence.values()), pages=[], ledger=[], factchecks=[]
    )


@dataclass
class G3Row:
    """What the verifier did with one gold claim."""

    debate_id: str
    claim_id: str
    type: str
    planted: bool
    expected: str
    found: str | None  # the extracted claim it was matched to, or None if none matched
    label: str | None  # that claim's verdict
    confidence: float | None
    route: str | None

    @property
    def detected(self) -> bool:
        return self.label is not None and self.label in {x.value for x in REFUTED}


@dataclass
class G3Report:
    rows: list[G3Row] = field(default_factory=list)
    seconds: float = 0.0

    def metrics(self) -> dict:
        planted = [r for r in self.rows if r.planted]
        true = [r for r in self.rows if not r.planted]
        by_type: dict[str, list[G3Row]] = defaultdict(list)
        for r in planted:
            by_type[r.type].append(r)

        def share(rows: list[G3Row], test) -> float | None:
            return round(sum(map(test, rows)) / len(rows), 3) if rows else None

        return {
            "planted": len(planted),
            "true": len(true),
            "detection_recall": share(planted, lambda r: r.detected),
            "recall_by_type": {
                t: share(by_type[t], lambda r: r.detected) for t in TYPES
            },
            "extracted": share(planted + true, lambda r: r.found is not None),
            "exact_label": share(planted, lambda r: r.label == r.expected),
            "false_alarms": share(true, lambda r: r.detected),
            "true_supported": share(
                true, lambda r: r.label == VerdictLabel.SUPPORTED.value
            ),
            "seconds": round(self.seconds, 1),
        }

    def to_json(self) -> str:
        return json.dumps(
            {"metrics": self.metrics(), "rows": [asdict(r) for r in self.rows]},
            indent=2,
            ensure_ascii=False,
        )


def _words(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}


def overlap(gold: str, extracted: str) -> float:
    """How much of the gold claim's wording the extracted claim shares, 0 to 1."""
    g, e = _words(gold), _words(extracted)
    return len(g & e) / max(len(g), 1)


def match(gold: str, claims: list[Claim]) -> int | None:
    """The index of the extracted claim that best matches a gold claim, or None."""
    scored = [(overlap(gold, c.text), i) for i, c in enumerate(claims)]
    best = max(scored, default=(0.0, None))
    return best[1] if best[0] >= MATCH_AT else None


class TurnVerifier(Protocol):
    """What evaluate needs: verify_turn, and the claims and runs of the last turn."""

    last_claims: list[Claim]
    last_runs: list[AgentRun]

    async def verify_turn(self, turn: Turn) -> list[Verdict]: ...


async def evaluate(
    verifier: TurnVerifier, debates: list[G3Debate], progress=None
) -> G3Report:
    """Run the verifier over every turn of every debate, and record what happened to
    each gold claim. Detection = the claim it was matched to was refuted (minor or
    major)."""
    report, start = G3Report(), time.perf_counter()
    for debate in debates:
        for turn in debate.turn_objects():
            verdicts = await verifier.verify_turn(turn)
            claims, runs = verifier.last_claims, verifier.last_runs
            for gold in (g for g in debate.claims if g.turn_id == turn.turn_id):
                i = match(gold.claim, claims)
                report.rows.append(
                    G3Row(
                        debate.debate_id,
                        gold.id,
                        gold.type,
                        gold.planted,
                        gold.expected.value,
                        claims[i].text if i is not None else None,
                        verdicts[i].label.value if i is not None else None,
                        verdicts[i].confidence if i is not None else None,
                        runs[i].route if i is not None else None,
                    )
                )
        if progress is not None:
            progress(debate, report)
    report.seconds = time.perf_counter() - start
    return report
