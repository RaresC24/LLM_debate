import pytest

from arena.verifier.fakes import fake_toolbox
from arena.verifier.fixed import FixedPipeline
from arena.verifier.models import Claim, ClaimKind, VerdictLabel
from tests.unit.verifier.live import SERVER, LiveBackend, server_is_up

pytestmark = pytest.mark.live


async def check(text: str):
    pipeline = FixedPipeline(LiveBackend(), fake_toolbox())
    return await pipeline.check(
        Claim(
            claim_id="t1-c1",
            turn_id="t1",
            text=text,
            kind=ClaimKind.FACTUAL,
            priority=1,
        )
    )


@pytest.mark.asyncio
@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
async def test_live_fixed_supports_what_the_local_evidence_says():
    run = await check(
        "Germany shut down its last three nuclear reactors in April 2023."
    )
    assert run.verdict.label is VerdictLabel.SUPPORTED
    assert [c.tool for c in run.calls] == ["retrieve_evidence"]


@pytest.mark.asyncio
@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
async def test_live_fixed_never_reaches_the_web_when_local_results_exist():
    # the agent searches the web here and refutes the claim; the fixed pipeline can't
    run = await check("Germany's power-sector emissions rose in 2023.")
    assert "web_search" not in [c.tool for c in run.calls]
    assert run.verdict.label is not VerdictLabel.SUPPORTED
