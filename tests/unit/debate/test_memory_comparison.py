import pytest

from arena.debate.memory import TrimmingMemory
from arena.debate.memory_comparison import (
    SAMPLE_SPEECHES,
    count_kept,
    measure_memory,
)
from tests.unit.debate.pretend import PretendMemory


class TestMemoryComparison:
    def test_every_point_is_in_its_own_speech_and_in_no_other(self) -> None:
        texts = [text for text, _ in SAMPLE_SPEECHES]
        for number, (_, points) in enumerate(SAMPLE_SPEECHES):
            for point in points:
                found_in = [
                    i for i, text in enumerate(texts) if count_kept([point], text)
                ]
                assert found_in == [number], point

    def test_count_kept_looks_for_whole_words(self) -> None:
        assert count_kept(["27", "3.2", "Marlow"], "27%, 3.2 million, MARLOW.") == 3
        assert count_kept(["27", "2", "9"], "127 people, 3.2 million, 9.5 km") == 0

    @pytest.mark.asyncio
    async def test_trimming_forgets_the_early_points(self) -> None:
        memory_score_model = await measure_memory(TrimmingMemory())

        assert memory_score_model.early_kept == 0
        assert memory_score_model.early_total == 12
        assert memory_score_model.late_kept == memory_score_model.late_total == 4

    @pytest.mark.asyncio
    async def test_a_perfect_summary_keeps_every_point(self) -> None:
        memory_score_model = await measure_memory(PretendMemory())

        assert memory_score_model.early_kept == 12
        assert memory_score_model.late_kept == 4
