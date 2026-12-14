import json
from pathlib import Path

import pytest

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.helper.research_file_writer import ResearchFileWriter
from tests.unit.web.web_builders import build_research_evidence


class TestResearchFileWriter:
    @pytest.mark.asyncio
    async def test_write_research_evidence_writes_one_json_object_per_line(
        self, tmp_path: Path
    ) -> None:
        research_file = tmp_path / "research" / "ban-nuclear-power.jsonl"
        research_evidence = [
            build_research_evidence("https://a.test/1"),
            build_research_evidence("https://a.test/2"),
        ]

        await ResearchFileWriter().write_research_evidence(
            research_file, research_evidence
        )

        lines = research_file.read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["source_url"] for line in lines] == [
            "https://a.test/1",
            "https://a.test/2",
        ]
        assert list(research_file.parent.iterdir()) == [research_file]

    @pytest.mark.asyncio
    async def test_write_research_evidence_replaces_an_older_file(
        self, tmp_path: Path
    ) -> None:
        research_file = tmp_path / "ban-nuclear-power.jsonl"
        research_file.write_text("old line\n", encoding="utf-8")

        await ResearchFileWriter().write_research_evidence(research_file, [])

        assert research_file.read_text(encoding="utf-8") == ""

    @pytest.mark.asyncio
    async def test_write_research_evidence_raises_when_the_file_cannot_be_written(
        self, tmp_path: Path
    ) -> None:
        blocking_file = tmp_path / "research"
        blocking_file.write_text("not a folder", encoding="utf-8")
        research_file = blocking_file / "ban-nuclear-power.jsonl"

        with pytest.raises(AppException) as error:
            await ResearchFileWriter().write_research_evidence(research_file, [])

        assert error.value.error_code is AppErrorCode.RESEARCH_FILE_WRITE_FAILED
        assert error.value.details == [{"path": str(research_file)}]
