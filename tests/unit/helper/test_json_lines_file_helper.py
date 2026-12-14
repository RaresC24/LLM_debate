import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.json_lines_file_helper import JsonLinesFileHelper


class FakeLineModel(BaseModel):
    source_url: str


class TestJsonLinesFileHelper:
    @pytest.mark.asyncio
    async def test_write_json_lines_writes_one_json_object_per_line(
        self, tmp_path: Path
    ) -> None:
        file_path = tmp_path / "research" / "ban-nuclear-power.jsonl"

        await JsonLinesFileHelper().write_json_lines(
            file_path,
            [
                FakeLineModel(source_url="https://a.test/1"),
                FakeLineModel(source_url="https://a.test/2"),
            ],
        )

        lines = file_path.read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["source_url"] for line in lines] == [
            "https://a.test/1",
            "https://a.test/2",
        ]
        assert list(file_path.parent.iterdir()) == [file_path]

    @pytest.mark.asyncio
    async def test_write_json_lines_replaces_an_older_file(
        self, tmp_path: Path
    ) -> None:
        file_path = tmp_path / "ban-nuclear-power.jsonl"
        file_path.write_text("old line\n", encoding="utf-8")

        await JsonLinesFileHelper().write_json_lines(file_path, [])

        assert file_path.read_text(encoding="utf-8") == ""

    @pytest.mark.asyncio
    async def test_write_json_lines_raises_when_the_file_cannot_be_written(
        self, tmp_path: Path
    ) -> None:
        blocking_file = tmp_path / "research"
        blocking_file.write_text("not a folder", encoding="utf-8")
        file_path = blocking_file / "ban-nuclear-power.jsonl"

        with pytest.raises(AppException) as error:
            await JsonLinesFileHelper().write_json_lines(file_path, [])

        assert error.value.error_code is AppErrorCode.DATA_FILE_WRITE_FAILED
        assert error.value.details == [{"path": str(file_path)}]
