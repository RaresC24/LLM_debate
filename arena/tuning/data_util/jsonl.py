"""Read and write validated JSONL records."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_jsonl(path, model):
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            if line.strip():
                try:
                    yield model.model_validate_json(line)
                except ValueError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error


def write_jsonl(path, rows):
    temporary = NamedTemporaryFile(
        dir=path.parent, encoding="utf-8", mode="w", newline="\n", delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary as output:
            for row in rows:
                data = row.model_dump(mode="json", exclude_unset=True)
                output.write(json.dumps(data, ensure_ascii=False) + "\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
