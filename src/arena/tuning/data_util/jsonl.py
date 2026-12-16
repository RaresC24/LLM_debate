"""Read and write validated JSONL records."""

import json
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_jsonl(path, model):
    """Yield validated records from a JSONL file, reporting bad row numbers.

    Args:
        path: File containing one JSON object per non-blank line.
        model: Pydantic class that describes and validates one row.
    """
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            if line.strip():
                try:
                    yield model.model_validate_json(line)
                except ValueError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error


def write_jsonl(path, rows):
    """Write model objects or dictionaries as JSONL via a temporary file.

    The final path is replaced only after all rows have been serialized, which
    avoids leaving a partially written dataset if serialization fails.
    """
    temporary_path = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, encoding="utf-8", mode="w", newline="\n", delete=False
        ) as output:
            temporary_path = Path(output.name)
            for row in rows:
                data = (
                    dict(row)
                    if isinstance(row, Mapping)
                    else row.model_dump(mode="json", exclude_unset=True)
                )
                output.write(json.dumps(data, ensure_ascii=False) + "\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
