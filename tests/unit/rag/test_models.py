from datetime import UTC, date, datetime

from arena.rag.models import Document
from tests.unit.web.web_builders import build_research_evidence


class TestDocument:
    def test_published_on_is_read_as_published_at(self) -> None:
        document = Document.model_validate(
            {"url": "https://a.test/page", "text": "Text", "published_on": "2024-03-05"}
        )

        assert document.published_at == datetime(2024, 3, 5, tzinfo=UTC)

    def test_null_title_is_read_as_an_empty_title(self) -> None:
        document = Document.model_validate(
            {"url": "https://a.test/page", "text": "Text", "title": None}
        )

        assert document.title == ""

    def test_research_evidence_line_validates_as_a_document(self) -> None:
        research_evidence_model = build_research_evidence(
            "https://news.test/nuclear"
        ).model_copy(update={"title": None, "published_on": date(2024, 3, 5)})

        document = Document.model_validate(
            research_evidence_model.model_dump(mode="json")
        )

        assert document.url == "https://news.test/nuclear"
        assert document.motion == str(research_evidence_model.motion_id)
        assert document.title == ""
        assert document.text == research_evidence_model.text
        assert document.published_at == datetime(2024, 3, 5, tzinfo=UTC)
