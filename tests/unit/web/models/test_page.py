import pytest

from arena.web.models.page import FETCH_PAGE_MAX_TEXT_CHARS, FetchPageResponseModel
from tests.unit.web.web_builders import build_page


class TestFetchPageResponseModel:
    @pytest.mark.parametrize(
        ("text_length", "is_text_truncated"),
        [(FETCH_PAGE_MAX_TEXT_CHARS, False), (FETCH_PAGE_MAX_TEXT_CHARS + 1, True)],
    )
    def test_build_from_page_cuts_only_a_text_over_the_limit(
        self, text_length: int, is_text_truncated: bool
    ) -> None:
        page_model = build_page(text="x" * text_length)

        fetch_page_response = FetchPageResponseModel.build_from_page(page_model)

        assert len(fetch_page_response.text) == FETCH_PAGE_MAX_TEXT_CHARS
        assert fetch_page_response.is_text_truncated is is_text_truncated

    def test_build_from_page_keeps_the_source_and_its_metadata(self) -> None:
        page_model = build_page()

        fetch_page_response = FetchPageResponseModel.build_from_page(page_model)

        assert fetch_page_response.source_url == page_model.source_url
        assert fetch_page_response.title == page_model.title
        assert fetch_page_response.published_on == page_model.published_on
        assert fetch_page_response.text == page_model.text
