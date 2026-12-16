from datetime import date
from unittest.mock import patch

import pytest
from trafilatura.settings import Document

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.helper.page_extractor import PageExtractor
from arena.web.models.page import PageContentType
from tests.unit.web.web_builders import (
    ARTICLE_SENTENCE,
    build_html_page,
    build_http_response,
    build_pdf,
)

PAGE_MAX_BYTES_PATH = "arena.web.helper.page_extractor.PAGE_MAX_BYTES"
PDF_READER_PATH = "arena.web.helper.page_extractor.PdfReader"
BARE_EXTRACTION_PATH = "arena.web.helper.page_extractor.trafilatura.bare_extraction"
SOURCE_URL = "https://news.test/nuclear"
HTML_HEADERS = {"content-type": "text/html; charset=utf-8"}
PDF_HEADERS = {"content-type": "application/pdf"}


class TestPageExtractor:
    @pytest.mark.asyncio
    async def test_extract_page_returns_the_main_text_of_an_html_page(self) -> None:
        http_response = build_http_response(
            content=build_html_page(), headers=HTML_HEADERS
        )

        page = await PageExtractor().extract_page(SOURCE_URL, http_response)

        assert ARTICLE_SENTENCE.strip() in page.text
        assert "News menu" not in page.text
        assert "Copyright footer" not in page.text
        assert page.title == "Nuclear power in France"
        assert page.published_on == date(2024, 3, 5)
        assert page.content_type is PageContentType.HTML
        assert page.source_url == SOURCE_URL

    @pytest.mark.asyncio
    async def test_extract_page_reads_the_text_and_metadata_of_a_pdf(self) -> None:
        http_response = build_http_response(
            content=build_pdf("Nuclear output rose in 2022"), headers=PDF_HEADERS
        )

        page = await PageExtractor().extract_page(SOURCE_URL, http_response)

        assert page.text == "Nuclear output rose in 2022"
        assert page.title == "Energy report"
        assert page.published_on == date(2023, 1, 2)
        assert page.content_type is PageContentType.PDF

    @pytest.mark.asyncio
    async def test_extract_page_reads_a_pdf_sent_as_a_generic_download(self) -> None:
        http_response = build_http_response(
            content=build_pdf("Grid data"),
            headers={"content-type": "application/octet-stream"},
        )

        page = await PageExtractor().extract_page(SOURCE_URL, http_response)

        assert page.content_type is PageContentType.PDF

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content_type", ["image/png", ""])
    async def test_extract_page_raises_when_the_page_is_neither_html_nor_pdf(
        self, content_type: str
    ) -> None:
        http_response = build_http_response(
            content=b"\x89PNG", headers={"content-type": content_type}
        )

        with pytest.raises(AppException) as error:
            await PageExtractor().extract_page(SOURCE_URL, http_response)

        assert error.value.error_code is AppErrorCode.PAGE_CONTENT_UNSUPPORTED
        assert error.value.details == [{"url": SOURCE_URL}]

    @pytest.mark.asyncio
    async def test_extract_page_raises_when_the_page_is_too_large(self) -> None:
        http_response = build_http_response(
            content=build_html_page(), headers=HTML_HEADERS
        )

        with (
            patch(PAGE_MAX_BYTES_PATH, 100),
            pytest.raises(AppException) as error,
        ):
            await PageExtractor().extract_page(SOURCE_URL, http_response)

        assert error.value.error_code is AppErrorCode.PAGE_CONTENT_UNSUPPORTED

    @pytest.mark.asyncio
    async def test_extract_page_raises_when_an_html_page_has_no_text(self) -> None:
        http_response = build_http_response(
            content=b"<html><body>  </body></html>", headers=HTML_HEADERS
        )

        with pytest.raises(AppException) as error:
            await PageExtractor().extract_page(SOURCE_URL, http_response)

        assert error.value.error_code is AppErrorCode.PAGE_TEXT_NOT_FOUND

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "pdf_content", [build_pdf(""), b"%PDF-1.4\nnot really a pdf"]
    )
    async def test_extract_page_raises_when_a_pdf_has_no_readable_text(
        self, pdf_content: bytes
    ) -> None:
        http_response = build_http_response(content=pdf_content, headers=PDF_HEADERS)

        with pytest.raises(AppException) as error:
            await PageExtractor().extract_page(SOURCE_URL, http_response)

        assert error.value.error_code is AppErrorCode.PAGE_TEXT_NOT_FOUND

    @pytest.mark.asyncio
    async def test_extract_page_raises_when_the_pdf_reader_fails(self) -> None:
        http_response = build_http_response(content=build_pdf("x"), headers=PDF_HEADERS)

        with (
            patch(PDF_READER_PATH, side_effect=KeyError("/Root")),
            pytest.raises(AppException) as error,
        ):
            await PageExtractor().extract_page(SOURCE_URL, http_response)

        assert error.value.error_code is AppErrorCode.PAGE_TEXT_NOT_FOUND

    @pytest.mark.asyncio
    async def test_extract_page_leaves_out_a_publication_date_it_cannot_read(
        self,
    ) -> None:
        document = Document()
        document.text = "Some article text"
        document.date = "2024-13-45"
        http_response = build_http_response(
            content=build_html_page(), headers=HTML_HEADERS
        )

        with patch(BARE_EXTRACTION_PATH, return_value=document):
            page = await PageExtractor().extract_page(SOURCE_URL, http_response)

        assert page.published_on is None
        assert page.text == "Some article text"

    @pytest.mark.parametrize(
        ("content", "headers", "content_type"),
        [
            (b"<html></html>", HTML_HEADERS, PageContentType.HTML),
            (
                b"%PDF-1.7",
                {"content-type": "application/octet-stream"},
                PageContentType.PDF,
            ),
        ],
    )
    def test_find_content_type_tells_html_from_a_pdf(
        self, content: bytes, headers: dict[str, str], content_type: PageContentType
    ) -> None:
        http_response = build_http_response(content=content, headers=headers)

        assert (
            PageExtractor().find_content_type(SOURCE_URL, http_response) is content_type
        )
