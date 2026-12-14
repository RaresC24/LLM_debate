import asyncio
import io
from datetime import UTC, date, datetime
from typing import NoReturn

import trafilatura
from pypdf import PdfReader
from trafilatura.settings import Document

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.http import HttpResponseModel
from arena.web.models.page import PageContentType, PageModel

logger = get_logger(__name__)

PAGE_MAX_BYTES = 10_000_000
# Enough for a long report; reading every page of a book would stall the caller.
PAGE_PDF_MAX_PAGES = 200
PAGE_HTML_MEDIA_TYPES = frozenset({"text/html", "application/xhtml+xml"})
PAGE_PDF_MEDIA_TYPE = "application/pdf"
# Servers often send a PDF as a generic download; its first bytes still say PDF.
PAGE_PDF_SIGNATURE = b"%PDF-"


class PageExtractor:
    """
    Turns a downloaded HTML or PDF document into its main text, title and
    publication date. Extraction is CPU work, so it runs in a worker thread. Holds
    no state.
    """

    async def extract_page(
        self, source_url: str, http_response: HttpResponseModel
    ) -> PageModel:
        """
        Extract the readable part of a downloaded page.

        HTML loses its menus, ads and footers (trafilatura, which also finds the
        publication date); a PDF gives the text of its first PAGE_PDF_MAX_PAGES
        pages and its creation date.

        :param source_url: URL the page was asked for
        :param http_response: The page's answer
        :return: The page's text and metadata
        :raises AppException: PAGE_CONTENT_UNSUPPORTED when the page is neither HTML
            nor PDF, or larger than PAGE_MAX_BYTES; PAGE_TEXT_NOT_FOUND when no text
            can be read from it
        """
        content_type = self.find_content_type(source_url, http_response)
        if content_type is PageContentType.PDF:
            page = await asyncio.to_thread(
                self._extract_pdf_page_blocking, source_url, http_response.content
            )
        else:
            page = await asyncio.to_thread(
                self._extract_html_page_blocking, source_url, http_response.content
            )
        logger.debug("Extracted {} characters from {}", len(page.text), source_url)
        return page

    @staticmethod
    def find_content_type(
        source_url: str, http_response: HttpResponseModel
    ) -> PageContentType:
        """
        Tell whether a downloaded page holds HTML or a PDF that can be read.

        :param source_url: URL the page was asked for
        :param http_response: The page's answer
        :return: HTML or PDF, from the content type or a PDF's signature
        :raises AppException: PAGE_CONTENT_UNSUPPORTED when it holds neither, or is
            larger than PAGE_MAX_BYTES
        """
        media_type = (
            http_response.headers.get("content-type", "").split(";")[0].strip().lower()
        )
        is_size_supported = len(http_response.content) <= PAGE_MAX_BYTES
        if is_size_supported and (
            media_type == PAGE_PDF_MEDIA_TYPE
            or http_response.content.startswith(PAGE_PDF_SIGNATURE)
        ):
            return PageContentType.PDF
        if is_size_supported and media_type in PAGE_HTML_MEDIA_TYPES:
            return PageContentType.HTML
        logger.warning(
            "Refused {}: {} of {} bytes",
            source_url,
            media_type or "no content type",
            len(http_response.content),
        )
        raise AppException(
            AppErrorCode.PAGE_CONTENT_UNSUPPORTED, details=[{"url": source_url}]
        )

    @classmethod
    def _extract_html_page_blocking(cls, source_url: str, content: bytes) -> PageModel:
        """Extract an HTML page with trafilatura, blocking the calling thread."""
        document = trafilatura.bare_extraction(
            content, url=source_url, with_metadata=True, include_comments=False
        )
        text = document.text if isinstance(document, Document) else None
        if not isinstance(document, Document) or not text or not text.strip():
            cls._raise_text_not_found(source_url)
        return PageModel(
            source_url=source_url,
            title=document.title,
            text=text.strip(),
            published_on=cls._parse_published_on(source_url, document.date),
            content_type=PageContentType.HTML,
            fetched_at=datetime.now(UTC),
        )

    @classmethod
    def _extract_pdf_page_blocking(cls, source_url: str, content: bytes) -> PageModel:
        """Extract a PDF's text and metadata with pypdf, blocking the calling thread."""
        try:
            pdf_reader = PdfReader(io.BytesIO(content))
            text = "\n".join(
                pdf_page.extract_text()
                for pdf_page in pdf_reader.pages[:PAGE_PDF_MAX_PAGES]
            ).strip()
            pdf_metadata = pdf_reader.metadata
            title = pdf_metadata.title if pdf_metadata else None
            created_at = pdf_metadata.creation_date if pdf_metadata else None
        # pypdf raises many exception types on malformed files, not only its own.
        except Exception as error:
            logger.exception("Reading the PDF {} failed", source_url)
            raise AppException(
                AppErrorCode.PAGE_TEXT_NOT_FOUND, details=[{"url": source_url}]
            ) from error
        if not text:
            cls._raise_text_not_found(source_url)
        return PageModel(
            source_url=source_url,
            title=title,
            text=text,
            published_on=created_at.date() if created_at else None,
            content_type=PageContentType.PDF,
            fetched_at=datetime.now(UTC),
        )

    @staticmethod
    def _parse_published_on(source_url: str, date_text: str | None) -> date | None:
        """Read trafilatura's `YYYY-MM-DD` date; None when it found none."""
        if not date_text:
            return None
        try:
            return date.fromisoformat(date_text)
        except ValueError:
            logger.exception("Publication date of {} isn't a date", source_url)
            return None

    @staticmethod
    def _raise_text_not_found(source_url: str) -> NoReturn:
        """
        Raise for a page without readable text.

        :raises AppException: PAGE_TEXT_NOT_FOUND always
        """
        logger.warning("Found no readable text on {}", source_url)
        raise AppException(
            AppErrorCode.PAGE_TEXT_NOT_FOUND, details=[{"url": source_url}]
        )
