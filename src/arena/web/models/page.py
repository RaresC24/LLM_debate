from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class PageContentType(StrEnum):
    """The kinds of documents the app reads text from."""

    HTML = "html"
    PDF = "pdf"


class PageModel(BaseModel):
    """A web page's readable text, without menus, ads or footers, and its metadata."""

    model_config = ConfigDict(frozen=True)

    source_url: str = Field(description="URL the page was asked for")
    title: str | None = Field(description="Title of the page; None when it has none")
    text: str = Field(min_length=1, description="Main text of the page")
    published_on: date | None = Field(
        description="Publication date found in the page; None when it shows none"
    )
    content_type: PageContentType = Field(description="Kind of document")
    fetched_at: datetime = Field(description="When the page was downloaded (UTC)")
