from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class SearchProviderName(StrEnum):
    """A search engine the app can ask."""

    DUCKDUCKGO = "duckduckgo"
    WIKIPEDIA = "wikipedia"


class SearchResultModel(BaseModel):
    """One page a search found, in the same shape whichever provider found it."""

    model_config = ConfigDict(frozen=True)

    title: str = Field(description="Title of the page")
    source_url: str = Field(description="URL of the page")
    snippet: str = Field(description="Short text of the page that matches the query")
    provider_name: SearchProviderName = Field(
        description="Search provider that found the page"
    )
    rank: int = Field(ge=1, description="Position in the results, 1 for the best")
