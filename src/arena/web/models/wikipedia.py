from pydantic import BaseModel, ConfigDict, Field


class WikipediaSearchHitModel(BaseModel):
    """One article of a MediaWiki search answer."""

    model_config = ConfigDict(frozen=True)

    title: str = Field(description="Title of the article")
    snippet: str = Field(
        default="", description="Text of the article that matches, as HTML"
    )


class WikipediaSearchQueryModel(BaseModel):
    """The `query` part of a MediaWiki search answer."""

    model_config = ConfigDict(frozen=True)

    search: list[WikipediaSearchHitModel] = Field(
        description="The matching articles, best first"
    )


class WikipediaSearchResponseModel(BaseModel):
    """A MediaWiki search answer (`action=query&list=search`); other fields ignored."""

    model_config = ConfigDict(frozen=True)

    query: WikipediaSearchQueryModel = Field(description="The search results")
