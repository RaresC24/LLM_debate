from pydantic import BaseModel, ConfigDict, Field


class TavilySearchResultModel(BaseModel):
    """One result of a Tavily search, as Tavily's API returns it."""

    model_config = ConfigDict(frozen=True)

    url: str = Field(description="URL of the page")
    title: str | None = Field(default=None, description="Title of the page")
    content: str | None = Field(
        default=None, description="Text of the page that matches the search"
    )


class TavilySearchAnswerModel(BaseModel):
    """
    The answer of the hosted Tavily MCP server's search tool: the Tavily API's
    response, as JSON text. Only the results are read.
    """

    model_config = ConfigDict(frozen=True)

    results: list[TavilySearchResultModel] = Field(
        description="The results, best first"
    )
