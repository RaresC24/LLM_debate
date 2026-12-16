from collections.abc import Iterator
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from typing import TypeVar
from urllib.parse import urljoin, urlsplit

from pydantic import BaseModel

from arena.helper.http_client import HttpClient
from arena.models.http import HttpMethod

from .models import Document

_Model = TypeVar("_Model", bound=BaseModel)
REDIRECTS = (301, 302, 303, 307, 308)
MAX_REDIRECTS = 5
HIDDEN_TAGS = {"script", "style", "noscript", "nav", "footer", "svg", "template"}


def read_jsonl(path: Path, model: type[_Model]) -> Iterator[_Model]:
    """Yield validated objects from a JSON Lines file.

    Args:
        path: Path to the UTF-8 input file.
        model: Pydantic class used to parse nonblank rows.

    Returns:
        An iterator of model instances. Malformed rows report their file and line.
    """
    # Accept a UTF-8 BOM so files written by common editors still parse.
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield model.model_validate_json(line)
                except ValueError as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error


class _PageText(HTMLParser):
    def __init__(self) -> None:
        """Initialize state for basic HTML title and body extraction."""
        # Track hidden elements separately from the visible body and page title.
        super().__init__()
        self._hidden: list[str] = []
        self._title = False
        self.title: list[str] = []
        self.body: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Update parser state when an HTML element opens.

        Args:
            tag: Lowercase tag name supplied by HTMLParser.
            attrs: Name and value pairs for the parser callback; unused here.
        """
        # Insert spaces at selected block boundaries to keep neighboring words separate.
        if tag in HIDDEN_TAGS:
            self._hidden.append(tag)
        if tag == "title":
            self._title = True
        if tag in {"p", "br", "li", "h1", "h2", "h3", "div", "section", "article"}:
            self.body.append(" ")

    def handle_endtag(self, tag: str) -> None:
        """Update parser state when an HTML element closes.

        Args:
            tag: Lowercase tag name supplied by HTMLParser.
        """
        # Pop only the current hidden element so nested hidden regions stay suppressed.
        if self._hidden and tag == self._hidden[-1]:
            self._hidden.pop()
        if tag == "title":
            self._title = False

    def handle_data(self, data: str) -> None:
        """Collect title text or visible body text from an HTML parser callback.

        Args:
            data: One text fragment supplied by HTMLParser.
        """
        # Route title text separately and ignore ordinary body text inside hidden tags.
        if self._title:
            self.title.append(data)
        elif not self._hidden:
            self.body.append(data)


def text_document(text: str, metadata: dict[str, str]) -> Document:
    """Build a document from plain text with optional source metadata.

    Args:
        text: Source text to index.
        metadata: Supplied source fields, including an optional URL.

    Returns:
        A validated Document with a content-derived URN when URL is omitted.
    """
    # A stable fallback identifies text that came without a web or file URL.
    fallback = "urn:arena:text:" + sha256(text.encode()).hexdigest()
    return Document.model_validate({"url": fallback, "text": text, **metadata})


async def fetch_document(
    http_client: HttpClient, url: str, metadata: dict[str, str]
) -> Document:
    """Fetch HTML or plain text and build a citable document.

    Args:
        http_client: Shared asynchronous HTTP client.
        url: Initial operator-supplied HTTP or HTTPS source URL.
        metadata: Source field overrides to apply after extraction.

    Returns:
        A validated Document using the final URL unless overridden.
    """
    # Validate every redirect target before issuing the next request.
    for _ in range(MAX_REDIRECTS + 1):
        target = urlsplit(url)
        if (
            target.scheme not in {"https", "http"}
            or not target.hostname
            or target.username is not None
            or target.password is not None
        ):
            raise ValueError("Ingestion URL must be an HTTP(S) URL without credentials")
        response = await http_client.send_request(
            HttpMethod.GET, url, accepted_status_codes=REDIRECTS
        )
        if response.status_code not in REDIRECTS:
            break
        location = response.headers.get("location")
        if not location:
            raise ValueError("Source redirect did not supply a location")
        url = urljoin(url, location)
    else:
        raise ValueError("Source exceeded the HTTP redirect limit")

    content_type = response.headers.get("content-type", "").casefold()
    if "html" in content_type:
        page = _PageText()
        page.feed(response.text)
        page.close()
        text, title = "".join(page.body), "".join(page.title).strip()
    elif content_type.startswith("text/"):
        text, title = response.text, ""
    else:
        raise ValueError(
            "URL ingestion expects an HTML or text response from the source"
        )
    return Document.model_validate(
        {"url": url, "text": text, "title": title, **metadata}
    )
