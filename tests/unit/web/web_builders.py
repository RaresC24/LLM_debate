import socket
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID

from arena.models.http import HttpResponseModel
from arena.models.motion import DebateSide, KeyPointModel, MotionKeyPointsModel
from arena.rag.models import Evidence
from arena.web.models.fact_check import FactCheckModel
from arena.web.models.page import PageContentType, PageModel
from arena.web.models.research import ResearchEvidenceModel
from arena.web.models.search import SearchProviderName, SearchResultModel

MOTION_ID = UUID("88c2a482-6ac8-51cc-b150-34caee401ab6")
PUBLIC_ADDRESS = "93.184.215.14"
ARTICLE_SENTENCE = (
    "France gets about seventy percent of its electricity from nuclear reactors, "
    "the highest share of any country. "
)


def build_address_infos(*addresses: str) -> list[tuple[Any, ...]]:
    return [
        (
            socket.AF_INET6 if ":" in address else socket.AF_INET,
            socket.SOCK_STREAM,
            socket.IPPROTO_TCP,
            "",
            (address, 443),
        )
        for address in addresses
    ]


def build_http_response(
    status_code: int = 200,
    content: bytes = b"",
    headers: dict[str, str] | None = None,
) -> HttpResponseModel:
    return HttpResponseModel(
        status_code=status_code,
        headers=headers or {},
        content=content,
        text=content.decode("utf-8", errors="replace"),
        json_body=None,
    )


def build_html_page(title: str = "Nuclear power in France") -> bytes:
    return (
        "<html><head>"
        f"<title>{title}</title>"
        '<meta property="article:published_time" content="2024-03-05">'
        "</head><body>"
        "<nav><a href='/'>Home</a> <a href='/news'>News menu</a></nav>"
        f"<article><h1>{title}</h1><p>{ARTICLE_SENTENCE * 4}</p></article>"
        "<footer>Copyright footer text</footer>"
        "</body></html>"
    ).encode()


def build_pdf(
    text: str, title: str = "Energy report", created_at: str = "D:20230102030405Z"
) -> bytes:
    """Build a one-page PDF that shows `text`, with a title and creation date."""
    page_stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    pdf_objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(page_stream), page_stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Title ({title}) /CreationDate ({created_at}) >>".encode(),
    ]
    pdf = b"%PDF-1.4\n"
    object_offsets = []
    for object_number, pdf_object in enumerate(pdf_objects, start=1):
        object_offsets.append(len(pdf))
        pdf += b"%d 0 obj\n%s\nendobj\n" % (object_number, pdf_object)
    xref_offset = len(pdf)
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(pdf_objects) + 1)
    for object_offset in object_offsets:
        pdf += b"%010d 00000 n \n" % object_offset
    pdf += b"trailer\n<< /Size %d /Root 1 0 R /Info 6 0 R >>\n" % (len(pdf_objects) + 1)
    pdf += b"startxref\n%d\n%%%%EOF\n" % xref_offset
    return pdf


def build_search_result(
    source_url: str,
    rank: int = 1,
    provider_name: SearchProviderName = SearchProviderName.DUCKDUCKGO,
    title: str = "Title",
    snippet: str = "Snippet",
) -> SearchResultModel:
    return SearchResultModel(
        title=title,
        source_url=source_url,
        snippet=snippet,
        provider_name=provider_name,
        rank=rank,
    )


def build_page(
    source_url: str = "https://news.test/nuclear",
    text: str = "Nuclear output rose in 2022.",
) -> PageModel:
    return PageModel(
        source_url=source_url,
        title="Nuclear power in France",
        text=text,
        published_on=date(2024, 3, 5),
        content_type=PageContentType.HTML,
        fetched_at=datetime(2026, 12, 13, 21, 0, tzinfo=UTC),
    )


def build_research_evidence(
    source_url: str = "https://news.test/nuclear",
) -> ResearchEvidenceModel:
    return ResearchEvidenceModel(
        motion_id=UUID("88c2a482-6ac8-51cc-b150-34caee401ab6"),
        debate_sides=[DebateSide.PRO],
        query="nuclear power emissions per kwh",
        provider_name=SearchProviderName.DUCKDUCKGO,
        source_url=source_url,
        title="Nuclear power in France",
        text="Nuclear output rose in 2022.",
        published_on=date(2024, 3, 5),
        fetched_at=datetime(2026, 12, 13, 21, 0, tzinfo=UTC),
    )


def build_fact_check(
    review_url: str = "https://www.politifact.com/factchecks/2024/claim/",
    claim_text: str = "Nuclear power causes more deaths than solar.",
    textual_rating: str = "False",
) -> FactCheckModel:
    return FactCheckModel(
        review_url=review_url,
        claim_text=claim_text,
        claimant="A blog",
        claim_date=date(2024, 1, 5),
        textual_rating=textual_rating,
        publisher_name="PolitiFact",
        review_date=date(2024, 1, 9),
        language_code="en",
    )


def build_key_point(
    key_point_id: str = "kp-1",
    key_point_text: str = "Nuclear power has a low death rate",
    debate_side: DebateSide = DebateSide.PRO,
) -> KeyPointModel:
    return KeyPointModel(
        key_point_id=key_point_id,
        key_point_text=key_point_text,
        debate_side=debate_side,
    )


def build_motion_key_points(
    key_points: list[KeyPointModel] | None = None,
    motion_text: str = "This house would ban nuclear power",
    motion_id: UUID = MOTION_ID,
) -> MotionKeyPointsModel:
    return MotionKeyPointsModel(
        motion_id=motion_id,
        motion_text=motion_text,
        key_points=[build_key_point()] if key_points is None else key_points,
    )


def build_evidence(
    url: str = "https://news.test/nuclear",
    text: str = "Nuclear output rose in 2022.",
) -> Evidence:
    return Evidence(
        url=url,
        text=text,
        point_id="point-1",
        document_id="document-1",
        chunk_index=0,
        start=0,
        end=len(text),
        score=0.9,
    )
