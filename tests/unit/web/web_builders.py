import socket
from typing import Any

from arena.models.http import HttpResponseModel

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
