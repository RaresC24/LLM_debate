import pytest

from arena.web.helper.source_url_helper import SourceUrlHelper


class TestSourceUrlHelper:
    @pytest.mark.parametrize(
        ("source_url", "is_http_url"),
        [
            ("https://example.test/page", True),
            ("HTTP://example.test", True),
            ("ftp://example.test/file", False),
            ("javascript:alert(1)", False),
            ("https:///no-host", False),
            ("", False),
        ],
    )
    def test_is_http_url_accepts_only_http_urls_with_a_host(
        self, source_url: str, is_http_url: bool
    ) -> None:
        assert SourceUrlHelper.is_http_url(source_url) is is_http_url

    def test_build_dedupe_key_is_the_same_for_urls_of_one_page(self) -> None:
        dedupe_keys = {
            SourceUrlHelper.build_dedupe_key(source_url)
            for source_url in [
                "https://www.Example.test/news/article/?id=7&utm_source=feed#top",
                "http://example.test/news/article?id=7&fbclid=abc",
                "https://example.test/news/article?id=7",
            ]
        }

        assert dedupe_keys == {"example.test/news/article?id=7"}

    def test_build_dedupe_key_differs_for_different_pages(self) -> None:
        assert SourceUrlHelper.build_dedupe_key(
            "https://example.test/article?id=7"
        ) != SourceUrlHelper.build_dedupe_key("https://example.test/article?id=8")

    @pytest.mark.parametrize(
        ("source_url", "is_fact_check_url"),
        [
            ("https://www.politifact.com/factchecks/2024/claim/", True),
            ("https://subdomain.snopes.com/fact-check/x", True),
            ("https://www.reuters.com/fact-check/some-claim-2024/", True),
            ("https://www.reuters.com/business/energy/", False),
            ("https://notpolitifact.com/page", False),
            ("https://example.test/politifact.com", False),
            ("http://snopes.com./x", True),
            ("http://snopes\u3002com/x", True),
            ("https://www.reuters.com//fact-check/x", True),
            ("https://www.reuters.com/%66act-check/x", True),
            ("https://www.reuters.com/Fact-Check/x", True),
            ("https://www.reuters.com/x/../fact-check/y", True),
            ("http://[abc/", False),
        ],
    )
    def test_is_fact_check_url_matches_listed_sites_and_sections_in_any_spelling(
        self, source_url: str, is_fact_check_url: bool
    ) -> None:
        assert SourceUrlHelper.is_fact_check_url(source_url) is is_fact_check_url

    def test_build_dedupe_key_returns_an_unparsable_url_trimmed(self) -> None:
        assert SourceUrlHelper.build_dedupe_key(" https://a.test:port/x ") == (
            "https://a.test:port/x"
        )
