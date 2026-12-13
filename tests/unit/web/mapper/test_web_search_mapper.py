from arena.web.mapper.web_search_mapper import WebSearchMapper
from arena.web.models.search import SearchProviderName
from tests.unit.web.web_builders import build_search_result


class TestWebSearchMapper:
    def test_build_web_search_keeps_the_search_and_its_results(self) -> None:
        search_results = [
            build_search_result("https://a.test/1", rank=1),
            build_search_result("https://a.test/2", rank=2),
        ]

        web_search = WebSearchMapper().build_web_search(
            SearchProviderName.WIKIPEDIA, "nuclear energy", 5, search_results
        )

        assert web_search.provider_name == "wikipedia"
        assert web_search.query == "nuclear energy"
        assert web_search.result_count == 5
        assert web_search.search_results[0]["source_url"] == "https://a.test/1"

    def test_build_search_results_reads_back_what_was_cached(self) -> None:
        web_search_mapper = WebSearchMapper()
        search_results = [
            build_search_result("https://a.test/1", rank=1),
            build_search_result("https://a.test/2", rank=2),
        ]
        web_search = web_search_mapper.build_web_search(
            SearchProviderName.DUCKDUCKGO, "nuclear energy", 5, search_results
        )

        assert web_search_mapper.build_search_results(web_search) == search_results
