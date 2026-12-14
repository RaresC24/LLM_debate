from arena.helper.request_context import RequestContext


class TestRequestContext:
    def test_get_trace_id_returns_none_outside_a_command(self) -> None:
        assert RequestContext.get_trace_id() is None

    def test_reset_trace_id_restores_the_previous_value(self) -> None:
        outer_token = RequestContext.set_trace_id("outer")
        inner_token = RequestContext.set_trace_id("inner")

        assert RequestContext.get_trace_id() == "inner"
        RequestContext.reset_trace_id(inner_token)
        assert RequestContext.get_trace_id() == "outer"
        RequestContext.reset_trace_id(outer_token)
        assert RequestContext.get_trace_id() is None
