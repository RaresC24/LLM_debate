import pytest

LIVE = "live"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", f"{LIVE}: needs a running model server; run with -m {LIVE}"
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Live tests call a real model, so they run only when asked for with -m live."""
    if LIVE in (config.getoption("markexpr") or ""):
        return
    skip = pytest.mark.skip(reason=f"needs a model server: run with -m {LIVE}")
    for item in items:
        if LIVE in item.keywords:
            item.add_marker(skip)
