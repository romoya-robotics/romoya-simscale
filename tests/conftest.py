"""Pytest option that splits the suite into groups to run in parallel."""

import re
from argparse import ArgumentTypeError

import pytest


def _parse_group(value: str) -> slice:
    match = re.fullmatch(r"([0-9]+)/([0-9]+)", value)
    if match and 1 <= int(match[1]) <= int(match[2]):
        return slice(int(match[1]) - 1, None, int(match[2]))
    raise ArgumentTypeError(
        f"{value!r} must be INDEX/COUNT with 1 <= INDEX <= COUNT"
    )


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the option that selects one group."""
    parser.addoption(
        "--test-group",
        type=_parse_group,
        metavar="INDEX/COUNT",
        help="run every COUNT-th selected test, starting at INDEX",
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Keep the chosen group after -k and -m have selected tests."""
    group: slice | None = config.getoption("test_group")
    if group is None:
        return
    chosen = items[group]
    del items[group]
    config.hook.pytest_deselected(items=items.copy())
    items[:] = chosen
