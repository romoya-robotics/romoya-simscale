from itertools import chain
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

SUITE = """
import pytest

@pytest.mark.parametrize("number", range(8))
def test_number(number):
    pass
"""


@pytest.fixture(autouse=True)
def suite(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    conftest = Path(__file__).with_name("conftest.py")
    pytester.makeconftest(conftest.read_text())
    pytester.makepyfile(SUITE)


def _collect(pytester: pytest.Pytester, *args: str) -> list[str]:
    result = pytester.runpytest("--collect-only", "-q", "-k", "not 3", *args)
    assert result.ret == pytest.ExitCode.OK
    return [line for line in result.outlines if "::" in line]


def test_groups_split_the_selected_tests(pytester: pytest.Pytester) -> None:
    groups = [
        _collect(pytester, f"--test-group={index}/3") for index in (1, 2, 3)
    ]
    assert [len(group) for group in groups] == [3, 2, 2]
    assert sorted(chain.from_iterable(groups)) == _collect(pytester)


@pytest.mark.parametrize("group", ["0/3", "4/3", "1/0", "-1/3", "1", "a/b"])
def test_invalid_group_is_rejected(
    pytester: pytest.Pytester, group: str
) -> None:
    result = pytester.runpytest(f"--test-group={group}")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines([f"*--test-group: '{group}' must be*"])
