from __future__ import annotations

import functools
import logging
import re
import time
from collections.abc import Callable, Iterator
from typing import Any

import openai
import openai._types
import probe
import pytest
from openai._utils import _transform
from openai.types.responses import response_create_params

import openai_fast_transform
from openai_fast_transform import _transform as fast

_NAMES = ("_transform_recursive", "_async_transform_recursive")
# The first release of each verified range in fast._PROFILES. Newer releases must keep the
# last profile: a refusal means openai changed its transform (see the README, Maintenance).
# 3.74.0, between C and D, is refused.
_FIRST_RELEASES = (((1, 108, 1), "A"), ((3, 12, 0), "B"), ((3, 19, 0), "C"), ((3, 74, 1), "D"))


def _current() -> tuple[Any, Any]:
    return (vars(_transform)[_NAMES[0]], vars(_transform)[_NAMES[1]])


def _expected_profile() -> str:
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", openai.__version__)
    assert match is not None, openai.__version__
    version = tuple(int(part) for part in match.groups())
    profiles = [profile for first, profile in _FIRST_RELEASES if version >= first]
    if not profiles:
        pytest.fail(f"openai {openai.__version__} is older than the oldest verified release")
    return profiles[-1]


@pytest.fixture(name="stock")
def fixture_stock(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    stock = _current()
    # Registers both globals with monkeypatch, so teardown undoes install().
    for name, function in zip(_NAMES, stock, strict=True):
        monkeypatch.setattr(_transform, name, function)
    monkeypatch.setattr(fast, "_result", None)
    monkeypatch.setattr(fast, "_SCOPE_PREFIXES", ("openai.", probe.__name__))
    return stock


@pytest.fixture(name="differential")
def fixture_differential(stock: tuple[Any, Any]) -> Iterator[probe.Differential]:
    assert openai_fast_transform.install()
    differential = probe.Differential(stock, _current())
    yield differential
    differential.close()


def test_installs_expected_profile(
    stock: tuple[Any, Any], caplog: pytest.LogCaptureFixture
) -> None:
    # Importing the package must not have patched anything.
    assert all(function.__module__ == _transform.__name__ for function in stock)

    with caplog.at_level(logging.INFO, logger="openai_fast_transform"):
        installed = openai_fast_transform.install()

    messages = [record.getMessage() for record in caplog.records]
    assert installed, (
        f"openai {openai.__version__} was refused: {messages}. If it is a new release, "
        "verify it and add its fingerprint (see the README, Maintenance)."
    )
    assert _current() != stock
    assert [record.levelno for record in caplog.records] == [logging.INFO]
    assert f"(openai {openai.__version__}, profile {_expected_profile()})" in messages[0]


@pytest.mark.usefixtures("stock")
def test_install_is_idempotent(caplog: pytest.LogCaptureFixture) -> None:
    assert openai_fast_transform.install()
    patched = _current()

    with caplog.at_level(logging.DEBUG, logger="openai_fast_transform"):
        assert openai_fast_transform.install()

    assert _current() == patched
    assert not caplog.records


def _rewrapped(function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return function(*args, **kwargs)

    return wrapper


@pytest.mark.parametrize(
    ("target", "attribute", "value", "reason"),
    [
        pytest.param(
            fast,
            "_PROFILES",
            {},
            "unrecognised _transform.py fingerprint",
            id="unknown-fingerprint",
        ),
        pytest.param(
            fast,
            "_HELPERS",
            {"is_given": ("0" * 64,)},
            "unrecognised is_given fingerprint",
            id="unknown-helper",
        ),
        # The file on disk no longer matches the loaded code, as after reinstalling openai
        # into a running interpreter, or something wrapped the function before us.
        pytest.param(
            _transform,
            "_transform_recursive",
            _rewrapped(_transform._transform_recursive),  # pyright: ignore[reportPrivateUsage]
            "the loaded _transform_recursive does not match its source",
            id="loaded-code-differs",
        ),
    ],
)
@pytest.mark.usefixtures("stock")
def test_unverified_openai_keeps_stock(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    target: object,
    attribute: str,
    value: object,
    reason: str,
) -> None:
    monkeypatch.setattr(target, attribute, value)
    before = _current()

    with caplog.at_level(logging.INFO, logger="openai_fast_transform"):
        assert not openai_fast_transform.install()
        assert not openai_fast_transform.install()  # cached: not re-checked or re-logged

    assert _current() == before
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert f"openai {openai.__version__} is not verified" in record.getMessage()
    assert reason in record.getMessage()


@pytest.mark.parametrize(
    ("target", "attribute", "value", "reason"),
    [
        pytest.param(_transform, "__loader__", None, "no source for", id="no-source"),
        pytest.param(
            fast, "_HELPERS", {"absent": ("0" * 64,)}, "absent is missing", id="no-helper"
        ),
    ],
)
def test_main_reports_unverified(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    target: object,
    attribute: str,
    value: object,
    reason: str,
) -> None:
    monkeypatch.setattr(target, attribute, value)

    assert fast.main() == 1
    assert f"not verified: {reason}" in capsys.readouterr().out


def test_install_failure_keeps_stock(
    stock: tuple[Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def boom(transform_module: object) -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr(fast, "_check", boom)

    with caplog.at_level(logging.INFO, logger="openai_fast_transform"):
        assert not openai_fast_transform.install()

    assert _current() == stock
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert record.exc_info is not None


@pytest.mark.parametrize(
    ("name", "tp", "build"), probe.QUIRKS, ids=[case[0] for case in probe.QUIRKS]
)
def test_quirks_match_stock(
    differential: probe.Differential, name: str, tp: Any, build: probe.Build
) -> None:
    assert differential.check(name, tp, build) == []


@pytest.mark.parametrize(
    ("types_", "seeds"),
    [
        pytest.param(lambda: probe.SYNTHETIC, range(150), id="synthetic"),
        pytest.param(probe.sdk_typeddicts, range(2), id="openai-types"),
    ],
)
def test_fuzz_matches_stock(
    differential: probe.Differential,
    types_: Callable[[], Any],
    seeds: range,
) -> None:
    mismatches = [
        mismatch
        for case in probe.fuzz_cases(types_(), seeds)
        for mismatch in differential.check(*case)
    ]

    assert mismatches == [], "\n".join(mismatches[:5])


def test_no_order_sensitive_reordered_unions() -> None:
    # Carve-out 1 is only safe while openai's own param types have no such pair.
    assert probe.reordered_unions(probe.sdk_typeddicts()) == []


def _responses_request(items: int) -> dict[str, object]:
    omit, not_given = openai._types.omit, openai._types.NOT_GIVEN
    tool = {
        "type": "function",
        "name": "bash",
        "description": "Run a command.",
        "parameters": {
            "type": "object",
            "properties": {"cmd": {"type": "string"}},
            "required": ["cmd"],
        },
        "strict": False,
    }
    text = {"type": "input_text", "text": "x" * 200}
    input_items: list[object] = [
        {"type": "message", "role": "developer", "content": [text]},
        {"type": "message", "role": "user", "content": [text]},
    ]
    turn = 0
    while len(input_items) < items:
        turn += 1
        input_items += [
            {
                "type": "reasoning",
                "content": [],
                "summary": [],
                "encrypted_content": "e" * 6000,
                "id": f"rs_{turn}",
            },
            {
                "type": "function_call",
                "call_id": f"call_{turn}",
                "name": "bash",
                "arguments": '{"cmd": "ls"}',
                "id": f"fc_{turn}",
                "status": "completed",
            },
            {
                "type": "function_call_output",
                "call_id": f"call_{turn}",
                "output": "out",
            },
        ]
    return {
        "background": omit,
        "conversation": omit,
        "include": ["reasoning.encrypted_content"],
        "input": input_items,
        "instructions": omit,
        "max_output_tokens": omit,
        "metadata": omit,
        "model": "gpt-5",
        "parallel_tool_calls": omit,
        "previous_response_id": omit,
        "reasoning": {"effort": "high", "summary": "auto"},
        "store": False,
        "temperature": omit,
        "text": omit,
        "tool_choice": not_given,
        "tools": [tool, tool | {"name": "python"}],
        "top_p": omit,
        "user": omit,
    }


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_faster_than_stock(differential: probe.Differential, is_async: bool) -> None:
    params = response_create_params.ResponseCreateParamsNonStreaming

    def best_of(functions: tuple[Any, Any]) -> float:
        timings: list[float] = []
        for _ in range(5):
            body = _responses_request(300)
            differential.use(functions)
            start = time.perf_counter()
            if is_async:
                differential.runner.run(_transform.async_transform(body, params))
            else:
                _transform.transform(body, params)
            timings.append(time.perf_counter() - start)
        return min(timings)

    stock, patched = best_of(differential.stock), best_of(differential.patched)

    # About 30x from openai 3.74.1, whose own transform is some 25 times faster than before,
    # and hundreds of times before it. Without copiers it is 2x and 8x.
    minimum = 10 if _expected_profile() == "D" else 20
    assert stock / patched >= minimum, f"stock {stock * 1e3:.1f} ms, patched {patched * 1e3:.2f} ms"
