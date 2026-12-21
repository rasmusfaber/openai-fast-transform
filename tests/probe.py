"""Differential probe: runs openai's transform with stock and patched globals on equal inputs."""

# The SDK's own types use typing.List/Dict/Union/Optional, so the probe does too.
# pyright: reportDeprecated=false

from __future__ import annotations

import asyncio
import collections.abc
import datetime
import enum
import importlib
import io
import os
import pathlib
import pkgutil
import random
import re
import threading
import types
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import IO, Any, ClassVar, Dict, List, Literal, Optional, Union, override

import openai._types
import openai._utils._transform as _transform
import pydantic
import typing_extensions
from typing_extensions import Annotated, NotRequired, ReadOnly, Required, TypedDict

PropertyInfo = _transform.PropertyInfo
Build = Callable[[], object]
Case = tuple[str, Any, Build]

_events: list[tuple[object, ...]] = []


def record(*event: object) -> None:
    _events.append(event)


def counted(label: str, items: Iterable[object]) -> Iterator[object]:
    for index, item in enumerate(items):
        record("yield", label, index)
        yield item
    record("exhausted", label)


class _Recorded(pydantic.BaseModel):
    keep: int = 1
    secret: int = 2

    @pydantic.model_serializer(mode="wrap")
    def _record_dump(
        self,
        handler: pydantic.SerializerFunctionWrapHandler,
        info: pydantic.SerializationInfo,
    ) -> Any:
        record("dump", type(self).__name__, info.mode, info.exclude_unset, info.exclude)
        return handler(self)


class Model(_Recorded):
    __api_exclude__: ClassVar[set[str]] = {"secret"}


# openai >= 3.42 computes __api_exclude__ per instance; stock reads it on every dump.
class PropertyModel(_Recorded):
    @property
    def __api_exclude__(self) -> set[str]:
        record("__api_exclude__")
        return {"secret"}


class AliasModel(pydantic.BaseModel):
    some_field: int = pydantic.Field(default=1, alias="someField")


# openai >= 3.74.1 dumps its own models by alias, and dumps any model before the union and
# list branches see it: under Union[Model, Sub], Sub no longer renames the dumped "inner".
class ApiModel(openai.BaseModel):
    inner: str = "x"
    schema_: int = pydantic.Field(default=1, alias="schema")


class Color(enum.StrEnum):
    RED = "red"
    CARD_ID = "card_id"
    PLAIN = "plain"


class Level(enum.IntEnum):
    ONE = 1


class CountingIO(io.BytesIO):
    @override
    def read(self, size: int | None = -1, /) -> bytes:
        record("read", "bytes")
        return super().read(size)


# File inputs only openai >= 3.67 reads: any object with a read() (in a worker thread when
# async) and any os.PathLike. Older releases return the Reader and raise for the FsPath.
class Reader:
    def read(self) -> bytes:
        record("read", threading.current_thread() is threading.main_thread())
        return b"reader"


class FsPath:
    def __fspath__(self) -> str:
        return str(DATA_FILE)


# Classes that cannot be hashed. Stock hashes a value's class only in its ABC checks
# (is_mapping, is_iterable, is_sequence), so it returns these where it makes none.
class UnhashableMeta(type):
    @override
    def __eq__(cls, other: object) -> bool:
        return cls is other


class Unhashable(metaclass=UnhashableMeta):
    pass


class UnhashableStr(str, metaclass=UnhashableMeta):
    pass


# A format: stock compares it with == and raises.
class RaisingEq:
    @override
    def __eq__(self, other: object) -> bool:
        raise ValueError("__eq__ called")

    @override
    def __hash__(self) -> int:
        return id(self)


DATA_FILE = pathlib.Path(__file__)
ISO = PropertyInfo(format="iso8601")
WHEN = datetime.datetime(2026, 1, 2, 3, 4, 5)
DAY = datetime.date(2026, 1, 2)


class Sub(TypedDict, total=False):
    inner: Annotated[str, PropertyInfo(alias="INNER")]
    when: Annotated[datetime.datetime, ISO]
    plain: str


class PlainSub(TypedDict, total=False):
    a: str
    b: List[str]


class Fields(TypedDict, total=False):
    card_id: Required[Annotated[str, PropertyInfo(alias="cardID")]]
    empty: Annotated[int, PropertyInfo(alias="")]
    not_required: NotRequired[Annotated[str, PropertyInfo(alias="NR")]]
    not_required_sub: NotRequired[Sub]
    read_only: ReadOnly[Sub]
    sub: Sub
    plain: PlainSub
    subs: List[Sub]
    iterable: Iterable[Sub]
    sequence: Sequence[Sub]
    mapping: Mapping[str, Sub]
    dct: Dict[str, Sub]
    bare_dict: dict  # pyright: ignore[reportMissingTypeArgument]
    bare_Dict: Dict  # pyright: ignore[reportMissingTypeArgument]
    bare_list: list  # pyright: ignore[reportMissingTypeArgument]
    bare_List: List  # pyright: ignore[reportMissingTypeArgument]
    bare_iterable: Iterable  # pyright: ignore[reportMissingTypeArgument]
    bare_sequence: Sequence  # pyright: ignore[reportMissingTypeArgument]
    ints: List[int]
    floats: Iterable[float]
    bools: List[bool]
    anything: object
    any_value: Any
    model: Model
    literal: Literal["a", "b"]
    alias_of_sub: SubAlias


SubAlias = typing_extensions.TypeAliasType("SubAlias", Sub)


class Formats(TypedDict, total=False):
    iso: Annotated[datetime.datetime, ISO]
    day: Annotated[datetime.date, PropertyInfo(format="custom", format_template="%Y/%m/%d")]
    no_template: Annotated[datetime.datetime, PropertyInfo(format="custom")]
    b64: Annotated[Union[str, IO[bytes], os.PathLike[str]], PropertyInfo(format="base64")]
    iso_list: Annotated[List[datetime.datetime], ISO]
    iso_nested: Annotated[List[List[datetime.datetime]], ISO]
    iso_union: Annotated[Union[datetime.datetime, List[datetime.datetime]], ISO]
    list_of_iso: List[Annotated[datetime.datetime, ISO]]
    optional_iso: Optional[Annotated[datetime.datetime, ISO]]
    union_iso: Union[Annotated[datetime.datetime, ISO], str]
    iso_dict: Annotated[Dict[str, datetime.datetime], ISO]
    dict_of_iso: Dict[str, Annotated[datetime.datetime, ISO]]
    dict_of_b64: Dict[str, Annotated[object, PropertyInfo(format="base64")]]
    unknown: Annotated[str, PropertyInfo(format="unknown")]  # pyright: ignore[reportArgumentType]
    odd: Annotated[str, PropertyInfo(format=RaisingEq())]  # pyright: ignore[reportArgumentType]
    plain_iso: Annotated[str, ISO]


class UA(TypedDict, total=False):
    x: Annotated[int, PropertyInfo(alias="X")]


class UB(TypedDict, total=False):
    X: Annotated[int, PropertyInfo(alias="Y")]


class Unions(TypedDict, total=False):
    chain: Union[UA, UB]
    td_or_model: Union[Sub, Model]
    model_or_td: Union[Model, Sub]
    iterables: Union[Iterable[List[str]], Iterable[UA]]
    plain_or_dict: Union[PlainSub, Dict[str, List[str]]]
    dict_or_plain: Union[Dict[str, List[str]], PlainSub]
    nested: Union[Sub, Union[List[Sub], Dict[str, Sub]], None]
    materialised: Union[Iterable[object], List[List[str]]]
    bare: Union[dict, str]  # pyright: ignore[reportMissingTypeArgument]
    optional_bare: Optional[list]  # pyright: ignore[reportMissingTypeArgument]
    plain_union: Union[PlainSub, List[PlainSub], str]


class Node(TypedDict, total=False):
    name: Annotated[str, PropertyInfo(alias="NAME")]
    children: List[Node]
    either: Union[Node, List[Node], None]


class PlainNode(TypedDict, total=False):
    name: str
    kids: Iterable[PlainNode]


class Broken(TypedDict, total=False):
    ok: str
    bad: Undefined  # noqa: F821  # pyright: ignore[reportUndefinedVariable]


class HasBroken(TypedDict, total=False):
    fine: str
    broken: Broken


SYNTHETIC: tuple[Any, ...] = (Fields, Formats, Unions, Node, PlainNode, HasBroken)


def _opaque() -> object:
    looped: list[object] = []
    looped.append(looped)
    deep: object = "leaf"
    for _ in range(3000):
        deep = [deep]
    return {"cycle": looped, "deep": deep, "dict": {"cycle": looped}}


QUIRKS: list[Case] = [
    # Stock never iterates a str at an Iterable or Sequence position; fuzz data rarely puts
    # one where a node without a copier sees it.
    ("str-under-iterable", Fields, lambda: {"iterable": "abc", "sequence": Color.RED}),
    # Copiers must not walk opaque values (Dict[str, object] values, undeclared keys):
    # stock returns them by reference, cycles and deep nesting included.
    ("opaque-dict-values", Dict[str, object], _opaque),
    ("opaque-unannotated", PlainSub, _opaque),
    ("b64-reader", Formats, lambda: {"b64": Reader(), "dict_of_b64": {"k": Reader()}}),
    ("b64-pathlike", Formats, lambda: {"b64": FsPath()}),
    ("unhashable-class", PlainSub, lambda: {"a": UnhashableStr("s"), "x": [Unhashable()]}),
    # Under List[str] stock only asks whether the value is a list.
    ("unhashable-class-under-list", PlainSub, lambda: {"b": Unhashable()}),
    ("unhashable-class-in-list", PlainSub, lambda: {"b": [Unhashable(), UnhashableStr("s")]}),
    ("openai-model-alias", Fields, lambda: {"plain": ApiModel(schema=5)}),
    ("model-under-aliased-union", Unions, lambda: {"model_or_td": ApiModel(inner="v")}),
    # openai >= 3.74.1 resolves every variant's hints before the second variant runs, so
    # Broken raises before PlainNode consumes the generator.
    (
        "broken-union-variant",
        Union[PlainSub, PlainNode, Broken],
        lambda: {"a": "s", "kids": counted("kids", [{"name": "n"}]), "bad": 1},
    ),
]

_ADDRESS = re.compile(r"0x[0-9a-fA-F]+")
_MAX_DEPTH = 200


def _owned(data: object) -> set[int]:
    """ids of the caller's containers reachable from ``data``."""
    owned: set[int] = set()
    stack: list[tuple[object, int]] = [(data, 0)]
    while stack:
        value, depth = stack.pop()
        cls = type(value)
        if id(value) in owned or depth > _MAX_DEPTH:
            continue
        if issubclass(cls, (dict, types.MappingProxyType)):
            owned.add(id(value))
            values = typing.cast("Mapping[object, object]", value).values()
            stack.extend((item, depth + 1) for item in values)
        elif cls in (list, tuple):
            owned.add(id(value))
            items = typing.cast("Iterable[object]", value)
            stack.extend((item, depth + 1) for item in items)
    return owned


def _leaf(value: object) -> object:
    cls = type(value)
    if cls.__eq__ is object.__eq__:
        return (cls,)
    return (cls, value)


def describe(value: object, owned: set[int], path: frozenset[int]) -> object:
    """Classes, key order, key objects, leaves and caller ownership of a result."""
    if id(value) in path:
        return "<cycle>"
    cls = type(value)
    if len(path) > _MAX_DEPTH:
        return (cls, id(value) in owned)
    inner = path | {id(value)}
    if issubclass(cls, (dict, types.MappingProxyType)):
        items = typing.cast("Mapping[object, object]", value).items()
        return (
            type(value),
            id(value) in owned,
            [(_leaf(key), describe(item, owned, inner)) for key, item in items],
        )
    if cls in (list, tuple):
        elements = typing.cast("Iterable[object]", value)
        return (
            cls,
            id(value) in owned,
            [describe(item, owned, inner) for item in elements],
        )
    return _leaf(value)


class Differential:
    """Runs a transform with stock and with patched globals and compares the outcomes."""

    def __init__(self, stock: tuple[Any, Any], patched: tuple[Any, Any]) -> None:
        self.stock: tuple[Any, Any] = stock
        self.patched: tuple[Any, Any] = patched
        self.runner: asyncio.Runner = asyncio.Runner()

    def close(self) -> None:
        self.runner.close()

    def use(self, functions: tuple[Any, Any]) -> None:
        _transform.__dict__.update(
            _transform_recursive=functions[0], _async_transform_recursive=functions[1]
        )

    def outcome(self, functions: tuple[Any, Any], tp: Any, build: Build, is_async: bool) -> object:
        global _events
        events: list[tuple[object, ...]] = []
        _events = events
        data = build()
        owned = _owned(data)
        read_bytes = pathlib.Path.read_bytes

        def recording_read_bytes(path: pathlib.Path) -> bytes:
            # Stock's async transform reads a Path field in a worker thread. Only the data's
            # file counts: a lazy import (anyio.Path's, through pytest's assertion rewriting
            # of plugin packages) reads its source with Path.read_bytes on whichever side
            # runs first.
            if path == DATA_FILE:
                record("read_bytes", threading.current_thread() is threading.main_thread())
            return read_bytes(path)

        self.use(functions)
        setattr(pathlib.Path, "read_bytes", recording_read_bytes)
        try:
            if is_async:
                result = self.runner.run(_transform.async_transform(data, tp))
            else:
                result = _transform.transform(data, tp)
        except Exception as error:  # noqa: BLE001 - compared with stock's
            return ("raised", type(error), _ADDRESS.sub("0x?", str(error)), events)
        finally:
            setattr(pathlib.Path, "read_bytes", read_bytes)
            self.use(self.patched)
        return ("returned", describe(result, owned, frozenset()), events)

    def check(self, name: str, tp: Any, build: Build) -> list[str]:
        """Mismatches between stock and patched, sync and async."""
        mismatches: list[str] = []
        for is_async in (False, True):
            stock = self.outcome(self.stock, tp, build, is_async)
            patched = self.outcome(self.patched, tp, build, is_async)
            if stock != patched:
                mode = "async" if is_async else "sync"
                mismatches.append(
                    f"{name} ({mode}):\n  stock   {stock!r:.2000}\n  patched {patched!r:.2000}"
                )
        return mismatches


_SCALARS = ("", "s", 0, 7, 1.5, True, False, None)


def _junk(rng: random.Random, depth: int) -> object:
    makers: list[Callable[[], object]] = [
        lambda: rng.choice(_SCALARS),
        lambda: b"ab",
        lambda: ("t", 1),
        lambda: counted("junk", ["a", 1]),
        lambda: Model(keep=rng.randint(0, 9)),
        PropertyModel,
        AliasModel,
        lambda: ApiModel(inner="v", schema=5),
        lambda: types.MappingProxyType({"k": "v"}),
        lambda: Color.RED,
        lambda: Level.ONE,
        lambda: WHEN,
        lambda: DAY,
        lambda: openai._types.omit,
        lambda: openai._types.NOT_GIVEN,
        lambda: CountingIO(b"io"),
        lambda: DATA_FILE,
        Reader,
        FsPath,
        lambda: {"x": [1, {"y": "z"}]} if depth < 4 else {},
        lambda: [{"y": 2}, "s"] if depth < 4 else [],
        lambda: {Color.RED: "r", 1: "one"},
    ]
    return rng.choice(makers)()


def _origin(tp: Any) -> Any:
    return typing_extensions.get_origin(tp)


def generate(tp: Any, rng: random.Random, depth: int = 0) -> object:
    """Data shaped by ``tp`` with junk mixed in; deterministic for a given rng state."""
    if rng.random() < 0.06:
        return _junk(rng, depth)
    origin, args = _origin(tp), typing_extensions.get_args(tp)
    if origin in (Annotated, Required, NotRequired, ReadOnly):
        return generate(args[0], rng, depth)
    if typing_extensions.is_typeddict(tp):
        try:
            hints = _transform.get_type_hints(tp, include_extras=True)
        except Exception:  # noqa: BLE001 - unresolvable hints: any mapping will do
            hints = {"bad": str}
        data: dict[Any, object] = {}
        for key, hint in hints.items():
            roll = rng.random()
            if roll < 0.08:
                data[key] = rng.choice((openai._types.omit, openai._types.NOT_GIVEN))
            elif roll < (0.75 if depth < 4 else 0.15):
                data[key] = generate(hint, rng, depth + 1)
        if rng.random() < 0.1:
            data["unknown"] = _junk(rng, depth + 1)
        if rng.random() < 0.04:
            return types.MappingProxyType(data)
        return data
    if origin in (Union, types.UnionType):
        value = generate(rng.choice(args), rng, depth)
        typeddicts = [arg for arg in args if typing_extensions.is_typeddict(arg)]
        if issubclass(type(value), dict) and typeddicts and rng.random() < 0.2:
            other = rng.choice(typeddicts)  # a key from another arm
            hints = _transform.get_type_hints(other, include_extras=True)
            if hints:
                key = rng.choice(sorted(hints))
                typing.cast("dict[str, object]", value)[key] = generate(hints[key], rng, depth + 1)
        return value
    if origin is Literal:
        return rng.choice(args)
    if origin in (list, collections.abc.Sequence, collections.abc.Iterable) or tp in (
        list,
        Sequence,
        Iterable,
    ):
        elem = args[0] if args else object
        items = [
            generate(elem, rng, depth + 1) for _ in range(rng.randint(0, 3 if depth < 4 else 1))
        ]
        roll = rng.random()
        if origin is collections.abc.Iterable and roll < 0.15:
            return counted("gen", items)
        if roll < 0.25:
            return tuple(items)
        return items
    if origin in (dict, collections.abc.Mapping) or tp is dict:
        value_type = args[1] if len(args) > 1 else object
        items = {f"k{i}": generate(value_type, rng, depth + 1) for i in range(rng.randint(0, 2))}
        return types.MappingProxyType(items) if rng.random() < 0.05 else items
    if tp is str:
        return rng.choice(("", "s", "card_id"))
    if tp in (int, float, bool):
        return rng.choice((0, 3, 1.5, True))
    if tp is type(None):
        return None
    if tp in (datetime.datetime, datetime.date):
        return rng.choice((WHEN, DAY, "2026-01-01"))
    if isinstance(tp, type) and issubclass(tp, pydantic.BaseModel):
        return Model()
    return _junk(rng, depth)


def fuzz_cases(types_: Iterable[Any], seeds: Iterable[int]) -> Iterator[Case]:
    for tp in types_:
        for seed in seeds:
            # Two builds from the same seed give equal data with fresh one-shot iterators.
            yield (
                f"{getattr(tp, '__qualname__', tp)}#{seed}",
                tp,
                lambda tp=tp, seed=seed: generate(tp, random.Random(seed)),
            )


def sdk_typeddicts() -> list[Any]:
    """Every TypedDict defined in openai.types of the installed openai."""
    import openai.types

    found: dict[str, Any] = {}
    for module_info in pkgutil.walk_packages(openai.types.__path__, "openai.types."):
        module = importlib.import_module(module_info.name)
        for value in vars(module).values():
            if typing_extensions.is_typeddict(value) and value.__module__ == module_info.name:
                found[f"{value.__module__}.{value.__qualname__}"] = value
    return [found[name] for name in sorted(found)]


def reordered_unions(typeddicts: Iterable[Any]) -> list[str]:
    """Order-sensitive unions reachable from ``typeddicts`` that equal a reordering of each other."""
    ns = vars(_transform)
    orders: dict[Any, set[tuple[Any, ...]]] = {}
    seen: set[int] = set()
    stack: list[Any] = list(typeddicts)
    while stack:
        tp = stack.pop()
        if id(tp) in seen:
            continue
        seen.add(id(tp))
        if typing_extensions.is_typeddict(tp):
            try:
                stack.extend(_transform.get_type_hints(tp, include_extras=True).values())
            except NameError:
                pass
            continue
        origin, args = _origin(tp), typing_extensions.get_args(tp)
        if origin is Literal:
            continue
        if origin in (Union, types.UnionType):
            orders.setdefault(tp, set()).add(args)
        stack.extend(args)

    def active(member: Any) -> str | None:
        stripped = ns["strip_annotated_type"](member)
        origin = ns["get_origin"](stripped) or stripped
        if ns["is_typeddict"](stripped) or origin == dict:  # noqa: E721 - as stock
            return "map"
        if ns["is_iterable_type"](stripped):
            return "iterable"
        if ns["is_list_type"](stripped) or ns["is_sequence_type"](stripped):
            return "list"
        if ns["is_union_type"](stripped):
            return "union"
        return None

    offending: list[str] = []
    for union, arg_orders in orders.items():
        if len(arg_orders) > 1:
            kinds = [kind for kind in map(active, typing_extensions.get_args(union)) if kind]
            # Harmless when every arm but at most one is a leaf and that one is a
            # List/Sequence, which never matches a model or a mapping.
            if not (kinds == [] or kinds == ["list"]):
                offending.append(f"{union!r:.300} arms {kinds}")
    return offending
