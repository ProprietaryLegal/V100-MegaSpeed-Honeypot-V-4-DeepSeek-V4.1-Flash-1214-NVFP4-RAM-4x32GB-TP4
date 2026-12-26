# SPDX-License-Identifier: Apache-2.0
"""The launches of csrc/v41ram/card.cu and prompt.cu: libraries beside this file, each with its digest (csrc/v41ram/build_card.sh)."""

from __future__ import annotations

import ctypes
import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from .arena import PoolPointers

_P, _I, _N, _POOL = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(PoolPointers)


def check(code: int, what: str) -> None:
    if code:
        raise RuntimeError(f"v41ram: {what} failed with CUDA {code}")


def _open(path: Path) -> ctypes.CDLL:
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().split()[0]:
        raise RuntimeError(f"digest mismatch at {path}")
    return ctypes.CDLL(str(path))


class _Library:
    _file: str
    _calls: tuple[tuple[str, tuple[type, ...], type], ...]

    if TYPE_CHECKING:

        def __getattr__(self, name: str) -> Callable[..., int]: ...

    def __init__(self, path: Path | None = None) -> None:
        lib = _open(path or Path(__file__).with_name(self._file))
        for name, arguments, result in self._calls:
            call = getattr(lib, name)
            call.argtypes, call.restype = list(arguments), result
            setattr(self, name.removeprefix("v41ram_").removeprefix("prompt_"), call)


class CardLibrary(_Library):
    """A round of one to six rows."""

    _file = "v41ram_card.so"
    _calls = (
        ("v41ram_desk_bytes", (), _N),
        ("v41ram_desk_alone", (), _N),
        ("v41ram_box_bytes", (), _N),
        ("v41ram_box_version", (), _I),
        ("v41ram_side_bytes", (_I,), _N),
        ("v41ram_wide_bytes", (_I,), _N),
        ("v41ram_begin", (_P, _POOL, _P, _P, _I, _I, _P, _P, _P, _I, _I, _P, _P, _I), _I),
        ("v41ram_guess", (_P, _POOL, _P, _P, _I, _I, _P, _I, _P, _P, _I, ctypes.c_float, _P, _P, _I), _I),
        ("v41ram_rows", (_P, _POOL, _P, _P, _P, _P, _P, _I), _I),
        ("v41ram_sum", (_P, _P, _P, _I, _I, _P, _P, _P, _I, ctypes.c_int64), _I),
    )


class PromptLibrary(_Library):
    """1 to 4,096 rows of a prompt or a turn."""

    _file = "v41ram_prompt.so"
    _calls = (
        ("v41ram_prompt_side", (_I, _I), _N),
        ("v41ram_prompt_wide", (_I,), _N),
        ("v41ram_prompt_rows", (_P, _POOL, _P, _P, _P, _P, _P, _I, _P, _P, _I, _P, _I, _I), _I),
        ("v41ram_prompt_round", (_P, _P, _P, _I), _I),
    )
