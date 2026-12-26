# SPDX-License-Identifier: Apache-2.0
"""What a layer's experts offer when some of them are computed elsewhere: a start as soon as the routes are known."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from torch import Tensor

if TYPE_CHECKING:
    from vllm.model_executor.kernels.v41choose6_bind import Live


@runtime_checkable
class AsksAhead(Protocol):
    """At ``methods[layer].exl3_moe``. ``begin`` behind the router, ``forward`` with the same three tensors where the experts are due.
    ``live``: which rows count, as the router was told; None: all."""

    def begin(self, x: Tensor, ids: Tensor, weights: Tensor, live: Live | None) -> None: ...

    def forward(self, x: Tensor, ids: Tensor, weights: Tensor) -> Tensor: ...
