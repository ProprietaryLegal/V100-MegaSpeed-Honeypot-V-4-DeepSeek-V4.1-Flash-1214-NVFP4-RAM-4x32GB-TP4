# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The host buffers of the step's tables while the card is behind.

The real tables and their real kernel (Triton's interpreter). Only the card is
played: a list of launched kernels that runs when the test says so. Run with
TRITON_INTERPRET=1."""

from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.block_table import BlockTables


class Card:
    """Runs what was launched, in order, up to where the test lets it."""

    def __init__(self) -> None:
        self.queue: list[Callable[[], None]] = []
        self.done = 0
        self.asked = True

    def launch(self, work: Callable[[], None]) -> None:
        self.queue.append(work)

    def run(self, count: int | None = None) -> None:
        end = len(self.queue) if count is None else self.done + count
        while self.done < end:
            self.queue[self.done]()
            self.done += 1


@pytest.fixture
def card(monkeypatch: pytest.MonkeyPatch) -> Card:
    card = Card()

    class Buffer:
        def __init__(self, size, dtype) -> None:
            self.cpu = torch.zeros(size, dtype=dtype)
            self.np, self.uva = self.cpu.numpy(), self.cpu

        def mark(self) -> SimpleNamespace:
            place = len(card.queue)

            def query() -> bool:
                if not card.asked:
                    raise RuntimeError("the card does not answer")
                return card.done >= place

            return SimpleNamespace(query=query)

    kernel = buffer_utils._apply_write_kernel

    class Launch:
        def __getitem__(self, grid):
            return lambda *a, **k: card.launch(lambda: kernel[grid](*a, **k))

    monkeypatch.setattr(buffer_utils, "UvaBuffer", Buffer)
    monkeypatch.setattr(buffer_utils, "_apply_write_kernel", Launch())
    monkeypatch.setattr(  # without pinned memory, which needs a card
        buffer_utils, "async_tensor_h2d", lambda data, dtype, device: torch.tensor(data, dtype=dtype)
    )
    monkeypatch.setattr(buffer_utils, "_DEFAULT_MAX_CONCURRENCY", 3)  # three stages
    return card


def tables() -> BlockTables:
    return BlockTables([16], 8, 64, [40], torch.device("cpu"), [16])


def give(table: BlockTables, chat: int, blocks: list[int]) -> None:
    table.append_block_ids(chat, (blocks,), overwrite=False)
    table.apply_staged_writes()


def test_every_chat_keeps_its_blocks_while_the_card_is_behind(card: Card) -> None:
    """Five steps give blocks before the card has run the first one's write:
    three chats that write beside a read that is cut (their count + 2)."""
    table = tables()
    for chat in range(5):
        give(table, chat, [100 * (chat + 1) + i for i in range(chat + 1)])
    card.run()
    for chat in range(5):
        row = table.block_tables[0].gpu[chat, : chat + 1].tolist()
        assert row == [100 * (chat + 1) + i for i in range(chat + 1)], f"chat {chat}"
    assert not table.block_tables[0].gpu[5:].any()


def test_random_steps_with_a_card_that_is_behind(card: Card) -> None:
    random = np.random.default_rng(44)
    table, wanted, number = tables(), [[] for _ in range(8)], 1
    for _ in range(300):
        chat = int(random.integers(8))
        if len(wanted[chat]) > 36:
            table.num_blocks.np[0, chat], wanted[chat] = 0, []  # the chat ended
        blocks = list(range(number, number + int(random.integers(1, 4))))
        number += len(blocks)
        give(table, chat, blocks)
        wanted[chat] += blocks
        if random.random() < 0.3:
            card.run(int(random.integers(0, len(card.queue) - card.done + 1)))
    card.run()
    for chat, blocks in enumerate(wanted):
        assert table.block_tables[0].gpu[chat, : len(blocks)].tolist() == blocks


def test_a_kernel_reads_the_whole_array_it_was_given(card: Card) -> None:
    table = buffer_utils.UvaBackedTensor(8, torch.int32)
    read = []
    for step in range(9):
        table.np[:] = step
        given = table.copy_to_uva()
        card.launch(lambda given=given: read.append(given.tolist()))
    card.run()
    assert read == [[step] * 8 for step in range(9)]


@pytest.fixture(params=["0", "1"])
def same(request, monkeypatch: pytest.MonkeyPatch) -> bool:
    monkeypatch.setenv("VLLM_V41_SAME_BUFFER", request.param)
    return request.param == "1"


def marks(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One entry for every mark set on the card from here on."""
    set_, mark = [], buffer_utils.UvaBuffer.mark
    monkeypatch.setattr(buffer_utils.UvaBuffer, "mark", lambda buffer: set_.append(1) or mark(buffer))
    return set_


def test_a_table_that_did_not_change_keeps_its_buffer(card: Card, same: bool, monkeypatch) -> None:
    """Kernels of eight steps, launched before the card runs one: each reads what its step had."""
    table = buffer_utils.UvaBackedTensor(8, torch.float32)
    set_, read, wanted = marks(monkeypatch), [], []
    for value in (0.0, 0.0, 0.6, 0.6, 0.6, 1.0, 0.6, 0.6):
        table.np[3] = value
        given = table.copy_to_uva()
        assert given is table.gpu
        card.launch(lambda given=given: read.append(given.tolist()))
        wanted.append(table.np.tolist())
    card.run()
    assert read == wanted
    assert len(set_) == (3 if same else 8)  # the values changed three times


@pytest.mark.parametrize("before, after", [(0.0, -0.0), (1.0, float("nan"))])
def test_same_means_the_same_bytes(card: Card, before: float, after: float, monkeypatch) -> None:
    monkeypatch.setenv("VLLM_V41_SAME_BUFFER", "1")
    table = buffer_utils.UvaBackedTensor(8, torch.float32)
    table.np[:] = before
    table.copy_to_uva()
    table.np[5] = after
    assert table.copy_to_uva().numpy().tobytes() == table.np.tobytes()


def test_a_longer_part_of_the_table_is_not_taken_for_the_shorter_one(card: Card, monkeypatch) -> None:
    monkeypatch.setenv("VLLM_V41_SAME_BUFFER", "1")
    table = buffer_utils.UvaBackedTensor(8, torch.int32)
    table.np[:] = np.arange(1, 9)
    for n in (2, 5, 5, 3, None):
        assert table.copy_to_uva(n).tolist() == list(range(1, 9))[:n]


def test_the_samplers_settings_are_copied_when_a_chat_comes(card: Card, same: bool, monkeypatch) -> None:
    """The real sampler, as the runner calls it: once in the empty step and once in the round, new chat or not."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState

    states = RequestState(8, 64, 1000, 5, 1000, torch.device("cpu"))
    sampler = Sampler(8, 1000, torch.device("cpu"), states, num_speculative_tokens=5)
    settings = [
        (part, name) for part in vars(sampler).values() if hasattr(part, "apply_staged_writes")
        for name, value in vars(part).items() if isinstance(value, buffer_utils.UvaBackedTensor)
    ]
    assert len(settings) == 14
    set_ = marks(monkeypatch)
    random = np.random.default_rng(1226)
    for step in range(60):
        if step % 20 == 0:
            sampler.add_request(int(random.integers(8)), 30 + step, SamplingParams(
                temperature=0.6 + step / 100, top_p=0.95, top_k=20 + step, seed=step))
            set_.clear()
        sampler.apply_staged_writes()
        if step % 20 == 0:
            changed = len(set_)
        for part, name in settings:
            table = getattr(part, name)
            assert table.gpu.numpy().tobytes() == table.np.tobytes(), (step, name)
        card.launch(lambda: None)
        if random.random() < 0.5:
            card.run()
    assert len(set_) == (changed if same else 14 * 20)


def test_chats_that_come_end_and_change_while_the_card_is_behind(card: Card, same: bool) -> None:
    """Up to three chats a step take a place, often one whose chat has just ended. Every kernel, launched in the very step and run
    later, reads the settings its step had: what is expected is written down here from the chats' own parameters."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState

    sampler = Sampler(8, 1000, torch.device("cpu"), RequestState(8, 64, 1000, 5, 1000, torch.device("cpu")), num_speculative_tokens=5)
    settings, bias = sampler.sampling_states, sampler.logit_bias_state
    tables = (settings.temperature, settings.top_k, settings.seeds, bias.num_logit_bias, bias.min_lens)
    random, chats = np.random.default_rng(44), [[0.0, 1000, 0, 0, 0] for _ in range(8)]  # a place nobody had: the whole vocabulary
    read, wanted, came = [], [], 0
    for step in range(200):
        for place in random.choice(8, size=int(random.choice([0, 0, 0, 1, 2, 3])), replace=False):
            came += 1
            heat, words, biased = float(random.choice([0.0, 0.6, 1.0])), int(random.integers(20, 25)), int(random.integers(3))
            sampler.add_request(int(place), 30 + step, SamplingParams(
                temperature=heat, top_k=words if heat else 0, seed=came, logit_bias={i: 1.0 for i in range(biased)} or None, min_tokens=2))
            chats[place] = [np.float32(heat), words if heat else 1000, came, biased, 31 + step]
        for _ in range(2):  # the empty step and the round
            sampler.apply_staged_writes()
            card.launch(lambda given=[t.gpu for t in tables]: read.append([g.tolist() for g in given]))
            wanted.append([list(column) for column in zip(*chats)])
        if random.random() < 0.2:
            card.run(int(random.integers(0, len(card.queue) - card.done + 1)))
    card.run()
    assert came > 100
    assert read == wanted


def test_a_card_that_keeps_up_needs_no_new_buffer(card: Card) -> None:
    table = tables()
    for step in range(30):
        give(table, step % 8, [step])
        card.run()
    pools = [table.num_blocks.pool, table.block_tables[0].write_indices]
    assert [pool.max_concurrency for pool in pools] == [3, 3]


def test_growth_is_said_once_a_size(card: Card, monkeypatch) -> None:
    said = []
    monkeypatch.setattr(buffer_utils.logger, "info", lambda text, *a: said.append(text % a))
    pool = buffer_utils.UvaBufferPool((2, 1024), torch.int32)
    for step in range(5):
        pool.copy_to_uva([[step] * 1024] * 2)
        card.launch(lambda: None)
    card.run()
    for step in range(20):
        pool.copy_to_uva([[step] * 1024] * 2)
    assert [text.split(":")[0] for text in said] == [
        "host buffer pool (2, 1024) torch.int32 grew to 4 buffers (0.031 MiB)",
        "host buffer pool (2, 1024) torch.int32 grew to 5 buffers (0.039 MiB)",
    ]


def test_a_card_that_cannot_be_asked_is_an_error(card: Card) -> None:
    table = tables()
    give(table, 0, [7])
    card.asked = False
    with pytest.raises(RuntimeError, match="does not answer"):
        give(table, 1, [8])


@pytest.mark.parametrize("stages, places, slices, buffers", [(3, 8, "30", 13), (5, 4, "30", 11), (3, 8, "0", 4)])
def test_the_places_reach_the_pools(monkeypatch, stages, places, slices, buffers) -> None:
    """The number the runner of any stage gives the pools; the engine's own depth stays the stages."""
    from vllm.v1.worker.gpu import model_runner

    class Told(Exception):
        pass

    def told(number: int) -> None:
        raise Told(number)

    monkeypatch.setattr(model_runner, "set_default_max_concurrency", told)
    monkeypatch.setenv("VLLM_V41_READ_SLICES", slices)
    config = SimpleNamespace(
        max_concurrent_batches=stages, scheduler_config=SimpleNamespace(max_num_seqs=places),
        **dict.fromkeys(("model_config", "cache_config", "compilation_config", "lora_config", "load_config",
                         "parallel_config", "speculative_config", "observability_config")),
    )
    with pytest.raises(Told) as number:
        model_runner.GPUModelRunner(config, torch.device("cpu"))
    assert number.value.args == (buffers,)
