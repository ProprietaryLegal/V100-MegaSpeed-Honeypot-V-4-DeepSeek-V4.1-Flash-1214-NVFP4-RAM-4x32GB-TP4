# SPDX-License-Identifier: Apache-2.0
"""Which edges of a recorded round are needless: by hand, and against networkx's transitive reduction."""

import random

import networkx
import pytest

from vllm.v1.worker.gpu.tidy_graph import Shape, followers, needless, shape

# Two layers: 0 forks to 1 (beside) and 2, 3 waits for both, 4 follows; 4 forks to 5 (beside, on the same stream as 1) and 6, 7 waits for both.
TWO_LAYERS = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5), (4, 6), (1, 5), (5, 7), (6, 7)]


def test_the_edge_of_a_stream_used_again_is_the_only_needless_one():
    assert needless(8, TWO_LAYERS) == [(1, 5)]


def test_a_branch_that_was_not_waited_for_keeps_its_edge():
    # As above, but nothing on the round's own stream waits for 1: only 5 does.
    edges = [e for e in TWO_LAYERS if e != (1, 3)]
    assert needless(8, edges) == []


def test_against_networkx():
    draw = random.Random(5)
    for _ in range(200):
        count = draw.randint(2, 40)
        names = draw.sample(range(count), count)  # the numbers need not follow the order
        dense = draw.random()
        edges = [(names[i], names[j]) for i in range(count) for j in range(i + 1, count) if draw.random() < dense]
        graph = networkx.DiGraph(edges)
        graph.add_nodes_from(range(count))
        kept = set(edges) - set(needless(count, edges))
        assert kept == set(networkx.transitive_reduction(graph).edges)
        assert followers(count, list(kept)) == followers(count, edges)
        assert [{b for b in range(count) if s >> b & 1} for s in followers(count, edges)] == [networkx.descendants(graph, a) for a in range(count)]


def test_shape_of_two_layers():
    # 1 and 2 may overlap, 5 and 6 may: four launches in two stretches of two.
    assert shape(followers(8, TWO_LAYERS)) == Shape(launches=8, beside=4, stretches=2, longest=2)


def test_shape_of_a_branch_left_open():
    # 1 is waited for by 7 alone: it lies beside 2, 3, 4, 5 and 6.
    edges = [(0, 1), (0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (1, 7), (6, 7)]
    assert shape(followers(8, edges)) == Shape(launches=8, beside=6, stretches=1, longest=6)


def test_shape_of_a_chain():
    assert shape(followers(3, [(0, 1), (1, 2)])) == Shape(launches=3, beside=0, stretches=0, longest=0)


def test_a_ring_is_refused():
    with pytest.raises(ValueError, match="ring"):
        followers(2, [(0, 1), (1, 0)])
