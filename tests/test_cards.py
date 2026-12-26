"""scripts/cards.py on the link table of an eight-card server with V100-SXM2 (a DGX-1, `nvidia-smi topo -m`): two boards of four, joined crosswise."""
import cards

EIGHT = """\
\t\x1b[4mGPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7\tCPU Affinity\x1b[0m
GPU0\t X \tNV1\tNV1\tNV2\tNV2\tSYS\tSYS\tSYS\t0-19,40-59
GPU1\tNV1\t X \tNV2\tNV1\tSYS\tNV2\tSYS\tSYS\t0-19,40-59
GPU2\tNV1\tNV2\t X \tNV2\tSYS\tSYS\tNV1\tSYS\t0-19,40-59
GPU3\tNV2\tNV1\tNV2\t X \tSYS\tSYS\tSYS\tNV1\t0-19,40-59
GPU4\tNV2\tSYS\tSYS\tSYS\t X \tNV1\tNV1\tNV2\t20-39,60-79
GPU5\tSYS\tNV2\tSYS\tSYS\tNV1\t X \tNV2\tNV1\t20-39,60-79
GPU6\tSYS\tSYS\tNV1\tSYS\tNV1\tNV2\t X \tNV2\t20-39,60-79
GPU7\tSYS\tSYS\tSYS\tNV1\tNV2\tNV1\tNV2\t X \t20-39,60-79

Legend:

  X    = Self
  NV#  = Connection traversing a bonded set of # NVLinks
"""


def test_a_board_is_four_cards_that_all_reach_each_other() -> None:
    how = cards.links(EIGHT)
    assert how[0, 3] == "NV2" and how[0, 5] == "SYS"
    assert cards.board(list(range(8)), how, set()) == (0, 1, 2, 3)
    assert cards.board(list(range(8)), how, {1}) == (4, 5, 6, 7)  # a program is on card 1
    assert cards.board(list(range(8)), how, {1, 6}) == (0, 1, 2, 3)  # both in use: the first one; start.sh says who uses it
    assert cards.board([1, 2, 3, 4], how, set()) is None  # card 4 reaches only card 0 of the other board
    assert cards.joined((1, 2, 3, 4), how) == (1, 4)
