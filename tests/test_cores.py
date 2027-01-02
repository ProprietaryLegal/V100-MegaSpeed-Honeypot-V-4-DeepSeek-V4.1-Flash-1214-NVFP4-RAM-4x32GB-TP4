"""scripts/cores.py on the layouts of real machines, as lscpu and /sys show them."""
from pathlib import Path

import cores
import pytest


def machine(at: Path, groups: list[str], nodes: list[str], second: int | None) -> Path:
    """/sys/devices/system of a machine: which processors share a last cache, which a memory node; the second thread of core c is c + second."""
    for shared in groups:
        for cpu in cores.numbers(shared):
            here = at / f"cpu/cpu{cpu}"
            (here / "topology").mkdir(parents=True)
            pair = {cpu} if second is None else {cpu % second, cpu % second + second}
            (here / "topology/thread_siblings_list").write_text(",".join(map(str, sorted(pair))) + "\n")
            for index, (level, text) in enumerate([(1, str(cpu)), (2, str(cpu)), (3, shared)]):
                cache = here / f"cache/index{index}"
                cache.mkdir(parents=True)
                (cache / "level").write_text(f"{level}\n")
                (cache / "shared_cpu_list").write_text(text + "\n")
    for n, cpus in enumerate(nodes):
        (at / f"node/node{n}").mkdir(parents=True)
        (at / f"node/node{n}/cpulist").write_text(cpus + "\n")
    return at


def also(system: Path, allowed: set[int], wish: str) -> list[int]:
    """The threads of the server's cores that help with a prompt's lists."""
    groups, node, threads = cores.layout(system, allowed)
    return cores.helpers(groups, node, threads, *cores.divide(groups, node, threads, wish))


def told(system: Path, allowed: set[int], wish: str) -> tuple[list[int], list[int], int | None]:
    """The server's processors (all threads of its cores), the computing threads', and the keeper's."""
    groups, node, threads = cores.layout(system, allowed)
    server, lane = cores.divide(groups, node, threads, wish)
    return sorted(set().union(*(threads[c] for c in server))), lane, cores.spare(server, threads)


def test_twelve_cores_in_four_groups_and_two_nodes(tmp_path: Path) -> None:
    # Threadripper PRO 3945WX with two memory nodes. The words are those of the server whose figures are published.
    system = machine(tmp_path, ["0-2,12-14", "3-5,15-17", "6-8,18-20", "9-11,21-23"], ["0-5,12-17", "6-11,18-23"], 12)
    assert told(system, set(range(24)), "auto") == ([2, 5, 8, 11, 14, 17, 20, 23], [0, 12, 1, 13, 3, 15, 4, 16, 6, 18, 7, 19, 9, 21, 10, 22], 23)
    assert told(system, set(range(24)), "4")[1] == [0, 3, 6, 9]
    assert told(system, set(range(24)), "8")[1] == [0, 1, 3, 4, 6, 7, 9, 10]
    assert told(system, set(range(24)), "12")[1] == [0, 12, 1, 3, 15, 4, 6, 18, 7, 9, 21, 10]  # a second thread in every group before two in one
    assert also(system, set(range(24)), "auto") == [2, 14, 5, 17, 8, 20, 11]  # all the server's threads but the keeper's
    assert also(system, set(range(24)), "4") == [1, 13, 2, 14, 4, 16, 5, 17, 7, 19, 8, 20, 10, 22, 11]
    with pytest.raises(SystemExit, match="room for 16"):
        told(system, set(range(24)), "18")


def test_a_picture_gets_one_thread_of_every_core_it_may_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    system = machine(tmp_path, ["0-2,12-14", "3-5,15-17", "6-8,18-20", "9-11,21-23"], ["0-5,12-17", "6-11,18-23"], 12)
    layout = cores.layout
    monkeypatch.setattr(cores, "layout", lambda _, allowed: layout(system, allowed))
    monkeypatch.setattr(cores.sys, "argv", ["cores.py", "auto"])
    for allowed, wanted in ((set(range(24)), "0-11"), (set(range(24)) - {3, 9}, "0-2,4-8,10-11,15,21")):
        monkeypatch.setattr(cores.os, "sched_getaffinity", lambda _, them=allowed: them)
        cores.main()
        said = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
        assert sorted(cores.numbers(said["PICTURE_CPUS"])) == sorted(cores.numbers(wanted))


def test_twenty_four_cores_in_one_node(tmp_path: Path) -> None:
    # EPYC 7402: eight groups of three. With both threads of its 16 free cores there would be 32: one each.
    groups = [f"{3 * g}-{3 * g + 2},{24 + 3 * g}-{26 + 3 * g}" for g in range(8)]
    system = machine(tmp_path, groups, ["0-47"], 24)
    server, lane, keeper = told(system, set(range(48)), "auto")
    assert server == [2, 5, 14, 17, 26, 29, 38, 41]
    assert lane == [c for c in range(24) if c not in server]
    assert keeper == 41
    assert also(system, set(range(48)), "auto") == [26, 29, 14, 38]  # four more make 24: the second threads first, as nobody launches from them


def test_sixteen_cores_in_one_node(tmp_path: Path) -> None:
    # EPYC 7302P: eight groups of two. Twelve cores with both threads: 24, the most that auto takes.
    groups = [f"{2 * g}-{2 * g + 1},{16 + 2 * g}-{17 + 2 * g}" for g in range(8)]
    system = machine(tmp_path, groups, ["0-31"], 16)
    server, lane, keeper = told(system, set(range(32)), "auto")
    assert server == [1, 3, 9, 11, 17, 19, 25, 27]
    assert lane == [t for c in range(16) if c not in server for t in (c, c + 16)]
    assert keeper == 27
    assert also(system, set(range(32)), "auto") == []


def test_one_group_without_hyper_threading(tmp_path: Path) -> None:
    # Every core of the server has a worker of its own, and none has a second thread.
    system = machine(tmp_path, ["0-7"], ["0-7"], None)
    assert told(system, set(range(8)), "auto") == ([2, 3, 6, 7], [0, 1, 4, 5], None)
    assert also(system, set(range(8)), "auto") == [2, 3, 6, 7]  # no keeper's thread to leave out


def test_many_cores_in_four_nodes(tmp_path: Path) -> None:
    # 32 cores, two groups a node: 24 threads at most, three in every group; the cores left over go to the server.
    groups = [f"{4 * g}-{4 * g + 3}" for g in range(8)]
    system = machine(tmp_path, groups, ["0-7", "8-15", "16-23", "24-31"], None)
    server, lane, keeper = told(system, set(range(32)), "auto")
    assert server == [3, 7, 11, 15, 19, 23, 27, 31]
    assert lane == [c for c in range(32) if c not in server]
    assert keeper == 31
    assert also(system, set(range(32)), "auto") == []


def test_only_allowed_processors_count(tmp_path: Path) -> None:
    system = machine(tmp_path, ["0-2,12-14", "3-5,15-17", "6-8,18-20", "9-11,21-23"], ["0-5,12-17", "6-11,18-23"], 12)
    # The first threads belong to somebody else.
    assert told(system, set(range(12, 24)), "auto") == ([14, 17, 20, 23], [12, 13, 15, 16, 18, 19, 21, 22], None)
    assert also(system, set(range(12, 24)), "auto") == [14, 17, 20, 23]


@pytest.mark.parametrize(("cpus", "wish", "said"), [("0-6", "auto", "eight processor cores"), ("0-7", "5", "even number"), ("0-7", "6", "room for 4")])
def test_too_few(tmp_path: Path, cpus: str, wish: str, said: str) -> None:
    system = machine(tmp_path, [cpus], [cpus], None)
    with pytest.raises(SystemExit, match=said):
        told(system, cores.numbers(cpus), wish)
