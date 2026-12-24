"""Step 8: the C++ port of the step-7 loop (cpp/).

Builds cpp/ with CMake (skips with a reason if cmake or a C++17 compiler is missing),
runs the C++ unit tests, replays recorded step-7 runs through Python and C++ and
compares them to 1e-9, checks "no allocation in the loop" and the SPSC ring under
ThreadSanitizer (including that TSan DOES flag a ring with the wrong memory orders).
"""

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from control.rt_replay import compare_outputs, record_step7, write_outputs, write_replay

ROOT = Path(__file__).resolve().parents[1]
CPP = ROOT / "cpp"
BUILD = CPP / "build"
TOL = 1e-9


def _tool(name):
    found = shutil.which(name) or shutil.which(name, path=str(Path(sys.executable).parent))
    return found


@pytest.fixture(scope="module")
def build():
    # `python -m cmake` (as in the Makefile): the pip cmake's console script breaks when the venv path has a space.
    cmake, cxx = [sys.executable, "-m", "cmake"], _tool("c++")
    if importlib.util.find_spec("cmake") is None or cxx is None:
        pytest.skip("C++ build tools missing: `pip install cmake` in the venv and a C++17 compiler (c++) on PATH")
    for cmd in ([*cmake, "-S", str(CPP), "-B", str(BUILD)], [*cmake, "--build", str(BUILD), "-j"]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    return BUILD


def _kv(line: str) -> dict:
    tok = line.split()
    return {tok[i]: tok[i + 1] for i in range(0, len(tok) - 1, 2)}


def test_cpp_unit_tests(build):
    r = subprocess.run([str(build / "rt_tests")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ALL C++ TESTS PASSED" in r.stdout
    assert "0 allocations" in r.stdout


@pytest.fixture(scope="module")
def joint1_limit():
    """Joint-1 upper limit = its value after 2 s of tracking (the step-7 joint-limit case)."""
    return float(record_step7(duration=2.0).q[0])


# Each case exercises one stop path (or input path), compared tick by tick with Python.
CASES = {
    "nominal": (dict(duration=3.0), ""),
    "joint_limit": (None, "joint limit ahead"),  # joint-1 limit at its 2 s value
    # The belt carries the part away: the FIRST check to fire is the feedforward joint-speed
    # limit (near the reach boundary), not vision lost or IK.
    "ff_speed_stop": (dict(duration=8.0), "feedforward joint speed above limit"),
    # Camera dropout: every image from capture index 30 on is lost -> vision-lost stop.
    "camera_dropout": (dict(duration=2.5, drop=frozenset(range(30, 1000))), "vision lost"),
    # Fast camera (4 ms) + 0-20 ms latency jitter: several images per tick, out of capture
    # order -> the capture-time sort and the stale-image skip are compared too.
    "burst_out_of_order": (dict(duration=1.5, period=0.004, jitter=0.02), ""),
}


@pytest.mark.parametrize("case", list(CASES))
def test_replay_matches_python(build, tmp_path, case, joint1_limit):
    kw, expected_reason = CASES[case]
    if case == "joint_limit":
        kw = dict(duration=3.0, joint_hi_override={0: joint1_limit})
    rec = record_step7(**kw)
    assert rec.reason.startswith(expected_reason) and (rec.status == "tracking") == (expected_reason == "")
    if case == "burst_out_of_order":
        per_tick = [len(m) for _, m in rec.ticks]
        assert max(per_tick) >= 3
        assert any(any(a.t_capture > b.t_capture for a, b in zip(m, m[1:])) for _, m in rec.ticks)  # unsorted input
    write_replay(tmp_path / "replay.txt", rec)
    write_outputs(tmp_path / "py.txt", rec)
    r = subprocess.run([str(build / "rt_replay"), str(tmp_path / "replay.txt"), str(tmp_path / "cpp.txt")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _kv(r.stdout)["loop_allocs"] == "0"
    cmp = compare_outputs(tmp_path / "py.txt", tmp_path / "cpp.txt")
    assert cmp.same_status, f"status/reason differ first at tick {cmp.first_status_diff}"
    assert max(cmp.max_abs.values()) < TOL, cmp.max_abs


def test_replay_detects_a_difference(build, tmp_path):
    """The comparison has teeth: a 1e-6 rad change in one Python setpoint is reported."""
    rec = record_step7(duration=1.0)
    write_replay(tmp_path / "replay.txt", rec)
    rec.rows[-1][3] += 1e-6
    write_outputs(tmp_path / "py.txt", rec)
    subprocess.run([str(build / "rt_replay"), str(tmp_path / "replay.txt"), str(tmp_path / "cpp.txt")],
                   check=True, capture_output=True, timeout=60)
    assert compare_outputs(tmp_path / "py.txt", tmp_path / "cpp.txt").max_abs["q"] == pytest.approx(1e-6, rel=1e-3)


@pytest.mark.wallclock
@pytest.mark.parametrize("policy", ["default", "rt"])
def test_rt_loop_no_allocation_and_tracks(build, tmp_path, policy):
    rec = record_step7(duration=2.5)
    write_replay(tmp_path / "replay.txt", rec)
    extra = ["rt"] if policy == "rt" else []
    r = subprocess.run([str(build / "rt_loop"), str(tmp_path / "replay.txt"), "125", "2.0", str(tmp_path / "j.csv"),
                        *extra], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    kv = _kv(r.stdout)
    assert kv["loop_allocs"] == "0" and kv["vision_allocs"] == "0" and kv["drops"] == "0"
    assert kv["final_status"] == "1"  # still tracking on wall-clock time
    data = np.genfromtxt(tmp_path / "j.csv", delimiter=",", names=True)
    assert len(data) == 250 and data["n_meas"].sum() > 30
    assert np.all(data["wake_late_us"] >= 0)  # never woken BEFORE the scheduled time
    assert kv["watchdog"] == "0"


@pytest.mark.wallclock
def test_rt_loop_overrun_skips_ahead_and_counts(build, tmp_path):
    """A 20 ms stall in tick 50 (8 ms period): one miss, ticks 51-52 skipped, NO burst after."""
    rec = record_step7(duration=1.5)
    write_replay(tmp_path / "replay.txt", rec)
    r = subprocess.run([str(build / "rt_loop"), str(tmp_path / "replay.txt"), "125", "1.0", str(tmp_path / "j.csv"),
                        "rt", "inject=50:20"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    kv = _kv(r.stdout)
    assert kv["deadline_misses"] == "1" and kv["watchdog"] == "0"
    assert kv["final_status"] == "1" and kv["loop_allocs"] == "0"
    d = np.genfromtxt(tmp_path / "j.csv", delimiter=",", names=True)
    # Tick 50 ends at 400 ms + wake lateness + 20 ms: the loop resumes at the first grid tick after that.
    end_us = 50 * 8000 + d["wake_late_us"][50] + d["compute_us"][50]
    k_next = int(end_us // 8000) + 1
    assert k_next >= 53 and int(kv["skipped_ticks"]) == k_next - 51
    assert np.all(d["status"][51:k_next] == -1) and d["status"][k_next] == 1
    # No burst: every executed tick after the stall woke less than one period late
    # (a catch-up burst would run ticks 51, 52 back to back, ~16 and ~8 ms late).
    after = d[k_next:]
    assert np.all(after["wake_late_us"][after["status"] >= 0] < 8000.0)


@pytest.mark.wallclock
def test_rt_loop_watchdog_stops_after_consecutive_misses(build, tmp_path):
    rec = record_step7(duration=1.5)
    write_replay(tmp_path / "replay.txt", rec)
    r = subprocess.run([str(build / "rt_loop"), str(tmp_path / "replay.txt"), "125", "1.0", str(tmp_path / "j.csv"),
                        "rt", "inject=50:20:3", "watchdog=3"], capture_output=True, text=True, timeout=60)
    kv = _kv(r.stdout)
    assert kv["deadline_misses"] == "3" and kv["max_consecutive_misses"] == "3" and kv["watchdog"] == "1"
    assert kv["final_status"] == "2" and kv["reason"] == "10"  # stopped, Reason::Watchdog: braking
    d = np.genfromtxt(tmp_path / "j.csv", delimiter=",", names=True)
    assert np.all(d["status"][d["status"] >= 0][-5:] == 2)


def _tsan_build(src, include_dir, out):
    cxx = _tool("c++")
    return subprocess.run([cxx, "-std=c++17", "-fsanitize=thread", "-O1", "-g", f"-I{include_dir}", str(src),
                           "-o", str(out)], capture_output=True, text=True)


def test_spsc_under_thread_sanitizer(build, tmp_path):
    src = CPP / "tests" / "spsc_stress.cpp"
    ok = _tsan_build(src, CPP / "include", tmp_path / "good")
    if ok.returncode != 0:
        pytest.skip(f"ThreadSanitizer not available with this compiler: {ok.stderr[:200]}")
    r = subprocess.run([str(tmp_path / "good")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "ThreadSanitizer" not in r.stderr, r.stderr
    # Negative control: the same ring with head_ relaxed instead of release/acquire must be flagged.
    bad_inc = tmp_path / "bad_include"
    (bad_inc / "rt").mkdir(parents=True)
    hdr = (CPP / "include" / "rt" / "spsc.hpp").read_text()
    bad = re.sub(r"head_\.(store\(h \+ 1|load\()(.*?)std::memory_order_(release|acquire)",
                 r"head_.\1\2std::memory_order_relaxed", hdr)
    assert bad.count("memory_order_relaxed") == hdr.count("memory_order_relaxed") + 2
    (bad_inc / "rt" / "spsc.hpp").write_text(bad)
    src_copy = tmp_path / "spsc_stress.cpp"  # outside cpp/tests, so "rt/spsc.hpp" resolves to the bad copy
    src_copy.write_text(src.read_text())
    assert _tsan_build(src_copy, bad_inc, tmp_path / "bad").returncode == 0
    r = subprocess.run([str(tmp_path / "bad")], capture_output=True, text=True, timeout=120)
    assert "WARNING: ThreadSanitizer: data race" in r.stderr
