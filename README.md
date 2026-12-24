# Robot Guidance on a Moving Line

[![CI](https://github.com/mohsen-naman/robot-guidance-moving-line/actions/workflows/ci.yml/badge.svg)](https://github.com/mohsen-naman/robot-guidance-moving-line/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12 | 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.14-blue.svg)

A simulation study of vision-guided robot tracking: a UR5e with a wrist camera finds a part, predicts its motion on
a moving conveyor and tracks it, through one interface with adapters modelled on six robot brands (FANUC, ABB, KUKA,
Yaskawa, Comau, UR). Built in eleven milestones in Python and C++, simulated in MuJoCo.

<p align="center">
  <img src="docs/media/hero_m10.webp" width="100%" alt="Simulated run: the guided UR5e finds and tracks a part on a moving belt and reaches the touch point">
</p>
<p align="center"><sub>Blender render of simulated run 1 of 20: belt 0.2 m/s, camera 20 Hz, 80 ms latency.
Final tool error 0.92 mm (tolerance 3 mm); worst of 20: 1.74 mm.</sub></p>

**Web page:** [robot-guidance-moving-line.mohsen-naman-eng.workers.dev](https://robot-guidance-moving-line.mohsen-naman-eng.workers.dev): the full study with videos and results.

**New here? Start with the [user guide (GUIDE.md)](GUIDE.md): step-by-step commands from zero to the running demo.**

## Results at a glance

All clips are rendered from this project's simulated joint angles and part poses (replay JSON from `sim/demo.py --json`).

### Tracking a moving part (step 7)

<p align="center"><img src="docs/media/m07_tracking_b_vs_c.webp" width="100%" alt="Simulated tracking: capture pose only vs full method"></p>

<sub>Left: no prediction, the tool trails the part by 72.7 mm. Right: Kalman filter + prediction + feedforward: 0.44 mm (5-seed mean 0.54 mm).</sub>

### Safe braking (step 7)

<p align="center"><img src="docs/media/m07_braking_unchecked_vs_checked.webp" width="100%" alt="Simulated braking: setpoint-only check vs whole braking path checked"></p>

<sub>Belt 0.3 m/s, a box on the tool path. Checking only the next setpoint, the brake ends 24.8 mm inside the box (this run). Checking the whole braking path, it stops 20.5 mm clear.</sub>

### Motion planning (step 6)

<p align="center"><img src="docs/media/m06_straight_vs_planned.webp" width="100%" alt="Simulated motion: straight joint move vs planned move over a wall"></p>

<sub>A straight move would cut 27 mm into the wall; the planner goes over it with ≥ 22.9 mm clearance.</sub>

### One guidance layer, every controller interface (steps 9–10)

<p align="center"><img src="docs/media/brands_grid.webp" width="100%" alt="The same simulated run through six controller interfaces"></p>

<sub>Same part, same seed. FANUC-, ABB-, Yaskawa- and UR-like mocks end 0.91–1.76 mm from the touch point (one run; 20-run max 1.87 mm). KUKA RSI-like with default limits is refused before any motion; the COMAU-like 0.4 ms interface is refused too (not shown).</sub>

<table>
  <tr>
    <td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/m10_tracking_error_dark.png"><img src="docs/media/m10_tracking_error.png" alt="Step 10 tracking error over 20 trials"></picture><br><sub>Step 10: all 20 trials end inside 3 mm, mean 1.11 mm, max 1.74 mm.</sub></td>
    <td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/m07_tracking_error_dark.png"><img src="docs/media/m07_tracking_error.png" alt="Step 7 tracking error by method"></picture><br><sub>Step 7: only the full method gets below 1 mm: 0.54 mm vs 22.4 mm with feedforward but no prediction (5-seed means).</sub></td>
  </tr>
  <tr>
    <td><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/m03_error_vs_spread_dark.png"><img src="docs/media/m03_error_vs_spread.png" alt="Step 3 hand-eye error vs pose spread"></picture><br><sub>Step 3: hand-eye pose spread 5° → 60° cuts the error from 8.1 to 0.65 mm; 3 → 30 poses only from 2.55 to 0.45 mm.</sub></td>
    <td><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/m08_jitter_histogram_dark.png"><img src="docs/media/m08_jitter_histogram.png" alt="Step 8 C++ loop jitter histogram"></picture><br><sub>Step 8 (measured, macOS): compute takes microseconds (1.6 µs per tick in replay, about 10–20 µs live); the OS adds the timing tail. macOS is not a real-time OS.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/media/still_calib.jpg" alt="Simulated hand-eye calibration views"><br><sub>Step 3 (simulated): calibration views tilt the wrist camera about different axes.</sub></td>
    <td><img src="docs/media/still_planning.jpg" alt="Simulated planned motion over a wall"><br><sub>Step 6 (simulated): over the 0.5 m wall, minimum clearance 22.9 mm over all 788 setpoints.</sub></td>
  </tr>
</table>

## Requirements

- Tested on **macOS** (arm64) with **Python 3.14.6**. Python >= 3.12 is required; CI runs 3.12 and 3.14 on
  Ubuntu; macOS is tested locally. If `python3` is older: `make setup PYTHON=python3.12`.
- A C++17 compiler (`c++`) for the step-8 real-time loop. CMake comes from pip (the `cpp` extra).
- Optional: Docker, to run URSim (Universal Robots' simulator) for the live UR tests of step 9:
  `steps/09_cross_brand/ursim.sh start|power|status|stop` pulls Universal Robots' public image (not included here).
  Without it the UR tests use a UR-like mock and the URSim tests skip.

## Quickstart

```bash
make setup          # .venv + pip install -e ".[dev,crosscheck,cpp]"   (or: make setup-locked, exact versions)
make test           # C++ build + C++ unit tests + all Python tests except `wallclock` (stable, same as CI)
make reproduce      # rerun every steps/*/make_results.py, then check the key numbers (PASS/FAIL per step)
make demo           # step-10 playground in the MuJoCo viewer (needs a display); e.g. make demo ARGS="--brand fanuc"
make test-realtime  # only the `wallclock` tests (real deadlines): run on an idle machine
make help           # list all targets
```

`requirements-lock.txt` has the exact versions the results were produced with.

## What is deterministic

`make reproduce` **overwrites the tracked files in `steps/*/results/`** with your machine's run, then
`tools/check_results.py` compares the key numbers against `tools/expected_results.txt`. See what changed with
`git diff -- steps`, and restore the committed results with `git checkout -- steps/*/results`.

- **Checked (fail if different):** everything driven by seeded random numbers and simulated time: mm/deg errors,
  pass counts, success rates, refusal decisions. Same machine, same versions → identical numbers.
- **Reported only (never fail):** wall-clock numbers: compute times, loop jitter, periods, reply times, and the
  miss counts and final errors of brand mocks that run in real time (a missed cycle depends on machine load).
- **Tests:** tests whose pass/fail depends on wall-clock timing (streaming brand mocks with real deadlines, the
  C++ loop's miss counts, the real-time playground runs) carry the pytest marker `wallclock`. `make test` (and CI)
  runs everything else (`pytest -m "not wallclock"`) and is stable on a busy machine. `make test-realtime` runs
  only the `wallclock` tests (`pytest -m wallclock`): they need an idle machine. Under load a reply misses its
  deadline and, e.g., a FANUC-like stream stops: such failures are by design, not a bug.
- URSim rows of step 9 are only measured when URSim is running (`steps/09_cross_brand/ursim.sh start && ./ursim.sh power`);
  without it `make reproduce` drops the URSim rows from `steps/09_cross_brand/results/` (restore them with git).

## Layout

| Folder | Contents |
|---|---|
| `core/` | transforms, frame graph, UR5e kinematics, brand pose formats |
| `calib/` | hand-eye calibration |
| `planning/` | collision model, RRT-Connect, motion planning |
| `trajectories/` | trapezoid / S-curve profiles, joint trajectories, re-targeting |
| `control/` | static guidance, tracking loop (Kalman filter, prediction), replay for the C++ port |
| `robots/` | robot interface, brand adapters (mocks), URSim RTDE adapter, UR5e model (`robots/ur5e/`) |
| `sim/` | MuJoCo scene, simulated camera and conveyor, step-10 demo and playground |
| `cpp/` | C++17 real-time port of the tracking loop (Eigen vendored in `cpp/third_party/`) |
| `tests/` | pytest suites |
| `steps/NN_*/` | one folder per step: `README.md`, `LEARN.md`, `make_results.py`, `results/` |
| `tools/` | the reproduce checker and its expected numbers |
| `docs/media/` | the clips and plots shown in this README |
| `GUIDE.md` | step-by-step user guide, from zero to the running demo |
| `ROLE_MAP.md` | the engineering areas of the project and the steps that cover each |
| `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md` | how to contribute and report issues |

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md).

## Disclaimer

All results are from simulation. The brand adapters are simplified "-like" mocks, not vendor software, and are
not validated on real controllers. This project is not affiliated with or endorsed by any company or robot
vendor. Third-party parts and trademarks: see `NOTICE.md`.

## License

MIT, see [`LICENSE`](LICENSE). Copyright (c) 2026 Mohsen Naman.
