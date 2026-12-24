# User guide: from zero to a running demo

This guide takes you from an empty machine to the guided robot running on your screen. Copy each command
into a terminal, one block at a time. Under each block you see what you should get.

All commands run from the repository folder unless a step says otherwise.

## What you need

- **macOS or Linux.** It was tested on macOS (Apple Silicon). Linux (Ubuntu) is set up in CI.
- **git**, **make** and a **C/C++ compiler**.
  - macOS:

    ```bash
    xcode-select --install
    ```

    A window asks you to install the command line tools. If they are already installed, it says so.
  - Ubuntu / Debian:

    ```bash
    sudo apt install build-essential git python3-venv
    ```

- **Python 3.12 or newer.** Check your version:

  ```bash
  python3 --version
  ```

  You should see `Python 3.12.x` or higher (it was tested with 3.14). If it is older, install a newer Python
  (the installer from python.org, or `brew install python@3.12` on macOS), then use `make setup PYTHON=python3.12`
  in step 2 instead of `make setup`.
- **About 1 GB of free disk space:** a clone is about 110 MB (50 MB of files plus the git history), the Python environment about 550 MB.
- **A display** for the live viewer (step 4). Everything else also works over SSH without a display.

## 1. Get the code

```bash
git clone https://github.com/mohsen-naman/robot-guidance-moving-line.git
```

You should see `Cloning into 'robot-guidance-moving-line'...` and then the prompt again.

```bash
cd robot-guidance-moving-line
```

## 2. Install

```bash
make setup
```

This creates a Python environment in `.venv/` inside the folder and installs everything into it (NumPy, SciPy,
Matplotlib, MuJoCo, pytest, OpenCV, Ruckig, CMake). It takes from under a minute (packages already cached) to a
few minutes, depending on your internet connection.
At the end you see `Successfully installed ... robot-guidance-moving-line-0.1.0`.

A warning about an *"Editable installation"* and *"folders ... with the same name as your package"* is
harmless.

To install the exact versions the results were made with instead:

```bash
make setup-locked
```

If your `python3` is older than 3.12 (see "What you need"):

```bash
make setup PYTHON=python3.12
```

## 3. Check it works

```bash
make test
```

This builds the C++ part, runs its unit tests, then runs the Python tests. It takes about 2 to 3 minutes.
You should see, among the build output:

```text
ALL C++ TESTS PASSED
```

and at the end a line like:

```text
725 passed, 70 skipped, 116 deselected in 85.85s
```

The numbers can differ slightly; what matters is that nothing says `failed`. The *skipped* tests need URSim
(step 8 below) or are not relevant for one robot type. The *deselected* tests are the real-time tests: they
run separately (step 6).

## 4. Watch it: the playground

The playground opens the MuJoCo viewer: a UR5e arm, a moving conveyor belt and a part on it. The robot calibrates
its camera, finds the part, follows it on the moving belt, keeping the tool 10 cm above it.

```bash
make demo
```

A window opens. The text panel at the top left updates every frame. Close the window to stop. When it closes,
the terminal prints `viewer closed after N frames; last panel:` and the last panel.

The arm is always the UR5e. `--brand` picks which robot controller interface drives it: a simplified mock of
that brand's interface, in its own units and timing.

```bash
make demo ARGS="--brand fanuc"
```

```bash
make demo ARGS="--brand abb"
```

```bash
make demo ARGS="--brand ur"
```

```bash
make demo ARGS="--brand yaskawa"
```

```bash
make demo ARGS="--brand kuka --rsi engineered"
```

```bash
make demo ARGS="--brand kuka"
```

```bash
make demo ARGS="--brand comau"
```

The last two are **refused on purpose**: the panel shows `REFUSED: <reason>` and the robot does not move.
(KUKA with the default correction limits cannot follow a part that travels about 1 m along the belt (the panel shows the distance); the COMAU-like interface runs
at 0.4 ms, faster than the Python loop can answer.) A static-only interface is refused too:

```bash
make demo ARGS="--brand abb --mode static"
```

**Keys** (click the viewer window first so it has the focus):

| Key | What it does |
|---|---|
| ↑ / ↓ | move the part 1 cm along the belt |
| ← / → | move the part 1 cm across the belt |
| `=` / `-` | belt faster / slower (steps of 0.05 m/s) |
| `0` | stop the belt |
| `R` | put a new part at the start of the belt (after a stop this also happens by itself, 2 s of simulated time later) |

The mouse works as in any MuJoCo viewer: drag to turn the view, scroll to zoom.

The automatic restart after a stop is a simulation convenience. On a real robot cell, restarting after a stop is
an operator action.

**The panel** shows: the arm and the controller interface; the route (how the robot will be guided, or why it is
refused); what the controller receives each cycle, in its own units (e.g. mm and degrees for FANUC); missed
cycles and the brand's rule for them; the tracking error in mm; the status (look, approach, track, or STOPPED with
the reason); the belt speed; the hand-eye calibration error; the simulated time. If your computer is too slow to
keep up, it says `SLOWER THAN REAL TIME`.

On macOS the viewer needs MuJoCo's `mjpython` launcher. `make demo` (through `steps/10_full_sim_demo/play.sh`)
already does this for you. On Linux it runs with the normal Python.

## 5. Reproduce the numbers

Every step of the project has a script that recomputes its results (numbers, plots). This runs all of them and
then checks the key numbers against the expected ones:

```bash
make reproduce
```

It takes about 5 to 10 minutes on an idle machine (around 15 on a busy one). At the end you should see one line per step and a summary:

```text
PASS  01_transforms: 4/4 checked numbers agree
...
PASS  10_full_sim_demo: 3/3 checked numbers agree
ALL PASS
```

Lines starting with `info` show timing numbers (compute time, jitter). They depend on your machine and are never
checked.

`make reproduce` **overwrites the result files** in `steps/*/results/` with your run. To see what changed and to
go back to the committed results:

```bash
git status
```

```bash
git checkout -- steps
```

## 6. Real-time tests

Some tests check real deadlines (for example a robot that stops if an answer is more than 8 ms late). They only
pass on an **idle** machine: close other heavy programs first.

```bash
make test-realtime
```

It prints a note first, then runs these tests (about a minute). On a busy machine some of them fail **by design**:
a late answer counts as a missed cycle and the simulated robot stops. That is not a bug in the project.

## 7. Explore

The project web page (videos, plots, results) is published separately: its link is in the
"Web page" section of `README.md`.

Each step has its own folder in `steps/`, with a `README.md` (what was built, design choices, results) and a
`LEARN.md` (the idea in plain language, the math, the key lines of code). A good reading order is the numbering:

1. `steps/01_transforms`: poses, frames, the brands' rotation formats
2. `steps/02_kinematics`: UR5e forward and inverse kinematics
3. `steps/03_hand_eye`: hand-eye calibration (where is the camera on the robot)
4. `steps/04_static_guidance`: correct a taught path from one camera picture
5. `steps/05_trajectories`: smooth, time-limited motion
6. `steps/06_planning`: collision checking and path planning
7. `steps/07_dynamic_guidance`: following a part on a moving belt
8. `steps/08_realtime_cpp`: the same loop in C++, in real time
9. `steps/09_cross_brand` and `steps/09b_all_brands`: one interface for every robot brand
10. `steps/10_full_sim_demo`: everything together (the playground)

The code is in `core/`, `calib/`, `planning/`, `trajectories/`, `control/`, `robots/`, `sim/` and `cpp/`.

## 8. Optional extras

### URSim (Universal Robots' simulator, Docker)

This runs the step-9 tests against URSim. You need Docker Desktop (or Docker on Linux) running. The image
(`universalrobots/ursim_e-series`) is downloaded from Docker Hub on first use; it is not part of this repository.
On Apple Silicon it runs under emulation and needs a minute or two to boot.

```bash
bash steps/09_cross_brand/ursim.sh start
```

You should see `waiting for the dashboard server ...` and then `URSim up`.

```bash
bash steps/09_cross_brand/ursim.sh power
```

This powers the robot on and releases the brakes; it prints the robot mode. Now the URSim tests run too (fewer are
skipped): the basic ones in `make test`, the streaming and watchdog ones in `make test-realtime`. Check or stop it with:

```bash
bash steps/09_cross_brand/ursim.sh status
```

```bash
bash steps/09_cross_brand/ursim.sh stop
```

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `make setup` fails, or `python3 --version` shows 3.11 or older | Install Python 3.12+ and run `make setup PYTHON=python3.12`. |
| `make: command not found`, or the C++ build says no compiler (`c++`) | macOS: `xcode-select --install`. Ubuntu: `sudo apt install build-essential`. |
| `make demo` shows no window, or fails with a display / OpenGL error | The viewer needs a screen: it does not work over SSH without a display. Run it on the machine itself. On macOS always start it with `make demo` (it uses `mjpython`), not with plain `python`. |
| `make test-realtime` fails on a busy machine | Expected: these tests check real deadlines. Close heavy programs and run it again. `make test` is the stable set. |
| `git status` shows changed files in `steps/*/results/` | `make reproduce` rewrote them. Restore with `git checkout -- steps`. |
| Many tests are *skipped* | Normal. URSim tests skip when URSim is not running (section 8), and some contract tests skip for interfaces that don't stream. |
| The playground panel shows `STOPPED: target late` (e.g. FANUC) | Your computer answered one cycle too late, and this brand's rule is to stop on a missed cycle. Close heavy programs. The robot restarts with the next part. |

## 10. Uninstall

Everything lives inside the folder, including the Python environment (`.venv/`) and the C++ build
(`cpp/build/`). Nothing is installed system-wide. To remove it all, delete the folder:

```bash
cd ..
```

```bash
rm -rf robot-guidance-moving-line
```
