# Notices

The code in this repository is MIT-licensed (see `LICENSE`), except for the third-party parts below,
which keep their own licenses.

## Third-party components

| Path | What | Source | License |
|---|---|---|---|
| `robots/ur5e/` | UR5e MJCF model and meshes, unmodified | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e), commit `fb36886b3023db08c198264e1e9956ab202c3e3b` (see `robots/ur5e/SOURCE.txt`) | BSD-3-Clause, Copyright 2018 ROS Industrial Consortium (`robots/ur5e/LICENSE`) |
| `cpp/third_party/eigen/` | Eigen 3.4.0 headers, unmodified (tests, docs, `unsupported/` removed) | <https://gitlab.com/libeigen/eigen> (see `cpp/third_party/eigen/SOURCE.txt`) | MPL-2.0 (`COPYING.MPL2`); a few files carry BSD / MINPACK / Apache notices (`COPYING.README`) |

Python dependencies (NumPy, SciPy, Matplotlib, Pillow, MuJoCo, pytest, and optionally OpenCV, Ruckig,
CMake) are installed by pip and are not included in this repository.

## Trademarks

FANUC, ABB, KUKA, Yaskawa, COMAU and Universal Robots (UR, URSim, PolyScope) are trademarks of their
respective owners. They are used only to name the public robot interfaces that the adapters imitate.

## Brand adapters are mocks

The brand adapters in `robots/` (`*_mock.py`, `brand_mock.py`) are simplified "-like" mocks written for
this project from public documentation and stated assumptions (tagged `[A]` in the code). They are not
vendor software, do not use vendor libraries, and have not been validated on real robot controllers.

## URSim

URSim is Universal Robots' simulator software. It is **not** included here. `steps/09_cross_brand/ursim.sh`
only starts the public Docker image (`universalrobots/ursim_e-series`), which you pull from Docker Hub
under Universal Robots' own terms.

## Results

All results are from simulation. This project is not affiliated with or endorsed by any company or robot
vendor.
