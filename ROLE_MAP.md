# Capability map — what a robot-guidance system needs

For each capability a robot-guidance system needs: what it means on a real line, how an engineer actually does it, and where this repo builds it.

| # | Capability | What it means on a real line | How it is worked out | Where in this repo |
|---|---|---|---|---|
| 1 | Kinematics, frames and transformations | The camera sees the part in *camera* frame; the robot moves in *base*/*user* frame. Every bug starts as a wrong frame, order or unit. | Name every pose `T_a_b`, compose so inner frames cancel, convert units only at the robot boundary, test with known poses. FK/IK to check a corrected target is reachable. | Steps 1, 2 |
| 2 | Calibration (implied by camera-on-robot) | You must know where the camera sits on the flange, or every correction is offset. | Move robot to many poses, observe a target, solve AX = XB; measure residual error vs number and spread of poses. | Step 3 |
| 3 | Static guidance (sensor-driven control) | The part is placed slightly differently each cycle; the taught path must follow it. | Measure part pose → compute offset vs reference → apply offset to the taught path in a user frame → check reachability, joint limits, singularity margin before sending. | Step 4 |
| 4 | Trajectory generation, motion optimization | Moves must be smooth (no jerk spikes), time-optimal within limits, and re-plannable mid-motion when the target changes. | Velocity/acceleration/jerk-limited profiles (trapezoid, S-curve), sync all joints, re-target from current state; compare with Ruckig. | Step 5 |
| 5 | Path planning, collision avoidance | Corrected paths must not hit fixtures, the part, or the robot itself. | Simple collision shapes, sampling planner (RRT-Connect) in joint space, shortcutting, deterministic seeds for reproducible results. | Step 6 |
| 6 | Dynamic guidance on moving lines | The part moves on a conveyor while vision is delayed (tens of ms) and noisy. | Timestamp images, use the robot pose at *capture* time, filter + predict (Kalman), run a fixed-rate loop with feedforward of conveyor speed; measure tracking error with/without latency compensation. | Step 7 |
| 7 | Real-time, closed-loop, low-latency, deterministic code | Controllers must answer every cycle (e.g. 4–8 ms) or the robot stops/faults. | C++: no allocation, locks or I/O in the loop; lock-free handover from the vision thread; absolute-time scheduling; measure jitter. | Step 8 |
| 8 | One abstraction across FANUC, ABB, KUKA, Yaskawa, Comau, UR | Each brand has its own pose format, units, language and streaming interface. The system needs one internal API. | Internal SI + quaternion representation; per-brand adapters with declared capabilities; same contract tests for every adapter. | Step 1c, Step 9 |
| 9 | Lab prototype → validated production | A feature is only done when it works on a customer line, repeatedly. | Replay tests from recorded data, acceptance metrics (mm / deg error, cycle time), CI on every change. | Ongoing (tests, CI, results/) |
| 10 | Code quality, testing, review, CI/CD, mentoring | One standard every change must meet, so others can build on it. | Tests per module, review checklist (frames, units, edge cases, RT safety), GitHub Actions. | Ongoing, review notes in each step README |
| 11 | Technical reference for hard customer cases | Sales/application engineers bring you "the robot is 3 mm off on line 2". | Systematic debugging: check calibration, frames, units, latency, in that order; explain clearly to non-experts. | "Pitfalls hit" in each step README |
| 12 | Nice-to-have: 3D vision / point clouds | The camera produces a point cloud; part pose comes from matching it to a CAD model. | (Overview level) registration, e.g. ICP; accuracy depends on calibration and viewpoint. | Steps 3–4 (simulated measurement) |

**How to use this file:** before each step, read its row — that's the capability the step adds. After each step, add one line to the step README: "This adds …".
