# Step 10: brand -> outcome (20 trials per supported route, seed 0)

Arm = UR5e for every row; the brand is the controller INTERFACE (mock). Refusals come from `select_route` before anything moves.
Misses = robot cycles in which our reply was later than the period (wall clock): counted, and a stop only under the brand's rule.

| Brand | Mode | Interface | Outcome | Final error mean / max (mm) | Final error mean / max (deg) | Misses | Loop time per tick | Wall time |
|---|---|---|---|---|---|---|---|---|
| sim | stream | kinematic qpos write, lockstep | 20/20 reached | 1.11 / 1.74 | 0.166 / 0.215 | 0 | 8 ms period: median 1.54, p99 1.94, max 2.19 ms (budget p99 2.20 ms) | 13.5 s |
| fanuc | stream | Stream Motion-like 8 ms absolute joint targets (+ messages) | 20/20 reached | 1.11 / 1.74 | 0.166 / 0.215 | 0 | 8 ms period: median 1.51, p99 1.85, max 5.97 ms (budget worst 6.50 ms) | 13.6 s |
| abb | stream | EGM-like 4 ms position guidance (+ messages) | 20/20 reached | 1.11 / 1.78 | 0.166 / 0.213 | 2 | 4 ms period: median 2.19, p99 2.60, max 4.18 ms (budget p99 3.10 ms) | 40.0 s |
| yaskawa | stream | IncrementMove-like 4 ms Cartesian increments [A] | 20/20 reached | 1.12 / 1.78 | 0.166 / 0.213 | 4 | 4 ms period: median 2.24, p99 2.76, max 6.52 ms (budget p99 3.10 ms) | 43.7 s |
| kuka (RSI engineered [A]) | stream | RSI-like 4 ms correction loop, engineered object limits (+ PTP messages) [A] candidate | 20/20 reached | 1.13 / 1.78 | 0.166 / 0.213 | 16 | 4 ms period: median 2.22, p99 2.77, max 13.06 ms (budget p99 3.10 ms) | 41.3 s |
| kuka (RSI default) | stream | RSI-like 4 ms correction loop, default object limits (+ PTP messages) [A] candidate | REFUSED: KUKA-RSI-like mock: corrections limited to ±5 mm per axis (configured default limits, RSI-like 4 ms correction loop, default object limits (+ PTP messages) [A] candidate); the part travels 751.096 mm: tracking needs absolute targets | - | - | - | - | 0.0 s |
| ur | stream | RTDE-like 2 ms clock, servoj t = 4 ms setpoints, lookahead 48 ms (modelled as a delay [A]) + movej | 20/20 reached | 1.16 / 1.87 | 0.165 / 0.211 | 5 | 4 ms period: median 2.22, p99 2.75, max 5.83 ms (budget p99 3.10 ms) | 35.7 s |
| comau | stream | Open Controller-like 0.4 ms joint targets [A] candidate | REFUSED: COMAU-Open-Controller-like mock: 0.4 ms cycle is shorter than 1 x our loop budget (5.5 ms): cycles would miss; needs a faster loop (the step-8 C++ loop: 0.1 ms) | - | - | - | - | 0.0 s |
| fanuc | static | socket messaging (R648-like), one position register per message | REFUSED: FANUC-messaging-like mock static-only (socket messaging (R648-like), one position register per message): moving-line tracking needs a streaming interface | - | - | - | - | 0.0 s |
| abb | static | socket messages, one target per message | REFUSED: ABB-like mock static-only (socket messages, one target per message): moving-line tracking needs a streaming interface | - | - | - | - | 0.0 s |
| kuka | static | EKI-like XML messages (asynchronous, not real-time) | REFUSED: KUKA-EKI-like mock static-only (EKI-like XML messages (asynchronous, not real-time)): moving-line tracking needs a streaming interface | - | - | - | - | 0.0 s |
| yaskawa | static | MotoPlus/Ethernet-like messages (MOVJ / MOVL) | REFUSED: Yaskawa-MotoPlus-like mock static-only (MotoPlus/Ethernet-like messages (MOVJ / MOVL)): moving-line tracking needs a streaming interface | - | - | - | - | 0.0 s |
| comau | static | PDL2 socket messages (POS / JNTP) | REFUSED: COMAU-PDL2-like mock static-only (PDL2 socket messages (POS / JNTP)): moving-line tracking needs a streaming interface | - | - | - | - | 0.0 s |
