| Adapter | Interface | Units / rotation at the boundary | Streaming | Period | Clock owner | Stream target | Correction limits | Late replies allowed | Controller timestamp |
|---|---|---|---|---|---|---|---|---|---|
| MuJoCo UR5e (sim) | kinematic qpos write, lockstep | m, rad (SI); rotation vector | yes | 8 ms | pc | joints | - | - | no |
| ABB-like mock | socket messages, one target per message | mm; quaternion q1..q4 = (w, x, y, z); joints deg | no | - | pc | - | - | - | no |
| KUKA-RSI-like mock | RSI-like 4 ms correction loop, default object limits (+ PTP messages) [A] candidate | mm; A B C deg, R = Rz(A) Ry(B) Rx(C); joints deg | yes | 4 ms | robot | pose_correction | ±5 mm / ±5°, stop > 6 mm | 3 | yes |
| UR e-Series (URSim 5.26, emulated) | RTDE 500 Hz + URScript servoj / movej | m, rad; rotation vector (rx, ry, rz) | yes | 2 ms | robot | joints | - | 5 | yes |
