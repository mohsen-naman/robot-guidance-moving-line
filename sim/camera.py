"""Simulated robot-mounted camera that measures the pose of a calibration target.

No rendering, no images: a real 3D camera (or a 2D camera + checkerboard + PnP)
ends up giving T_camera_target, so we simulate that output directly, with
ground truth + Gaussian noise.

Frames:
- "base"   : robot base (core.ur5e).
- "flange" : robot flange.
- "camera" : camera optical frame (z along the optical axis, out of the lens).
- "target" : calibration target (fixed in the cell). Set target_frame="part"
             to measure a part instead (step 4): same chain, same noise.

Truth chain:  T_camera_target = (T_base_flange @ T_flange_camera)^-1 @ T_base_target

Noise model (applied in the camera frame, independent per axis):
- rotation:    R_meas = exp(n_r) @ R_true,  n_r ~ N(0, sigma_rot^2 I3)  (rad)
- translation: t_meas = t_true + n_t,       n_t ~ N(0, sigma_trans^2 I3) (m)
Defaults 0.5 mm and 0.1 deg per axis: the order of magnitude of a good
industrial 3D camera estimating a target pose at ~0.4 m. Real noise is
anisotropic (depth z is worse than x/y); we keep it isotropic for clarity.
"""

from dataclasses import dataclass, field

import numpy as np

from core.transforms import Pose, rotvec_to_matrix

SIGMA_TRANS_DEFAULT = 0.5e-3           # m, per axis
SIGMA_ROT_DEFAULT = np.radians(0.1)    # rad, per axis


@dataclass
class SimCamera:
    """Eye-in-hand camera: observe(T_base_flange) -> noisy T_camera_target.

    T_flange_camera and T_base_target are the GROUND TRUTH, unknown to the
    calibration code; only observe() outputs are passed to the solver.
    """
    T_flange_camera: Pose
    T_base_target: Pose
    sigma_trans: float = SIGMA_TRANS_DEFAULT
    sigma_rot: float = SIGMA_ROT_DEFAULT
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    target_frame: str = "target"

    def __post_init__(self):
        if (self.T_flange_camera.parent, self.T_flange_camera.child) != ("flange", "camera"):
            raise ValueError(f"expected T_flange_camera, got T_{self.T_flange_camera.parent}_{self.T_flange_camera.child}")
        if (self.T_base_target.parent, self.T_base_target.child) != ("base", self.target_frame):
            raise ValueError(f"expected T_base_{self.target_frame}, got T_{self.T_base_target.parent}_{self.T_base_target.child}")
        if not (self.sigma_trans >= 0.0 and self.sigma_rot >= 0.0):
            raise ValueError("noise sigmas must be >= 0")

    def true_T_camera_target(self, T_base_flange: Pose) -> Pose:
        # Pose.@ checks the inner frames: base<-flange<-camera, then camera<-base<-target.
        T_base_camera = T_base_flange @ self.T_flange_camera
        return T_base_camera.inv() @ self.T_base_target

    def observe(self, T_base_flange: Pose) -> Pose:
        """Noisy measurement of the target pose in the camera frame.

        Raises ValueError if the target is behind the camera (z <= 0): a real
        camera returns nothing there, and silently feeding such a view to the
        solver hides a pose-planning bug.
        """
        T = self.true_T_camera_target(T_base_flange)
        if T.t[2] <= 0.0:
            raise ValueError(f"target behind the camera (z = {T.t[2]:.3f} m): not observable")
        n_r = self.rng.normal(0.0, self.sigma_rot, 3)
        n_t = self.rng.normal(0.0, self.sigma_trans, 3)
        return Pose(rotvec_to_matrix(n_r) @ T.R, T.t + n_t, "camera", self.target_frame)
