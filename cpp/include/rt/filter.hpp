// Constant-velocity Kalman filter and the jerk-limited PD smoother.
// Ports of control/tracking.py ConstantVelocityKF and JointSmoother (backend "simple").
#pragma once

#include <array>
#include <cmath>

#include "rt/geometry.hpp"

namespace rt {

// x = [p, v] of the part origin in base; z = measured p. Fused AT CAPTURE TIME;
// predict() is const: predicting to "now" never moves the state.
class ConstantVelocityKF {
public:
    ConstantVelocityKF(double sigma_meas = 0.5e-3, double accel_psd = 1e-4, double sigma_v0 = 0.5)
        : r_(sigma_meas * sigma_meas), q_(accel_psd), sv0_(sigma_v0) {}

    // false (ignored) if t is not newer than the state: out of order / duplicate.
    bool update(double t, const Vec3& z) {
        if (n_updates == 0) {
            x << z, Vec3::Zero();
            P.setZero();
            P.diagonal() << r_, r_, r_, sv0_ * sv0_, sv0_ * sv0_, sv0_ * sv0_;
            this->t = t;
            n_updates = 1;
            return true;
        }
        if (t <= this->t) return false;
        Mat6 F, Q;
        cv_matrices(t - this->t, q_, F, Q);
        const Vec6 xp = F * x;
        const Mat6 Pp = F * P * F.transpose() + Q;
        const Mat3 S = Pp.topLeftCorner<3, 3>() + r_ * Mat3::Identity();     // H P Hᵀ + R
        const Eigen::Matrix<double, 3, 6> HP = Pp.topRows<3>();
        const Eigen::Matrix<double, 6, 3> K = S.partialPivLu().solve(HP).transpose();  // P Hᵀ S⁻¹
        x = xp + K * (z - xp.head<3>());
        Mat6 IKH = Mat6::Identity();
        IKH.leftCols<3>() -= K;
        P = IKH * Pp * IKH.transpose() + r_ * K * K.transpose();  // Joseph form
        this->t = t;
        ++n_updates;
        return true;
    }

    // (p, v) at time t >= state time, without changing the filter. false = t before the state (clock bug).
    bool predict(double t, Vec3& p, Vec3& v) const {
        if (t < this->t - 1e-9) return false;
        const double dt = std::max(t - this->t, 0.0);
        p = x.head<3>() + dt * x.tail<3>();
        v = x.tail<3>();
        return true;
    }

    // F, Q of the constant-velocity model over dt (white-noise acceleration, PSD in m²/s³).
    static void cv_matrices(double dt, double accel_psd, Mat6& F, Mat6& Q) {
        F.setIdentity();
        F.topRightCorner<3, 3>() = dt * Mat3::Identity();
        Q.setZero();
        Q.topLeftCorner<3, 3>().diagonal().setConstant(dt * dt * dt / 3);
        Q.topRightCorner<3, 3>().diagonal().setConstant(dt * dt / 2);
        Q.bottomLeftCorner<3, 3>().diagonal().setConstant(dt * dt / 2);
        Q.bottomRightCorner<3, 3>().diagonal().setConstant(dt);
        Q *= accel_psd;
    }

    Vec6 x = Vec6::Zero();
    Mat6 P = Mat6::Zero();
    double t = 0.0;  // time of the state = capture time of the last fused image
    int n_updates = 0;

private:
    double r_, q_, sv0_;  // σ_meas², accel PSD, σ_v0
};

struct JointLimits {
    Vec6 v, a, j;  // rad/s, rad/s², rad/s³
};

struct JointState {
    Vec6 q = Vec6::Zero(), qd = Vec6::Zero(), qdd = Vec6::Zero();
};

// One cycle of the PD + feedforward tracker from the COMMANDED state, with
// |q̈| <= a, |Δq̈| <= j·dt and a jerk-aware |q̇| <= v. goal == nullptr: brake (q̇* = 0).
class JointSmoother {
public:
    JointSmoother(const JointLimits& L, double dt, double kp = 64.0, double kd = 16.0)
        : L_(L), dt_(dt), kp_(kp), kd_(kd) {}

    JointState step(const JointState& s, const JointState* goal) const {
        Vec6 a_des;
        if (goal == nullptr)
            a_des = -kd_ * s.qd;
        else
            a_des = kp_ * (goal->q - s.q) + kd_ * (goal->qd - s.qd) + goal->qdd;
        JointState out;
        const double dt = dt_;
        for (int i = 0; i < 6; ++i) {
            // After this cycle's a, ramping a to 0 at j adds a²/(2j) + a·dt/2 of speed:
            // keep a·dt + that <= v_max ∓ q̇  ->  a <= j(−1.5dt + sqrt(2.25dt² + 2(v ∓ q̇)/j)).
            const double hi = std::min(a_room(L_.v[i] - s.qd[i], L_.j[i]), L_.a[i]);
            const double lo = -std::min(a_room(L_.v[i] + s.qd[i], L_.j[i]), L_.a[i]);
            const double ad = std::min(std::max(a_des[i], lo), hi);
            const double jdt = L_.j[i] * dt;
            const double a = s.qdd[i] + std::min(std::max(ad - s.qdd[i], -jdt), jdt);  // jerk limit
            out.q[i] = s.q[i] + s.qd[i] * dt + 0.5 * a * dt * dt;
            out.qd[i] = s.qd[i] + a * dt;
            out.qdd[i] = a;
        }
        return out;
    }

    double dt() const { return dt_; }
    const JointLimits& limits() const { return L_; }

private:
    double a_room(double dv, double j) const {
        return j * (-1.5 * dt_ + std::sqrt(2.25 * dt_ * dt_ + 2 * std::max(dv, 0.0) / j));
    }
    JointLimits L_;
    double dt_, kp_, kd_;
};

}  // namespace rt
