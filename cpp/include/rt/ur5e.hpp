// UR5e kinematics for the loop: FK, closed-form IK (closest branch), Jacobian,
// singularity margins. A line-by-line port of core/ur5e.py (same formulas, same
// branch order), so the replay test can compare it with the Python to 1e-9.
// No heap: the up-to-8 IK solutions go into a std::array on the stack.
#pragma once

#include <array>
#include <cmath>

#include "rt/geometry.hpp"

namespace rt {

struct DH {  // standard DH: link i-1 -> i = Rz(θ) Tz(d) Tx(a) Rx(α)
    std::array<double, 6> d{}, a{}, alpha{};
};

inline DH ur5e_dh() {
    return DH{{0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996},
              {0.0, -0.425, -0.3922, 0.0, 0.0, 0.0},
              {kPi / 2, 0.0, 0.0, kPi / 2, -kPi / 2, 0.0}};
}

constexpr double kJointRange = 2 * kPi;  // UR joints turn ±360° (core.ur5e.JOINT_LIMITS)

inline Mat4 dh_link(double theta, double d, double a, double alpha) {
    const double ct = std::cos(theta), st = std::sin(theta), ca = std::cos(alpha), sa = std::sin(alpha);
    Mat4 T;
    T << ct, -st * ca, st * sa, a * ct,
         st, ct * ca, -ct * sa, a * st,
         0.0, sa, ca, d,
         0.0, 0.0, 0.0, 1.0;
    return T;
}

// frames[i] = T_0_i (0 = base, 6 = flange).
inline void fk_frames(const Vec6& q, const DH& dh, std::array<Mat4, 7>& frames) {
    frames[0].setIdentity();
    for (int i = 0; i < 6; ++i) frames[i + 1] = frames[i] * dh_link(q[i], dh.d[i], dh.a[i], dh.alpha[i]);
}

inline Pose fk(const Vec6& q, const DH& dh) {  // T_base_flange
    std::array<Mat4, 7> f;
    fk_frames(q, dh, f);
    Pose T;
    T.R = f[6].topLeftCorner<3, 3>();
    T.t = f[6].topRightCorner<3, 1>();
    return T;
}

// 6x6 geometric Jacobian of the flange in base: [v; ω] = J q̇.
inline Mat6 jacobian(const Vec6& q, const DH& dh) {
    std::array<Mat4, 7> f;
    fk_frames(q, dh, f);
    const Vec3 p_e = f[6].topRightCorner<3, 1>();
    Mat6 J;
    for (int i = 0; i < 6; ++i) {
        const Vec3 z = f[i].block<3, 1>(0, 2), p = f[i].topRightCorner<3, 1>();
        J.block<3, 1>(0, i) = z.cross(p_e - p);
        J.block<3, 1>(3, i) = z;
    }
    return J;
}

// (shoulder |ρ| in m, elbow |sin θ3|, wrist |sin θ5|): 0 exactly at the singularity.
inline Vec3 singularity_margins(const Vec6& q, const DH& dh) {
    const double a2 = dh.a[1], a3 = dh.a[2], d5 = dh.d[4];
    const double rho = a2 * std::cos(q[1]) + a3 * std::cos(q[1] + q[2]) + d5 * std::sin(q[1] + q[2] + q[3]);
    return Vec3(std::abs(rho), std::abs(std::sin(q[2])), std::abs(std::sin(q[4])));
}

// [-π, π), with Python's floored modulo.
inline double wrap_angle(double x) {
    double r = std::fmod(x + kPi, 2 * kPi);
    if (r < 0) r += 2 * kPi;
    return r - kPi;
}

constexpr double kAcosTol = 1e-9;
constexpr double kWristSingTol = 1e-6;

// acos with the boundary band of core.ur5e._safe_acos; false = out of reach.
inline bool safe_acos(double c, double& out) {
    if (std::abs(c) > 1.0 + kAcosTol) return false;
    out = std::acos(std::min(1.0, std::max(-1.0, c)));
    return true;
}

// All closed-form IK solutions of T_base_flange (Hawkins 2013), same order as ik_all.
// Returns the number of distinct solutions written to sols (0 = unreachable).
inline int ik_all(const Pose& T06, const DH& dh, double q6_free, std::array<Vec6, 8>& sols) {
    const double d1 = dh.d[0], d4 = dh.d[3], d5 = dh.d[4], d6 = dh.d[5], a2 = dh.a[1], a3 = dh.a[2];
    const Vec3 p05 = T06.R * Vec3(0.0, 0.0, -d6) + T06.t;  // wrist centre
    const double r = std::hypot(p05[0], p05[1]);
    if (r < 1e-12) return 0;  // shoulder singularity
    const double psi = std::atan2(p05[1], p05[0]);
    double phi;
    if (!safe_acos(d4 / r, phi)) return 0;  // inside the d4 shoulder cylinder

    std::array<Vec6, 8> raw;
    int n_raw = 0;
    Mat4 T06m = Mat4::Identity();
    T06m.topLeftCorner<3, 3>() = T06.R;
    T06m.topRightCorner<3, 1>() = T06.t;
    for (int s1 : {+1, -1}) {
        const double th1 = psi + s1 * phi + kPi / 2, c1 = std::cos(th1), sn1 = std::sin(th1);
        double th5_abs;
        if (!safe_acos((T06.t[0] * sn1 - T06.t[1] * c1 - d4) / d6, th5_abs)) continue;
        const bool wrist_singular = std::abs(std::sin(th5_abs)) < kWristSingTol;
        if (wrist_singular) th5_abs = th5_abs < kPi / 2 ? 0.0 : kPi;
        const int n5 = wrist_singular ? 1 : 2;
        for (int i5 = 0; i5 < n5; ++i5) {
            const double th5 = (i5 == 0 ? 1.0 : -1.0) * th5_abs, sin5 = std::sin(th5);
            double th6 = q6_free;
            if (!wrist_singular) {
                const Vec3 v = T06.R.transpose() * Vec3(sn1, -c1, 0.0);
                th6 = std::atan2(-v[1] / sin5, v[0] / sin5);
            }
            const Mat4 T01 = dh_link(th1, d1, 0.0, dh.alpha[0]);
            const Mat4 T46 = dh_link(th5, d5, 0.0, dh.alpha[4]) * dh_link(th6, d6, 0.0, dh.alpha[5]);
            const Mat4 T14 = T01.inverse() * T06m * T46.inverse();
            const Eigen::Vector4d p13 = T14 * Eigen::Vector4d(0.0, -d4, 0.0, 1.0);
            const double px = p13[0], py = p13[1];
            double th3_abs;
            if (!safe_acos((px * px + py * py - a2 * a2 - a3 * a3) / (2 * a2 * a3), th3_abs)) continue;
            for (int s3 : {+1, -1}) {
                const double th3 = s3 * th3_abs;
                const double th2 = std::atan2(py, px) - std::atan2(a3 * std::sin(th3), a2 + a3 * std::cos(th3));
                const double th234 = std::atan2(T14(1, 0), T14(0, 0));
                const double th4 = th234 - th2 - th3;
                Vec6& q = raw[n_raw++];
                q << th1, th2, th3, th4, th5, th6;
                for (int j = 0; j < 6; ++j) q[j] = wrap_angle(q[j]);
            }
        }
    }
    int n = 0;  // drop coincident branches (boundaries)
    for (int i = 0; i < n_raw; ++i) {
        bool dup = false;
        for (int k = 0; k < n && !dup; ++k) {
            double m = 0.0;
            for (int j = 0; j < 6; ++j) m = std::max(m, std::abs(wrap_angle(raw[i][j] - sols[k][j])));
            dup = m < 1e-9;
        }
        if (!dup) sols[n++] = raw[i];
    }
    return n;
}

// Each joint shifted by k·2π to be closest to q_ref, inside ±2π (core.ur5e._unwrap_towards).
inline Vec6 unwrap_towards(const Vec6& q, const Vec6& q_ref) {
    Vec6 out;
    for (int j = 0; j < 6; ++j) {
        double x = q_ref[j] + wrap_angle(q[j] - q_ref[j]);
        if (x > kJointRange) x -= 2 * kPi;
        if (x < -kJointRange) x += 2 * kPi;
        out[j] = x;
    }
    return out;
}

// The IK solution of T_base_flange closest to q_current (∞-norm, ties by 2-norm). false = unreachable.
inline bool ik_closest(const Pose& T_base_flange, const Vec6& q_current, const DH& dh, Vec6& q_out) {
    std::array<Vec6, 8> sols;
    const int n = ik_all(T_base_flange, dh, q_current[5], sols);
    if (n == 0) return false;
    double best = 0.0;
    for (int i = 0; i < n; ++i) {
        const Vec6 q = unwrap_towards(sols[i], q_current);
        const Vec6 dq = q - q_current;
        const double cost = dq.cwiseAbs().maxCoeff() + 1e-6 * dq.norm();
        if (i == 0 || cost < best) {
            best = cost;
            q_out = q;
        }
    }
    return true;
}

}  // namespace rt
