// Fixed-size types, poses and quaternions for the real-time loop.
//
// Port of the parts of core/transforms.py the loop needs. Every type here is a
// fixed-size Eigen type: it lives on the stack or inside a preallocated object,
// never on the heap.
//
// Conventions (same as the Python): SI units; quaternions (w, x, y, z), Hamilton;
// Pose = T_parent_child with p_parent = R p_child + t. C++ does not carry the
// frame names at runtime (that would cost strings in the loop): they live in the
// variable names, e.g. T_base_flange * T_flange_camera -> T_base_camera.
#pragma once

#include <Eigen/Dense>
#include <cmath>

namespace rt {

using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat3 = Eigen::Matrix3d;
using Mat4 = Eigen::Matrix4d;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Quat = Eigen::Vector4d;  // (w, x, y, z), NOT Eigen::Quaterniond (which stores x, y, z, w)

constexpr double kPi = 3.14159265358979323846;

struct Pose {  // T_parent_child
    Mat3 R = Mat3::Identity();
    Vec3 t = Vec3::Zero();
};

// T_a_c = T_a_b * T_b_c (inner frames cancel; same as Pose.__matmul__).
inline Pose operator*(const Pose& ab, const Pose& bc) {
    Pose ac;
    ac.R = ab.R * bc.R;
    ac.t = ab.R * bc.t + ab.t;
    return ac;
}

// T_b_a from T_a_b, with R^T (exact for rotations).
inline Pose inverse(const Pose& ab) {
    Pose ba;
    ba.R = ab.R.transpose();
    ba.t = -(ba.R * ab.t);
    return ba;
}

inline Quat quat_normalize(const Quat& q) { return q / q.norm(); }

inline Quat quat_conjugate(const Quat& q) { return Quat(q[0], -q[1], -q[2], -q[3]); }

// Hamilton product q1 ⊗ q2 (q2 applied first).
inline Quat quat_multiply(const Quat& q1, const Quat& q2) {
    const double w1 = q1[0], w2 = q2[0];
    const Vec3 v1 = q1.tail<3>(), v2 = q2.tail<3>();
    Quat out;
    out[0] = w1 * w2 - v1.dot(v2);
    out.tail<3>() = w1 * v2 + w2 * v1 + v1.cross(v2);
    return out;
}

inline Mat3 quat_to_matrix(const Quat& q_in) {
    const Quat q = quat_normalize(q_in);
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    Mat3 R;
    R << 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
         2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
         2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y);
    return R;
}

// Shepperd's method: compute the largest of 4w², 4x², 4y², 4z² first (never near 0).
inline Quat matrix_to_quat(const Mat3& R) {
    const double trace = R(0, 0) + R(1, 1) + R(2, 2);
    const double cand[4] = {trace, R(0, 0), R(1, 1), R(2, 2)};
    int k = 0;
    for (int i = 1; i < 4; ++i)
        if (cand[i] > cand[k]) k = i;  // first max, like np.argmax
    Quat q;
    if (k == 0) {
        const double s = 2.0 * std::sqrt(1.0 + trace);
        q << s / 4, (R(2, 1) - R(1, 2)) / s, (R(0, 2) - R(2, 0)) / s, (R(1, 0) - R(0, 1)) / s;
    } else if (k == 1) {
        const double s = 2.0 * std::sqrt(1.0 + R(0, 0) - R(1, 1) - R(2, 2));
        q << (R(2, 1) - R(1, 2)) / s, s / 4, (R(0, 1) + R(1, 0)) / s, (R(0, 2) + R(2, 0)) / s;
    } else if (k == 2) {
        const double s = 2.0 * std::sqrt(1.0 - R(0, 0) + R(1, 1) - R(2, 2));
        q << (R(0, 2) - R(2, 0)) / s, (R(0, 1) + R(1, 0)) / s, s / 4, (R(1, 2) + R(2, 1)) / s;
    } else {
        const double s = 2.0 * std::sqrt(1.0 - R(0, 0) - R(1, 1) + R(2, 2));
        q << (R(1, 0) - R(0, 1)) / s, (R(0, 2) + R(2, 0)) / s, (R(1, 2) + R(2, 1)) / s, s / 4;
    }
    return quat_normalize(q);
}

constexpr double kSmallAngle = 1e-6;

// exp map: rotation vector (rad) -> unit quaternion.
inline Quat rotvec_to_quat(const Vec3& r) {
    const double theta = r.norm();
    const double k = theta < kSmallAngle ? 0.5 - theta * theta / 48.0 : std::sin(theta / 2.0) / theta;
    Quat q;
    q[0] = std::cos(theta / 2.0);
    q.tail<3>() = k * r;
    return q;
}

// log map: unit quaternion -> rotation vector, shortest turn (θ <= π).
inline Vec3 quat_to_rotvec(const Quat& q_in) {
    Quat q = quat_normalize(q_in);
    if (q[0] < 0.0) q = -q;
    const double w = q[0];
    const Vec3 v = q.tail<3>();
    const double s = v.norm();
    if (s < kSmallAngle) return (2.0 / w) * v;
    const double theta = 2.0 * std::atan2(s, w);  // atan2, not acos: accurate near θ = 0
    return (theta / s) * v;
}

// R at fraction s from R0 to R1 along the shortest SLERP (pose_interpolate(...).R).
inline Mat3 slerp_rotation(const Mat3& R0, const Mat3& R1, double s) {
    const Quat q0 = quat_normalize(matrix_to_quat(R0));
    const Vec3 r = quat_to_rotvec(quat_multiply(quat_conjugate(q0), quat_normalize(matrix_to_quat(R1))));
    return quat_to_matrix(quat_normalize(quat_multiply(q0, rotvec_to_quat(s * r))));
}

}  // namespace rt
