// The 125 Hz tracking loop core, mode "full" of control/tracking.py:
// capture-time pose -> Kalman (fused at capture time) -> prediction to the command
// time -> IK closest -> goal checks -> velocity + acceleration feedforward ->
// jerk-limited smoother -> braking-path check (joint limits) -> setpoint.
//
// Scope vs the Python: no collision model (the capsule model + clearance scan of
// step 6/7 stays in Python), no "naive"/"capture" modes, no Ruckig backend.
// The joint-limit braking guarantee IS ported (brake table + exact brake path).
//
// Real-time rules: everything is sized at construction (fixed-size Eigen, std::array);
// step() does no heap allocation, takes no lock, does no I/O and is bounded
// (at most max_brake_steps smoother steps). Stop reasons are an enum, not strings.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>

#include "rt/filter.hpp"
#include "rt/ur5e.hpp"

namespace rt {

// One processed image: part in the camera at t_capture, delivered at t_arrival,
// with the robot flange pose AT t_capture (stamped by the vision side).
struct Measurement {
    double t_capture = 0.0, t_arrival = 0.0;
    Pose T_camera_part, T_base_flange;
};

enum class Status : int { Waiting = 0, Tracking = 1, Stopped = 2 };

// Same order as control/rt_replay.py REASONS.
enum class Reason : int {
    None = 0,
    VisionLost = 1,
    OutOfReach = 2,
    GoalOutsideLimits = 3,
    GoalNearSingularity = 4,
    GoalJump = 5,
    FeedforwardTooFast = 6,
    JointLimitAhead = 7,
    BrakeNoConverge = 8,
    ClockOffset = 9,  // C++ only (Python raises instead)
    Watchdog = 10,    // C++ only: the loop missed its deadline N times in a row (rt_loop)
};

struct TrackerConfig {
    Pose T_part_tool, T_flange_camera, T_flange_tool;
    DH dh = ur5e_dh();
    std::array<double, 6> lo{}, hi{};  // joint position limits (rad)
    JointLimits limits;
    double dt = 0.008;
    double sigma_meas = 0.5e-3, accel_psd = 1e-4, rot_smoothing = 0.2;
    int min_updates = 3;
    double max_meas_age = 0.3, max_goal_step = 0.1, ff_speed_fraction = 0.9, command_latency = 0.0;
    Vec3 sing_thresholds = Vec3(0.05, std::sin(5 * kPi / 180), std::sin(5 * kPi / 180));  // shoulder, elbow, wrist
};

struct Setpoint {
    JointState s;  // to be reached at t + dt
    Status status;
    Reason reason;
};

class Tracker {
public:
    static constexpr int kMaxMeasPerTick = 16;
    static constexpr int kBrakeTableN = 16;

    Tracker(const TrackerConfig& cfg, const Vec6& q0)
        : cfg_(cfg), smoother_(cfg.limits, cfg.dt), kf_(cfg.sigma_meas, cfg.accel_psd),
          max_brake_steps_(static_cast<int>(std::lround(2.0 / cfg.dt))),  // 2 s (250 ticks at 8 ms)
          T_flange_tool_inv_(inverse(cfg.T_flange_tool)) {
        state_.q = q0;
        build_brake_table();
    }

    // One control cycle at time t with the measurements that arrived since the last one.
    Setpoint step(double t, const Measurement* meas, int n_meas) {
        // More than kMaxMeasPerTick: keep the NEWEST (the last ones in arrival order; newer data
        // is worth more) and count the rest. rt_loop never hits this: it pops at most 16 per tick
        // and leaves the rest in the ring for the next tick.
        if (n_meas > kMaxMeasPerTick) {
            dropped_meas_ += static_cast<std::size_t>(n_meas - kMaxMeasPerTick);
            meas += n_meas - kMaxMeasPerTick;
            n_meas = kMaxMeasPerTick;
        }
        // Fuse in capture-time order (insertion sort of indices: tiny n, no allocation).
        std::array<int, kMaxMeasPerTick> idx;
        const int n = n_meas;
        for (int i = 0; i < n; ++i) {
            int k = i;
            while (k > 0 && meas[idx[k - 1]].t_capture > meas[i].t_capture) { idx[k] = idx[k - 1]; --k; }
            idx[k] = i;
        }
        for (int i = 0; i < n; ++i) ingest(meas[idx[i]]);

        if (status_ == Status::Stopped || kf_.n_updates < cfg_.min_updates) return brake();
        if (t - t_last_capture_ > cfg_.max_meas_age) return stop(Reason::VisionLost);
        status_ = Status::Tracking;

        // 1. Part at the command time (pure prediction from the capture-time state).
        Vec3 p, v;
        if (!kf_.predict(t + cfg_.command_latency, p, v)) return stop(Reason::ClockOffset);
        Pose T_base_part;
        T_base_part.R = R_part_;
        T_base_part.t = p;
        // 2. Tool target, 3. IK closest to the COMMANDED joints.
        const Pose T_base_flange_goal = (T_base_part * cfg_.T_part_tool) * T_flange_tool_inv_;
        JointState goal;
        if (!ik_closest(T_base_flange_goal, state_.q, cfg_.dh, goal.q)) return stop(Reason::OutOfReach);
        const Reason r = check_goal(goal.q);
        if (r != Reason::None) return stop(r);
        // 4. Feedforward: q̇* = J⁻¹ [v; 0], q̈* by finite difference along q̇*.
        if (v.cwiseAbs().maxCoeff() > 0.0) {
            Vec6 twist;
            twist << v, Vec3::Zero();
            goal.qd = jacobian(goal.q, cfg_.dh).partialPivLu().solve(twist);
            for (int i = 0; i < 6; ++i)
                if (std::abs(goal.qd[i]) > cfg_.ff_speed_fraction * cfg_.limits.v[i]) return stop(Reason::FeedforwardTooFast);
            const Vec6 qd_next = jacobian(goal.q + cfg_.dt * goal.qd, cfg_.dh).partialPivLu().solve(twist);
            goal.qdd = (qd_next - goal.qd) / cfg_.dt;
        }
        // 5. Smooth step from the commanded state; accept only if braking from it is safe.
        const JointState next = smoother_.step(state_, &goal);
        const Reason rb = check_brake(next);
        if (rb != Reason::None) return stop(rb);  // brake from the previous (checked) state
        state_ = next;
        q_goal_prev_ = goal.q;
        has_goal_prev_ = true;
        return Setpoint{state_, status_, Reason::None};
    }

    const ConstantVelocityKF& kf() const { return kf_; }
    const JointState& state() const { return state_; }
    Status status() const { return status_; }
    std::size_t dropped_measurements() const { return dropped_meas_; }
    // External fault (e.g. the loop watchdog): stop tracking and brake from the next tick on.
    void fault(Reason r) {
        if (status_ != Status::Stopped) {
            status_ = Status::Stopped;
            reason_ = r;
        }
    }
    Reason reason() const { return reason_; }

private:
    void ingest(const Measurement& m) {
        if (has_capture_ && m.t_capture <= t_last_capture_) return;  // stale: a newer image is in
        const Pose T_base_part = (m.T_base_flange * cfg_.T_flange_camera) * m.T_camera_part;
        t_last_capture_ = m.t_capture;
        has_capture_ = true;
        kf_.update(m.t_capture, T_base_part.t);
        if (!has_R_) {
            R_part_ = T_base_part.R;
            has_R_ = true;
        } else {  // constant-orientation part: light SLERP average of the measured rotations
            R_part_ = slerp_rotation(R_part_, T_base_part.R, cfg_.rot_smoothing);
        }
    }

    Setpoint brake() {
        state_ = smoother_.step(state_, nullptr);
        return Setpoint{state_, status_, reason_};
    }

    Setpoint stop(Reason r) {
        if (status_ != Status::Stopped) {
            status_ = Status::Stopped;
            reason_ = r;
        }
        return brake();
    }

    Reason check_goal(const Vec6& q) const {
        for (int i = 0; i < 6; ++i)
            if (q[i] < cfg_.lo[i] || q[i] > cfg_.hi[i]) return Reason::GoalOutsideLimits;
        const Vec3 m = singularity_margins(q, cfg_.dh);
        for (int i = 0; i < 3; ++i)
            if (m[i] < cfg_.sing_thresholds[i]) return Reason::GoalNearSingularity;
        if (has_goal_prev_ && (q - q_goal_prev_).cwiseAbs().maxCoeff() > cfg_.max_goal_step) return Reason::GoalJump;
        return Reason::None;
    }

    // D[k][i]: braking distance of joint i from q̇ = (k/16)·v_max, q̈ = +a_max (+1 mrad). Startup only.
    void build_brake_table() {
        for (int k = 0; k <= kBrakeTableN; ++k) {
            JointState s;
            s.qd = (static_cast<double>(k) / kBrakeTableN) * cfg_.limits.v;
            s.qdd = cfg_.limits.a;
            for (int n = 0; n < max_brake_steps_; ++n) s = smoother_.step(s, nullptr);
            for (int i = 0; i < 6; ++i) brake_table_[k][i] = std::abs(s.q[i]) + 1e-3;
        }
    }

    // Is a stop braking from s inside the joint limits? Fast path: every joint farther from
    // its limits than its tabulated braking bound. Else: simulate the exact brake.
    Reason check_brake(const JointState& s) const {
        bool limits_ok = true;
        for (int i = 0; i < 6 && limits_ok; ++i) {
            const double f = std::abs(s.qd[i]) / cfg_.limits.v[i] * kBrakeTableN - 1e-9;
            const int k = std::min(static_cast<int>(std::ceil(f)), kBrakeTableN);
            const double bound = brake_table_[k][i];
            limits_ok = (s.q[i] - cfg_.lo[i] > bound) && (cfg_.hi[i] - s.q[i] > bound);
        }
        if (limits_ok) return Reason::None;
        JointState b = s;
        bool violated = false, converged = false;
        for (int n = 0; n < max_brake_steps_; ++n) {  // same sample set as TrackingController._brake_path
            for (int i = 0; i < 6; ++i)
                violated |= (b.q[i] < cfg_.lo[i] + 1e-5) || (b.q[i] > cfg_.hi[i] - 1e-5);
            if (b.qd.cwiseAbs().maxCoeff() < 1e-4 && b.qdd.cwiseAbs().maxCoeff() < 1e-3) { converged = true; break; }
            b = smoother_.step(b, nullptr);
        }
        if (!converged) return Reason::BrakeNoConverge;
        return violated ? Reason::JointLimitAhead : Reason::None;
    }

    TrackerConfig cfg_;
    JointSmoother smoother_;
    ConstantVelocityKF kf_;
    int max_brake_steps_;
    Pose T_flange_tool_inv_;
    JointState state_;
    Mat3 R_part_ = Mat3::Identity();
    bool has_R_ = false, has_capture_ = false, has_goal_prev_ = false;
    double t_last_capture_ = 0.0;
    Vec6 q_goal_prev_ = Vec6::Zero();
    Status status_ = Status::Waiting;
    Reason reason_ = Reason::None;
    std::size_t dropped_meas_ = 0;
    std::array<std::array<double, 6>, kBrakeTableN + 1> brake_table_{};
};

}  // namespace rt
