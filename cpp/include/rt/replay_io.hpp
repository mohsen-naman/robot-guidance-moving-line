// Replay file I/O (startup and shutdown only: allocates and does I/O freely).
// Format: written by control/rt_replay.py write_replay(), text, %.17g (exact doubles).
#pragma once

#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "rt/tracker.hpp"

namespace rt {

struct ReplayTick {
    double t = 0.0;
    int first = 0, n = 0;  // measurements [first, first + n) arrive before this tick
};

struct Replay {
    TrackerConfig cfg;
    Vec6 q0 = Vec6::Zero();
    std::vector<ReplayTick> ticks;
    std::vector<Measurement> meas;  // in tick (= arrival) order
};

namespace detail {
inline void expect(std::istream& in, const char* key) {
    std::string k;
    if (!(in >> k) || k != key) throw std::runtime_error(std::string("replay: expected '") + key + "', got '" + k + "'");
}
template <class V>
inline void read_n(std::istream& in, const char* key, V& v, int n) {
    expect(in, key);
    for (int i = 0; i < n; ++i)
        if (!(in >> v[i])) throw std::runtime_error(std::string("replay: bad value for ") + key);
}
inline double read1(std::istream& in, const char* key) {
    double x[1];
    read_n(in, key, x, 1);
    return x[0];
}
inline void read_pose(std::istream& in, Pose& T) {  // R row-major (9), t (3)
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) in >> T.R(r, c);
    in >> T.t[0] >> T.t[1] >> T.t[2];
}
inline void read_pose_key(std::istream& in, const char* key, Pose& T) {
    expect(in, key);
    read_pose(in, T);
}
}  // namespace detail

inline Replay load_replay(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    using namespace detail;
    Replay r;
    TrackerConfig& c = r.cfg;
    if (read1(in, "rt_replay") != 1) throw std::runtime_error("replay: unsupported version");
    c.dt = read1(in, "dt");
    read_n(in, "q0", r.q0, 6);
    read_pose_key(in, "T_part_tool", c.T_part_tool);
    read_pose_key(in, "T_flange_camera", c.T_flange_camera);
    read_pose_key(in, "T_flange_tool", c.T_flange_tool);
    read_n(in, "dh_d", c.dh.d, 6);
    read_n(in, "dh_a", c.dh.a, 6);
    read_n(in, "dh_alpha", c.dh.alpha, 6);
    read_n(in, "joint_lo", c.lo, 6);
    read_n(in, "joint_hi", c.hi, 6);
    read_n(in, "v_max", c.limits.v, 6);
    read_n(in, "a_max", c.limits.a, 6);
    read_n(in, "j_max", c.limits.j, 6);
    c.sigma_meas = read1(in, "sigma_meas");
    c.accel_psd = read1(in, "accel_psd");
    c.rot_smoothing = read1(in, "rot_smoothing");
    c.min_updates = static_cast<int>(read1(in, "min_updates"));
    c.max_meas_age = read1(in, "max_meas_age");
    c.max_goal_step = read1(in, "max_goal_step");
    c.ff_speed_fraction = read1(in, "ff_speed_fraction");
    c.command_latency = read1(in, "command_latency");
    read_n(in, "sing_thresholds", c.sing_thresholds, 3);
    const int n_ticks = static_cast<int>(read1(in, "ticks"));
    r.ticks.resize(n_ticks);
    for (auto& tk : r.ticks) {
        expect(in, "tick");
        in >> tk.t >> tk.n;
        tk.first = static_cast<int>(r.meas.size());
        for (int i = 0; i < tk.n; ++i) {
            Measurement m;
            expect(in, "meas");
            in >> m.t_capture >> m.t_arrival;
            read_pose(in, m.T_camera_part);
            read_pose(in, m.T_base_flange);
            r.meas.push_back(m);
        }
    }
    if (!in) throw std::runtime_error("replay: truncated file " + path);
    return r;
}

}  // namespace rt
