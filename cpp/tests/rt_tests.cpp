// Assert-based unit tests of the C++ loop core (no framework). Built WITHOUT NDEBUG and
// with EIGEN_RUNTIME_NO_MALLOC, so Eigen itself asserts if it ever allocates in the loop.
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

#include "rt/alloc_counter.hpp"
#include "rt/spsc.hpp"
#include "rt/tracker.hpp"

using namespace rt;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                        \
        }                                                                        \
    } while (0)

static Vec6 q_nominal() {
    Vec6 q;
    q << 0.3, -1.2, 1.5, -1.9, -1.4, 0.2;  // away from every singularity
    return q;
}

static void test_rotations() {
    std::mt19937 g(1);
    std::uniform_real_distribution<double> u(-3.0, 3.0);
    for (int i = 0; i < 200; ++i) {
        const Vec3 r(u(g), u(g), u(g));
        const Mat3 R = quat_to_matrix(rotvec_to_quat(r));
        CHECK((R.transpose() * R - Mat3::Identity()).norm() < 1e-12);
        CHECK((quat_to_matrix(matrix_to_quat(R)) - R).norm() < 1e-12);
        const Mat3 R1 = quat_to_matrix(rotvec_to_quat(Vec3(u(g), u(g), u(g))));
        CHECK((slerp_rotation(R, R1, 0.0) - R).norm() < 1e-12);
        CHECK((slerp_rotation(R, R1, 1.0) - R1).norm() < 1e-9);
    }
    std::puts("ok rotations");
}

static void test_kinematics() {
    const DH dh = ur5e_dh();
    std::mt19937 g(2);
    std::uniform_real_distribution<double> u(-3.0, 3.0);
    int checked = 0;
    for (int i = 0; i < 500; ++i) {
        Vec6 q;
        for (int j = 0; j < 6; ++j) q[j] = u(g);
        const Vec3 m = singularity_margins(q, dh);
        if (m.minCoeff() < 0.05) continue;
        Vec6 q_ik;
        CHECK(ik_closest(fk(q, dh), q + Vec6::Constant(0.01), dh, q_ik));
        CHECK((q_ik - q).cwiseAbs().maxCoeff() < 1e-9);  // closest branch = the one we came from
        // Jacobian vs finite differences of the flange position.
        const Mat6 J = jacobian(q, dh);
        for (int j = 0; j < 6; ++j) {
            Vec6 dq = Vec6::Zero();
            dq[j] = 1e-7;
            const Vec3 v = (fk(q + dq, dh).t - fk(q - dq, dh).t) / 2e-7;
            CHECK((J.block<3, 1>(0, j) - v).norm() < 1e-6);
        }
        ++checked;
    }
    CHECK(checked > 100);
    std::puts("ok kinematics (FK/IK round trip, Jacobian)");
}

static void test_kalman() {
    ConstantVelocityKF kf(0.5e-3, 1e-4);
    const Vec3 p0(0.5, -0.3, 0.1), v(0.0, 0.2, 0.0);
    for (int k = 0; k < 60; ++k) {
        const double t = 0.003 + 0.05 * k;
        CHECK(kf.update(t, p0 + t * v));
    }
    CHECK(!kf.update(kf.t, p0));  // duplicate / out of order: ignored
    const Vec6 x_before = kf.x;
    Vec3 p, vel;
    CHECK(kf.predict(kf.t + 0.1, p, vel));
    CHECK((kf.x - x_before).norm() == 0.0);  // predict is pure
    CHECK((vel - v).norm() < 1e-3);
    CHECK((p - (p0 + (kf.t + 0.1) * v)).norm() < 1e-4);
    CHECK(!kf.predict(kf.t - 0.01, p, vel));  // before the state: refused (clock bug)
    std::puts("ok kalman");
}

static void test_smoother_limits() {
    JointLimits L{Vec6::Constant(1.57), Vec6::Constant(4.0), Vec6::Constant(40.0)};
    JointSmoother sm(L, 0.008);
    JointState s, goal;
    goal.q = Vec6::Constant(2.0);  // big step: all limits saturate
    for (int k = 0; k < 1000; ++k) {
        const JointState n = sm.step(s, &goal);
        CHECK((n.qd.cwiseAbs().array() <= L.v.array() + 1e-9).all());
        CHECK((n.qdd.cwiseAbs().array() <= L.a.array() + 1e-9).all());
        CHECK(((n.qdd - s.qdd).cwiseAbs().array() <= L.j.array() * 0.008 + 1e-9).all());
        s = n;
    }
    CHECK((s.q - goal.q).cwiseAbs().maxCoeff() < 1e-3);
    for (int k = 0; k < 300; ++k) s = sm.step(s, nullptr);  // brake
    CHECK(s.qd.cwiseAbs().maxCoeff() < 1e-4);
    std::puts("ok smoother limits");
}

// A part moving at 0.05 m/s in front of the robot, noise-free, captured at 20 Hz,
// delivered 80 ms late. Measurements are built BEFORE the loop.
struct Scenario {
    TrackerConfig cfg;
    Vec6 q0;
    std::vector<Measurement> meas;
};

static Scenario make_scenario(double duration) {
    Scenario sc;
    TrackerConfig& c = sc.cfg;
    c.T_flange_tool.t = Vec3(0, 0, 0.10);
    c.T_flange_camera.R = quat_to_matrix(rotvec_to_quat(Vec3(0.05, -0.1, 1.5)));
    c.T_flange_camera.t = Vec3(0.03, -0.07, 0.05);
    c.T_part_tool.R = quat_to_matrix(rotvec_to_quat(Vec3(kPi, 0, 0)));
    c.T_part_tool.t = Vec3(0, 0, 0.10);
    c.lo.fill(-2 * kPi);
    c.hi.fill(2 * kPi);
    c.limits = JointLimits{Vec6::Constant(1.57), (Vec6() << 4, 4, 4, 8, 8, 8).finished(),
                           (Vec6() << 40, 40, 40, 80, 80, 80).finished()};
    sc.q0 = q_nominal();
    const Pose T_base_part0 = fk(sc.q0, c.dh) * c.T_flange_tool * inverse(c.T_part_tool);
    const Vec3 v(0.0, 0.05, 0.0);
    const Pose T_base_flange = fk(sc.q0, c.dh);  // any pose: the vision side stamps it
    for (double t_c = 0.003; t_c + 0.08 < duration; t_c += 0.05) {
        Pose T_base_part = T_base_part0;
        T_base_part.t += t_c * v;
        Measurement m;
        m.t_capture = t_c;
        m.t_arrival = t_c + 0.08;
        m.T_base_flange = T_base_flange;
        m.T_camera_part = inverse(T_base_flange * c.T_flange_camera) * T_base_part;
        sc.meas.push_back(m);
    }
    return sc;
}

static void test_tracking_without_allocation() {
    const double dt = 0.008, duration = 3.0;
    const Scenario sc = make_scenario(duration);
    Tracker tr(sc.cfg, sc.q0);
    const Pose T_base_part0 = fk(sc.q0, sc.cfg.dh) * sc.cfg.T_flange_tool * inverse(sc.cfg.T_part_tool);

    // The counter must see a real allocation, or "0 in the loop" proves nothing.
    const std::size_t a_probe = thread_alloc_count();
    int* volatile probe = new int(1);
    delete probe;
    CHECK(thread_alloc_count() - a_probe == 1);

    const int n_ticks = static_cast<int>(duration / dt);
    std::size_t next_meas = 0;
    double err = 0.0;
    const std::size_t a0 = thread_alloc_count();
    Eigen::internal::set_is_malloc_allowed(false);  // Eigen asserts on any heap use from here
    for (int k = 0; k < n_ticks; ++k) {
        const double t = k * dt;
        std::size_t first = next_meas;
        while (next_meas < sc.meas.size() && sc.meas[next_meas].t_arrival <= t) ++next_meas;
        const Setpoint sp = tr.step(t, sc.meas.data() + first, static_cast<int>(next_meas - first));
        if (t > 2.0) {  // tool vs the true moving target at t + dt
            const Vec3 tool = (fk(sp.s.q, sc.cfg.dh) * sc.cfg.T_flange_tool).t;
            Vec3 target = (T_base_part0 * sc.cfg.T_part_tool).t;
            target += (t + dt) * Vec3(0.0, 0.05, 0.0);
            err = std::max(err, (tool - target).norm());
        }
    }
    Eigen::internal::set_is_malloc_allowed(true);
    CHECK(thread_alloc_count() - a0 == 0);
    CHECK(tr.status() == Status::Tracking);
    CHECK(err < 1e-4);  // noise-free: prediction + feedforward leave < 0.1 mm
    std::printf("ok tracking: %d ticks, 0 allocations, max error after 2 s %.4f mm\n", n_ticks, err * 1e3);
}

static void test_joint_limit_stop() {
    Scenario sc = make_scenario(4.0);
    // Joint-1 direction of this motion (from J⁻¹ v): put its limit 0.05 rad ahead.
    const Mat6 J = jacobian(sc.q0, sc.cfg.dh);
    const Vec6 qd = J.partialPivLu().solve((Vec6() << 0, 0.05, 0, 0, 0, 0).finished());
    if (qd[0] > 0) sc.cfg.hi[0] = sc.q0[0] + 0.05;
    else sc.cfg.lo[0] = sc.q0[0] - 0.05;
    Tracker tr(sc.cfg, sc.q0);
    std::size_t next_meas = 0;
    double q1_max_excursion = 0.0;
    const std::size_t a0 = thread_alloc_count();
    Eigen::internal::set_is_malloc_allowed(false);  // the stop + brake-path code runs here too
    for (int k = 0; k < 500; ++k) {
        const double t = k * 0.008;
        std::size_t first = next_meas;
        while (next_meas < sc.meas.size() && sc.meas[next_meas].t_arrival <= t) ++next_meas;
        const Setpoint sp = tr.step(t, sc.meas.data() + first, static_cast<int>(next_meas - first));
        q1_max_excursion = std::max(q1_max_excursion, std::abs(sp.s.q[0] - sc.q0[0]));
    }
    Eigen::internal::set_is_malloc_allowed(true);
    CHECK(thread_alloc_count() - a0 == 0);
    CHECK(tr.status() == Status::Stopped);
    CHECK(tr.reason() == Reason::JointLimitAhead);
    CHECK(q1_max_excursion < 0.05);  // braked BEFORE the limit
    CHECK(tr.state().qd.cwiseAbs().maxCoeff() < 1e-3);
    std::printf("ok joint-limit stop: max joint-1 travel %.4f rad < 0.05 rad limit, 0 allocations\n",
                q1_max_excursion);
}

static void test_measurement_cap_keeps_newest() {
    // 20 measurements in one tick: the tracker keeps the newest 16 and counts 4 dropped.
    const Scenario sc = make_scenario(2.0);
    CHECK(sc.meas.size() >= 20);
    Tracker tr(sc.cfg, sc.q0);
    tr.step(10.0, sc.meas.data(), 20);
    CHECK(tr.dropped_measurements() == 4);
    CHECK(tr.kf().n_updates == 16);
    CHECK(tr.kf().t == sc.meas[19].t_capture);  // the newest one was fused
    std::puts("ok measurement cap: newest 16 kept, 4 counted as dropped");
}

static void test_spsc_threads() {
    static SpscRing<long, 8> ring;  // tiny ring: forces full/empty races
    const long N = 1000000;
    std::thread prod([] {
        for (long i = 0; i < N;)
            if (ring.push(i)) ++i;
    });
    long expect = 0, x;
    while (expect < N)
        if (ring.pop(x)) {
            CHECK(x == expect);  // in order, no loss, no duplicate
            ++expect;
        }
    prod.join();
    CHECK(!ring.pop(x));
    std::puts("ok spsc: 1e6 items in order through an 8-slot ring");
}

int main() {
    test_rotations();
    test_kinematics();
    test_kalman();
    test_smoother_limits();
    test_tracking_without_allocation();
    test_joint_limit_stop();
    test_measurement_cap_keeps_newest();
    test_spsc_threads();
    std::puts("ALL C++ TESTS PASSED");
    return 0;
}
