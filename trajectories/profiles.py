"""1-D time-optimal motion profiles: trapezoidal (v, a limited) and S-curve (v, a, j limited).

Every profile is stored the same way: a start state (p0, v0) and a list of
segments (dt, a_start, jerk). Inside a segment the jerk is constant, so
    a(tau) = a_k + j tau
    v(tau) = v_k + a_k tau + j tau^2 / 2
    p(tau) = p_k + v_k tau + a_k tau^2 / 2 + j tau^3 / 6
Position and velocity are integrated across segments (always continuous).
Acceleration is continuous for the S-curve; the trapezoid has jerk = 0 and lets
a_start jump between segments (that jump is the "infinite jerk" the S-curve removes).

Both profiles end AT REST at p1. Units: SI (m or rad, /s, /s^2, /s^3).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Profile1D:
    """Piecewise constant-jerk motion from (p0, v0) to p_end at rest."""
    p0: float
    v0: float
    p_end: float
    segments: tuple  # ((dt, a_start, jerk), ...), dt > 0

    @property
    def duration(self) -> float:
        return float(sum(s[0] for s in self.segments))

    def _knots(self):
        """Start time, position and velocity of each segment (integrated, not re-derived)."""
        t, p, v = [0.0], [self.p0], [self.v0]
        for dt, a, j in self.segments:
            p.append(p[-1] + v[-1] * dt + a * dt**2 / 2 + j * dt**3 / 6)
            v.append(v[-1] + a * dt + j * dt**2 / 2)
            t.append(t[-1] + dt)
        return np.array(t), np.array(p), np.array(v)

    def sample(self, t):
        """(p, v, a, j) at times t (scalar or array). Before 0: start state; from the end on: p_end at rest."""
        t = np.asarray(t, float)
        p, v, a, j = (np.zeros_like(t) for _ in range(4))
        if self.segments:
            tk, pk, vk = self._knots()
            ak = np.array([s[1] for s in self.segments])
            jk = np.array([s[2] for s in self.segments])
            k = np.clip(np.searchsorted(tk, t, side="right") - 1, 0, len(self.segments) - 1)
            tau = np.clip(t - tk[k], 0.0, None)
            j = jk[k]
            a = ak[k] + j * tau
            v = vk[k] + ak[k] * tau + j * tau**2 / 2
            p = pk[k] + vk[k] * tau + ak[k] * tau**2 / 2 + j * tau**3 / 6
        before, after = t < 0.0, t >= self.duration
        p = np.where(before, self.p0, np.where(after, self.p_end, p))
        v = np.where(before, self.v0, np.where(after, 0.0, v))
        a = np.where(before | after, 0.0, a)
        j = np.where(before | after, 0.0, j)
        return p, v, a, j


def _profile(p0, v0, p1, parts) -> Profile1D:
    # Drop zero-length segments (float noise can make them tiny negatives).
    segs = tuple((float(dt), float(a), float(j)) for dt, a, j in parts if dt > 1e-15)
    return Profile1D(float(p0), float(v0), float(p1), segs)


def trapezoid(p0: float, p1: float, v_max: float, a_max: float, v0: float = 0.0) -> Profile1D:
    """Time-optimal (v_max, a_max) move from (p0, v0) to p1 at rest. Trapezoid or triangle.

    v0 is the current velocity (re-targeting). If it points away from p1, or the
    robot cannot stop before p1 even braking at a_max, brake to rest first and
    then come back. If |v0| > v_max (limits were lowered, or a stretched sync
    profile), the first ramp brings the speed DOWN to v_max at a_max.
    """
    if v_max <= 0 or a_max <= 0:
        raise ValueError("v_max and a_max must be > 0")
    a, parts = a_max, []
    p, v = p0, v0
    d_stop = v * abs(v) / (2 * a)  # signed distance needed to brake to rest
    if v != 0.0 and (v * (p1 - p) < 0 or abs(d_stop) > abs(p1 - p)):
        parts.append((abs(v) / a, -np.sign(v) * a, 0.0))  # brake to rest first
        p, v = p + d_stop, 0.0
    dist = abs(p1 - p)
    if dist > 0.0:
        s, u0 = np.sign(p1 - p), abs(v)  # here v is zero or already toward p1
        # Peak speed: a triangle (no cruise) if v_max is never reached.
        vp = min(v_max, np.sqrt(a * dist + u0**2 / 2))
        d_ramps = abs(vp**2 - u0**2) / (2 * a) + vp**2 / (2 * a)
        parts += [(abs(vp - u0) / a, s * np.sign(vp - u0) * a, 0.0),
                  (max(dist - d_ramps, 0.0) / vp, 0.0, 0.0),
                  (vp / a, -s * a, 0.0)]
    return _profile(p0, v0, p1, parts)


def trapezoid_with_duration(p0: float, p1: float, v_max: float, a_max: float, T: float,
                            v0: float = 0.0, iters: int = 60) -> Profile1D:
    """Same move, stretched to last exactly T >= the time-optimal duration (for joint sync).

    Lowers the cruise speed cap (bisection; the duration falls monotonically as
    the cap rises), then pads any leftover (< 1e-12 s, or a move that cannot be
    slowed, e.g. a pure brake) with a hold at the end.
    """
    fast = trapezoid(p0, p1, v_max, a_max, v0)
    if T < fast.duration - 1e-12:
        raise ValueError(f"T = {T} s is shorter than the minimum {fast.duration} s")
    prof, lo, hi = fast, 0.0, v_max
    if T > fast.duration:
        for _ in range(iters):
            mid = (lo + hi) / 2
            cand = trapezoid(p0, p1, mid, a_max, v0)
            if cand.duration > T:
                lo = mid
            else:
                hi, prof = mid, cand
    pad = T - prof.duration
    return Profile1D(prof.p0, prof.v0, prof.p_end, prof.segments + (((pad, 0.0, 0.0),) if pad > 1e-15 else ()))


def scurve(p0: float, p1: float, v_max: float, a_max: float, j_max: float) -> Profile1D:
    """Time-optimal jerk-limited move from rest at p0 to rest at p1 (7 segments, some may vanish).

    Accelerating 0 -> v takes T_acc(v) = 2 Tj + Ta and covers v T_acc / 2, with
      Tj = a/j, Ta = v/a - a/j   if a_max is reached (v >= a^2/j),
      Tj = sqrt(v/j), Ta = 0     otherwise.
    Accel + decel cover v T_acc(v). If that exceeds the distance, v_max is never
    reached: solve v T_acc(v) = dist in closed form for the peak speed.
    """
    if v_max <= 0 or a_max <= 0 or j_max <= 0:
        raise ValueError("v_max, a_max and j_max must be > 0")
    a, j, dist = a_max, j_max, abs(p1 - p0)
    if dist == 0.0:
        return _profile(p0, 0.0, p1, [])

    def t_acc(v):  # (Tj, Ta) to go 0 -> v
        return (a / j, v / a - a / j) if v * j >= a * a else (np.sqrt(v / j), 0.0)

    v = v_max
    Tj, Ta = t_acc(v)
    if v * (2 * Tj + Ta) > dist:  # v_max not reached
        v = (-a * a / j + np.sqrt((a * a / j) ** 2 + 4 * a * dist)) / 2  # a_max reached
        if v * j < a * a:  # a_max not reached either
            v = np.cbrt(j * dist**2 / 4)
        Tj, Ta = t_acc(v)
    Tv = max(dist - v * (2 * Tj + Ta), 0.0) / v
    s, ap = np.sign(p1 - p0), j * Tj  # peak acceleration (<= a_max)
    parts = [(Tj, 0.0, s * j), (Ta, s * ap, 0.0), (Tj, s * ap, -s * j), (Tv, 0.0, 0.0),
             (Tj, 0.0, -s * j), (Ta, -s * ap, 0.0), (Tj, -s * ap, s * j)]
    return _profile(p0, 0.0, p1, parts)
