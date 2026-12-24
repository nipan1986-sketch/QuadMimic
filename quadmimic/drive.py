"""Optional, simulation-only joint drive. One instance per episode."""

from collections import deque

import numpy as np

from .contract import HZ, SUBSTEPS


class Drive:
    def __init__(self, *, kp, kd, lower, upper, alpha=1.0, delay_ms=0, step_limit=None):
        if (
            not np.isfinite([kp, kd, alpha, delay_ms]).all()
            or kp <= 0
            or kd < 0
            or not 0 < alpha <= 1
        ):
            raise ValueError("Invalid PD/filter settings")
        ticks = delay_ms * HZ * SUBSTEPS / 1000
        if not 0 <= ticks <= HZ * SUBSTEPS or not ticks.is_integer():
            raise ValueError("Delay must be an integer number of physics ticks up to 1 s")
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        if (
            self.lower.shape != (12,)
            or self.upper.shape != (12,)
            or not np.isfinite([self.lower, self.upper]).all()
            or np.any(self.lower >= self.upper)
        ):
            raise ValueError("Expected 12 ordered send bounds")
        if step_limit is not None and (not np.isfinite(step_limit) or step_limit <= 0):
            raise ValueError("Invalid target slew")
        self.kp, self.kd, self.alpha, self.step_limit = kp, kd, alpha, step_limit
        self.delay_ticks = int(ticks)
        self.pending = deque()
        self.sent = self.request = self.raw = None
        self.frames = self.ticks = self.outside = self.limited = self.saturated = 0
        self.peak_excess = self.peak_delta = self.peak_tau = self.tau_sq = self.dq_sq = 0.0

    def command(self, target):
        target = np.asarray(target, dtype=float)
        if target.shape != (12,) or not np.isfinite(target).all():
            raise ValueError("Invalid drive target")
        excess = float(np.max(np.maximum(self.lower - target, target - self.upper)))
        self.outside += int(excess > 0)
        self.peak_excess = max(self.peak_excess, excess)
        if self.raw is not None:
            self.peak_delta = max(self.peak_delta, float(np.max(abs(target - self.raw))))
        self.frames += 1
        self.raw = target.copy()
        self.request = None

    def tick(self, q, dq, effort):
        if self.raw is None:
            raise ValueError("Missing policy command")
        if self.sent is None:
            # Seed the transport from the initial pose, including side-down starts.
            self.sent = np.clip(q, self.lower, self.upper)
            self.pending.extend([self.sent] * self.delay_ticks)
            self.previous = self.sent
        if self.request is None:
            self.request = self.raw
            if self.step_limit is not None:
                delta = self.raw - self.previous
                self.limited += int(np.max(abs(delta)) > self.step_limit)
                self.request = self.previous + np.clip(delta, -self.step_limit, self.step_limit)
            self.previous = self.request
        self.pending.append(self.request)
        clamped = np.clip(self.pending.popleft(), self.lower, self.upper)
        self.sent = self.alpha * clamped + (1 - self.alpha) * self.sent
        raw_tau = self.kp * (self.sent - q) - self.kd * dq
        tau = np.clip(raw_tau, -effort, effort)
        self.saturated += int(np.count_nonzero(abs(raw_tau) >= effort))
        self.ticks += 1
        self.peak_tau = max(self.peak_tau, float(np.max(abs(tau))))
        self.tau_sq += float(tau @ tau)
        self.dq_sq += float(dq @ dq)
        return self.sent, tau

    def metrics(self):
        n = 12 * self.ticks
        return {
            "policy_frames": self.frames,
            "physics_ticks": self.ticks,
            "outside_frames": self.outside,
            "peak_excess_rad": self.peak_excess,
            "slew_frames": self.limited,
            "max_target_delta_rad": self.peak_delta,
            "torque_peak_nm": self.peak_tau,
            "saturation_fraction": self.saturated / n if n else None,
            "torque_rms_nm": (self.tau_sq / n) ** 0.5 if n else None,
            "dq_rms": (self.dq_sq / n) ** 0.5 if n else None,
        }
