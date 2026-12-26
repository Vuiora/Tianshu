"""Dimensionless cusp normal form. Offline only. No sign/vehicle index in switching law."""

import numpy as np

from tianshu.roles import Exchange


class Cusp(Exchange):
    def __init__(self, cfg, dt):
        super().__init__(cfg, dt)
        self.cfg = cfg
        self.z = -1.0
        self.binary = -1.0
        self.gate = 0.0
        self.mac = []
        self.prev_e = None
        self.slope = np.zeros(6)
        self.buffer = np.zeros(6)
        self.path = [0.0] * round(cfg.get("order_ms", 0) / 1000 / dt)
        self.applied = 0.0

    def step(self, t, force, actual, e):
        if self.prev_e is None:
            self.prev_e = e
        self.slope += (e - self.prev_e - self.dt * self.slope) / (0.009 + self.dt)
        self.prev_e = e.copy()
        anticip = e + np.clip(0.045 * self.slope, 0, 0.35)
        pressure = np.clip((anticip - 20.65) / 0.4, 0, 1)
        a = 1.0 + 0.15 * np.clip(np.std(force) / 2, 0, 1)
        h = np.clip((anticip.max() - 20.82) * 4.5 + 0.22 * pressure.mean(), -1.4, 1.4)
        fold = 2 * (a / 3) ** 1.5
        if self.cfg["law"] in ("relay", "filtered"):
            if h > fold:
                self.binary = 1.0
            if h < -fold:
                self.binary = -1.0
            self.z = (
                self.z + (self.binary - self.z) * (1 - np.exp(-self.dt / 0.006))
                if self.cfg["law"] == "filtered"
                else self.binary
            )
        elif self.cfg["law"] == "cusp":
            for _ in range(2):
                self.z += 0.5 * self.dt / 0.006 * (h + a * self.z - self.z**3)
        else:
            raise ValueError(self.cfg["law"])
        self.gate = np.clip((self.z + 1.1) / 2.0, 0, 1)
        self.path.append(self.gate)
        self.applied = self.path.pop(0)
        lead = self.cfg.get("lead", 0.85) * self.delay * self.dt
        pred = e + np.clip(lead * self.slope, -0.10, 0.26) * self.gate
        if self.cfg.get("memory", 0):
            tau = self.cfg["memory"] * self.gate
            self.buffer = np.maximum(
                pred - self.target, self.buffer * np.exp(-self.dt / max(tau, 0.0001))
            )
            pred = np.where(
                self.buffer > 0.001, np.maximum(pred, self.target + self.buffer), pred
            )
        self.mac.append([t, self.z, self.gate, a, h, fold, *pred, *e, self.applied])
        return super().step(t, force, actual, pred)
