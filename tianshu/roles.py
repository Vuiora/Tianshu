"""U12. Simulated identical local bidders, shared decision every control tick."""

import numpy as np


class Exchange:
    def __init__(self, cfg, dt):
        self.dt = dt
        self.mode = cfg.get("roles", "off")
        self.limit = 0.9 * cfg["cap"]
        self.target = self.limit - cfg.get("guard", 0.12)
        self.mask = np.array(cfg.get("mask", [1] * 6))
        self.prev = None
        self.rate = np.zeros(6)
        self.alarm = np.zeros(6, bool)
        self.cool = np.zeros(6)
        self.log = []
        self.static = None
        self.horizon = cfg.get("horizon", 0.04)
        self.offers = np.array(cfg.get("offers", [1] * 6))
        self.delay = round(cfg.get("network_ms", 0) / 1000 / dt)
        self.queue = [np.zeros(6) for _ in range(self.delay)]

    def step(self, t, force, actual, e):
        if self.prev is None:
            self.prev = e
        self.rate += (e - self.prev - self.dt * self.rate) / (0.025 + self.dt)
        self.prev = e.copy()
        forecast = e + np.clip(self.horizon * self.rate, 0, 0.25)
        self.cool = np.where(forecast < self.target - 0.25, self.cool + self.dt, 0)
        self.alarm = (self.alarm & (self.cool < 0.08)) | (forecast >= self.target)
        # Each craft offers only a fraction of its own available headroom.
        # Cable tension limits how much further load it volunteers for.
        room = np.maximum(self.target - e, 0)
        willingness = np.clip((self.limit - actual) / 2, 0, 1) * np.clip(
            (10 - force) / 4, 0, 1
        )
        supply = np.minimum(1.8, room) * willingness * self.offers
        demand = np.maximum(e - self.target, 0) * self.mask * self.alarm
        x = np.zeros(6)
        if self.mode == "fixed":
            if self.static is None and t >= 4.4:
                # Freeze the pre-load ranking before the side disturbance.
                ready = supply.argmax()
                self.static = np.full(6, -0.2)
                self.static[ready] = 1.0
            if self.static is not None:
                x = self.static * min(demand.sum(), 1.8)
        elif self.mode == "auto":
            q = min(demand.sum(), supply.sum())
            if q > 0:
                x = q * (supply / supply.sum() - demand / demand.sum())
        elif self.mode != "off":
            raise ValueError(self.mode)
        self.queue.append(x)
        x = self.queue.pop(0)
        self.log.append([t, *e, *forecast, *self.alarm, *supply, *demand, *x, *actual])
        return x
