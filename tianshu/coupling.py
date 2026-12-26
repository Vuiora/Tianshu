"""Offline transverse feedback. N, m, s. Ring edges have symmetric action and reaction."""

import numpy as np


class Ring:
    def __init__(self, s):
        self.local = np.asarray(s.get("local", 0))
        self.edge = s.get("edge", 0)
        self.common = s.get("common", 0)
        self.scale = s.get("scale", 0.05)
        self.delay = s.get("delay", 0)
        self.period = s.get("period", 1)
        self.enabled = s.get("mask", [1] * 6)
        self.packet = np.zeros(6)
        self.store = []

    def step(self, x, deck):
        current = len(self.store)
        self.store.append(x.copy())
        if current >= self.delay and (current - self.delay) % self.period == 0:
            self.packet = self.store[current - self.delay]
        # Relative velocity of i and i+1 at the shared sampling epoch.
        err = self.packet - np.roll(self.packet, -1)

        def limited(v, b):
            return v if self.scale == 0 else b * np.tanh(v / b)

        q = self.edge * limited(err, 0.4 * self.scale) * self.enabled
        pair = np.roll(q, 1) - q
        extra = -self.local * limited(x, self.scale) - self.common * limited(
            deck, self.scale
        )
        return extra, pair
