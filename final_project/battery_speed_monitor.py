from collections import deque
from time import monotonic

import numpy as np


def trapmf(x, limits):
    a, b, c, d = limits
    if x < a or x > d:
        return 0.0
    if x < b:
        return (x - a) / (b - a)
    if x <= c:
        return 1.0
    return (d - x) / (d - c)


SPEED = np.linspace(0, 50, 501)
CONSERVE = np.array([trapmf(x, (0, 0, 10, 20)) for x in SPEED])
NORMAL = np.array([trapmf(x, (12, 23, 27, 38)) for x in SPEED])
SPORT = np.array([trapmf(x, (30, 42, 50, 50)) for x in SPEED])


class BatterySpeedLimiter:
    def __init__(self, window_seconds=3.0):
        self.window_seconds = window_seconds
        self.errors = deque()

    def update(self, battery_voltage, line_error):
        now = monotonic()
        self.errors.append((now, min(abs(line_error), 1.0)))

        while now - self.errors[0][0] > self.window_seconds:
            self.errors.popleft()

        difficulty = 100 * sum(error for _, error in self.errors) / len(self.errors)

        voltage = min(8.4, max(6.0, battery_voltage))
        low = trapmf(voltage, (6.0, 6.0, 6.6, 7.0))
        medium = trapmf(voltage, (6.6, 7.2, 7.2, 7.8))
        full = trapmf(voltage, (7.4, 7.9, 8.4, 8.4))

        easy = trapmf(difficulty, (0, 0, 25, 60))
        hard = trapmf(difficulty, (40, 75, 100, 100))

        # Mamdani AND = min, OR = max
        sport_strength = min(full, easy)
        normal_strength = max(medium, hard)
        conserve_strength = low

        combined = np.maximum.reduce([
            np.minimum(CONSERVE, conserve_strength),
            np.minimum(NORMAL, normal_strength),
            np.minimum(SPORT, sport_strength),
        ])

        # Centroid defuzzification
        speed_cap = float(np.dot(SPEED, combined) / combined.sum())
        return speed_cap, difficulty