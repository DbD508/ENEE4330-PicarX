#!/usr/bin/env python3
"""
ENEE 4330 - Final Project, part B.1
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Torque-vectored Fuzzy Line Tracking for the PiCar-X
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Dickhut, Davey
Prichard, Austin

Mamdani Type-1 FIS in Python.

Modifications from fuzzy_line_fis_v2.py:
  1. Recasts sensor readings as a 3D Cartesian vector (dL, dM, dR) using
     true Euclidean magnitude ||d||_2 and continuous centroid direction.
  2. Implements a generalized N-input Mamdani FIS for the 3D torque-vectored
     rule base (Rules 1-8 from Rules_Section_Draft.tex plus symmetric and
     line-recovery completions) outputting steering angle, left motor power,
     and right motor power.
  3. Replaces single-tick prev_dark memory with a short directional lookback
     for normal tracking and sticky corner/loss regime latching so transition
     rules (Rules 1-4) persist until the line is reacquired.
  4. Fixes opposing PiCar-X rear motor polarity, clamps PWM to [-100, 100],
     restores calibration contrast checks, and extends the simulator with a
     differential torque-vectoring yaw term.

Usage:
  python3 fuzzy_line_following.py                        # laptop: worked examples, corner tests, figures
  sudo python3 fuzzy_line_following.py --calibrate       # PiCar-X: record white/black readings
  sudo python3 fuzzy_line_following.py --robot           # PiCar-X: 3D torque-vectored FIS (default)
  sudo python3 fuzzy_line_following.py --robot --v2      # PiCar-X: v2 fuzzy tracking for comparison
  sudo python3 fuzzy_line_following.py --robot --v1      # PiCar-X: v1 behaviour for comparison
  sudo python3 fuzzy_line_following.py --robot --crisp   # PiCar-X: stock style crisp tracking
  sudo python3 fuzzy_line_following.py --robot --power 25
  python3 fuzzy_line_following.py --plot-log line_log.csv
"""
import argparse
from collections import deque
import csv
import json
import os
import time

import numpy as np


# ================================================================ Hardware Config
MOTOR_LEFT_ID = 1        # Motor channel for left rear motor
MOTOR_RIGHT_ID = 2       # Motor channel for right rear motor
LEFT_FORWARD_SIGN = 1    # Opposing rear motor mounts on PiCar-X require opposite
RIGHT_FORWARD_SIGN = -1  # signs for forward travel; verify with wheels off ground!

# Reference speed ratios (relative to PWR_NORMAL = 1.0x base_power)
PWR_HARD = 100.0
PWR_NORMAL = 50.0
PWR_SLOW = 25.0
PWR_REV_SLOW = -25.0
PWR_NORMAL_REV = -50.0
PWR_HARD_REV = -100.0


def set_tank_motors(px, left_pw, right_pw):
    """Set left and right motor powers (%) with clamping and hardware polarity."""
    if px is None:
        return
    left_cmd = float(np.clip(left_pw, -100.0, 100.0)) * LEFT_FORWARD_SIGN
    right_cmd = float(np.clip(right_pw, -100.0, 100.0)) * RIGHT_FORWARD_SIGN
    px.set_motor_speed(MOTOR_LEFT_ID, left_cmd)
    px.set_motor_speed(MOTOR_RIGHT_ID, right_cmd)


# ================================================================ Step 1: Mamdani Core
def trapmf(x, p):
    """Trapezoidal membership function, p = [a, b, c, d]."""
    a, b, c, d = p
    x = np.asarray(x, float)
    y = np.zeros_like(x)
    if b > a:                                   # rising edge
        m = (x > a) & (x < b)
        y[m] = (x[m] - a) / (b - a)
    y[(x >= b) & (x <= c)] = 1.0                # plateau
    if d > c:                                   # falling edge
        m = (x > c) & (x < d)
        y[m] = (d - x[m]) / (d - c)
    return y


def fuzzify(x, sets):
    return {k: float(trapmf([x], v)[0]) for k, v in sets.items()}


def mamdani(inputs, input_sets, rules, out_sets, y):
    """Two-input Mamdani FIS (kept for v1/v2 compatibility)."""
    mus = [fuzzify(v, s) for v, s in zip(inputs, input_sets)]
    w = {n: min(mus[0][a], mus[1][b]) for n, a, b, _ in rules}
    clipped = [np.minimum(w[n], trapmf(y, out_sets[o])) for n, _, _, o in rules]
    agg = np.max(np.vstack(clipped), axis=0)
    out = float((y * agg).sum() / agg.sum()) if agg.sum() > 0 else None
    return out, {"mu": mus, "w": w, "clipped": clipped, "agg": agg}


def mamdani_nd(inputs, input_sets, rules, out_sets_list, y_list):
    """Multi-input, multi-output Mamdani FIS (AND = min, implication = min,
    aggregation = max, defuzzification = centroid).

    rules = [(name, (in1_lbl, in2_lbl, ...), (out1_lbl, out2_lbl, ...)), ...]
    Use None for any antecedent label that is a wildcard ('don't care').
    """
    mus = [fuzzify(v, s) for v, s in zip(inputs, input_sets)]
    w = {}
    for name, antecedents, _ in rules:
        terms = [mus[i][lbl] for i, lbl in enumerate(antecedents) if lbl is not None]
        w[name] = min(terms) if terms else 0.0

    outputs = []
    aggs = []
    for out_idx, (out_sets, y) in enumerate(zip(out_sets_list, y_list)):
        clipped = [
            np.minimum(w[name], trapmf(y, out_sets[out_lbls[out_idx]]))
            for name, _, out_lbls in rules
        ]
        agg = np.max(np.vstack(clipped), axis=0)
        val = float((y * agg).sum() / agg.sum()) if agg.sum() > 0 else None
        outputs.append(val)
        aggs.append(agg)

    return outputs, {"mu": mus, "w": w, "aggs": aggs}


# ================================================================ Step 2: v1/v2 Steering & Speed FIS
E_RANGE = (-1.0, 1.0)
DE_RANGE = (-3.0, 3.0)
A_RANGE = (-30.0, 30.0)

ERROR = {
    "Left":   [-1, -1, -0.8, 0],
    "Center": [-0.7, 0, 0, 0.7],
    "Right":  [0, 0.8, 1, 1],
}
RATE = {                         # 1/s
    "MovingLeft":  [-3, -3, -2, -0.5],
    "Steady":      [-2, 0, 0, 2],
    "MovingRight": [0.5, 2, 3, 3],
}
ANGLE = {                        # degrees, + = right
    "HardLeft":  [-30, -30, -24, -12],
    "Left":      [-20, -10, -10, 0],
    "Straight":  [-6, 0, 0, 6],
    "Right":     [0, 10, 10, 20],
    "HardRight": [12, 24, 30, 30],
}
y_angle = np.linspace(A_RANGE[0], A_RANGE[1], 121)   # 0.5 deg steps

TABLE = {
    "Left":   {"MovingLeft": "HardLeft", "Steady": "HardLeft", "MovingRight": "Left"},
    "Center": {"MovingLeft": "Left",     "Steady": "Straight", "MovingRight": "Right"},
    "Right":  {"MovingLeft": "Right",    "Steady": "HardRight", "MovingRight": "HardRight"},
}
RULES = []
for e_set in ["Left", "Center", "Right"]:
    for r_set in ["MovingLeft", "Steady", "MovingRight"]:
        RULES.append(("R%d" % (len(RULES) + 1), e_set, r_set, TABLE[e_set][r_set]))


def evaluate(error, rate, details=False):
    """v1/v2 steering angle in degrees (+ = right)."""
    error = float(np.clip(error, *E_RANGE))
    rate = float(np.clip(rate, *DE_RANGE))
    a, info = mamdani([error, rate], [ERROR, RATE], RULES, ANGLE, y_angle)
    a = 0.0 if a is None else a
    if details:
        return a, {"mu_e": info["mu"][0], "mu_r": info["mu"][1], "w": info["w"],
                   "clipped": info["clipped"], "agg": info["agg"]}
    return a


ABS_E = {"Small": [0, 0, 0.2, 0.6], "Large": [0.2, 0.6, 1, 1]}
ABS_DE = {"Slow": [0, 0, 0.5, 2.0], "Fast": [0.5, 2.0, 3, 3]}          # 1/s
SPEED = {"Slow": [30, 30, 40, 60], "Medium": [40, 60, 60, 80], "Full": [60, 80, 100, 100]}
y_speed = np.linspace(0, 100, 101)
SPEED_RULES = [
    ("S1", "Small", "Slow", "Full"),
    ("S2", "Small", "Fast", "Medium"),
    ("S3", "Large", "Slow", "Medium"),
    ("S4", "Large", "Fast", "Slow"),
]


def evaluate_speed(error, rate, details=False):
    """v2 speed as a percent of the base power setting."""
    ae = float(np.clip(abs(error), 0, 1))
    ar = float(np.clip(abs(rate), 0, 3))
    s, info = mamdani([ae, ar], [ABS_E, ABS_DE], SPEED_RULES, SPEED, y_speed)
    s = 100.0 if s is None else s
    return (s, info) if details else s


# ================================================================ Step 3: 3D Torque-Vectored FIS
# Euclidean magnitude ||(dL, dM, dR)||_2 lies in [0, sqrt(3) ~= 1.732]:
#   Off line [0, 0, 0]       -> 0.00  (Low)
#   Single tape [0, 1, 0]    -> 1.00  (Normal)
#   90 deg corner [1, 1, 0]  -> 1.41  (High)
#   Full crossing [1, 1, 1]  -> 1.73  (High)
MAG_RANGE = (0.0, 1.75)
DIR_RANGE = (-1.0, 1.0)

MAG_SETS = {
    "Low":    [0.0,  0.0,  0.15, 0.45],
    "Normal": [0.25, 0.60, 1.05, 1.25],
    "High":   [1.08, 1.30, 1.75, 1.75],
}
DIR_SETS = {
    "Left":   [-1.0, -1.0, -0.45, -0.05],
    "Center": [-0.35, 0.0,  0.0,   0.35],
    "Right":  [ 0.05, 0.45, 1.0,   1.0],
}
ANGLE_3D = {                     # degrees, + = right
    "HardLeft":    [-30, -30, -26, -18],
    "Left":        [-24, -18, -18, -10],
    "SlightLeft":  [-14,  -8,  -8,  -2],
    "Straight":    [ -5,   0,   0,   5],
    "SlightRight": [  2,   8,   8,  14],
    "Right":       [ 10,  18,  18,  24],
    "HardRight":   [ 18,  26,  30,  30],
}
# Motor outputs as multipliers of base_power (HardRev ~= -2x, SlowRev = -0.5x,
# SlowFwd = +0.5x, NormFwd = +1.0x), matching PWR_* ratios; clamped on hardware.
MOTOR_3D = {
    "HardRev": [-2.0, -2.0, -1.8, -1.4],
    "SlowRev": [-0.8, -0.5, -0.5, -0.2],
    "SlowFwd": [ 0.2,  0.5,  0.5,  0.8],
    "NormFwd": [ 0.8,  1.0,  1.0,  1.2],
}
y_motor = np.linspace(-2.0, 1.2, 161)

# Rule format:
#   (name, (curr_mag, curr_dir, prev_mag, prev_dir), (angle, left_motor, right_motor))
RULES_3D = [
    # --- Rules 1-8 from Rules_Section_Draft.tex ---
    ("R1",  ("Low",    None,     "High",   "Left"),   ("HardRight",   "HardRev", "NormFwd")),
    ("R2",  ("Low",    None,     "High",   "Right"),  ("HardLeft",    "NormFwd", "HardRev")),
    ("R3",  ("High",   "Left",   "Normal", None),     ("HardLeft",    "SlowRev", "NormFwd")),
    ("R4",  ("High",   "Right",  "Normal", None),     ("HardRight",   "NormFwd", "SlowRev")),
    ("R5",  ("Normal", "Center", None,     "Center"), ("Straight",    "NormFwd", "NormFwd")),
    ("R6",  ("Normal", "Center", None,     "Right"),  ("SlightLeft",  "SlowFwd", "NormFwd")),
    ("R7",  ("Normal", "Center", None,     "Left"),   ("SlightRight", "NormFwd", "SlowFwd")),
    ("R8",  ("Normal", "Right",  None,     "Center"), ("Right",       "NormFwd", "SlowFwd")),

    # --- Symmetric & completeness extensions ---
    ("R9",  ("Normal", "Left",   None,     "Center"), ("Left",        "SlowFwd", "NormFwd")),  # Mirror of R8
    ("R10", ("Normal", "Left",   None,     "Left"),   ("Left",        "SlowFwd", "NormFwd")),  # Sustained left
    ("R11", ("Normal", "Right",  None,     "Right"),  ("Right",       "NormFwd", "SlowFwd")),  # Sustained right
    ("R12", ("Normal", "Left",   None,     "Right"),  ("SlightLeft",  "SlowFwd", "NormFwd")),  # Crossing R -> L
    ("R13", ("Normal", "Right",  None,     "Left"),   ("SlightRight", "NormFwd", "SlowFwd")),  # Crossing L -> R
    ("R14", ("Low",    None,     "Normal", "Left"),   ("HardLeft",    "SlowRev", "NormFwd")),  # Plain loss left
    ("R15", ("Low",    None,     "Normal", "Right"),  ("HardRight",   "NormFwd", "SlowRev")),  # Plain loss right
    ("R16", ("High",   "Center", "Normal", "Left"),   ("HardLeft",    "SlowRev", "NormFwd")),  # Symmetric corner L
    ("R17", ("High",   "Center", "Normal", "Right"),  ("HardRight",   "NormFwd", "SlowRev")),  # Symmetric corner R
    ("R18", ("High",   "Center", "Normal", "Center"), ("Straight",    "SlowFwd", "SlowFwd")),  # Unbiased crossing
]


def sensor_vector_features(dark, last_dir=0.0):
    """Map calibrated [dL, dM, dR] to (euclidean_mag in [0, 1.732], dir in [-1, +1]).

    Uses centroid direction (dR - dL) / (dL + dM + dR) so a 90 deg left corner
    [1, 1, 0] yields dir = -0.5 ('Left') rather than tying on the middle sensor.
    """
    d = np.asarray(dark, float)
    mag = float(np.linalg.norm(d))
    total = float(d.sum())
    if total < MIN_TOTAL:
        return mag, float(np.sign(last_dir)) if last_dir != 0 else 0.0
    direction = float(np.clip((d[2] - d[0]) / total, -1.0, 1.0))
    return mag, direction


def evaluate_3d_fis(curr_mag, curr_dir, prev_mag, prev_dir, base_power=25.0, details=False):
    """Evaluate the 4-input, 3-output 3D torque-vectored Mamdani FIS.

    Returns (angle_deg, left_power, right_power) or ((...), info) if details=True.
    """
    inputs = [
        float(np.clip(curr_mag, *MAG_RANGE)),
        float(np.clip(curr_dir, *DIR_RANGE)),
        float(np.clip(prev_mag, *MAG_RANGE)),
        float(np.clip(prev_dir, *DIR_RANGE)),
    ]
    outs, info = mamdani_nd(
        inputs,
        [MAG_SETS, DIR_SETS, MAG_SETS, DIR_SETS],
        RULES_3D,
        [ANGLE_3D, MOTOR_3D, MOTOR_3D],
        [y_angle, y_motor, y_motor],
    )
    angle = 0.0 if outs[0] is None else outs[0]
    left_mult = 1.0 if outs[1] is None else outs[1]
    right_mult = 1.0 if outs[2] is None else outs[2]

    left_pw = float(np.clip(base_power * left_mult, -100.0, 100.0))
    right_pw = float(np.clip(base_power * right_mult, -100.0, 100.0))
    if details:
        return (angle, left_pw, right_pw), info
    return angle, left_pw, right_pw


def print_3d_steps(curr_dark, prev_mag, prev_dir, base_power=25.0):
    """Print a worked step-by-step Mamdani evaluation for a 3D sensor vector."""
    curr_mag, curr_dir = sensor_vector_features(curr_dark, prev_dir)
    (ang, l_pw, r_pw), info = evaluate_3d_fis(
        curr_mag, curr_dir, prev_mag, prev_dir, base_power, details=True
    )
    print(
        "\n=== 3D FIS worked example: dark=%s -> mag=%.2f, dir=%+.2f | prev=(mag=%.2f, dir=%+.2f) ==="
        % (np.round(curr_dark, 2).tolist(), curr_mag, curr_dir, prev_mag, prev_dir)
    )
    names = ["curr_mag", "curr_dir", "prev_mag", "prev_dir"]
    for nm, mu_dict in zip(names, info["mu"]):
        parts = ", ".join("%s=%.2f" % (k, v) for k, v in mu_dict.items() if v > 0)
        print("   %-9s: %s" % (nm, parts or "none"))
    for rname, ants, outs in RULES_3D:
        if info["w"][rname] > 0:
            print(
                "   %-3s w=%.3f  IF (%s, %s, %s, %s) THEN steer=%s, L=%s, R=%s"
                % (rname, info["w"][rname], ants[0] or "*", ants[1] or "*",
                   ants[2] or "*", ants[3] or "*", outs[0], outs[1], outs[2])
            )
    print("   Output -> steer=%+.1f deg, L_pw=%+.1f%%, R_pw=%+.1f%%" % (ang, l_pw, r_pw))
    return ang, l_pw, r_pw


# ================================================================ Sensors
SENSOR_X = np.array([-2.0, 0.0, 2.0])   # cm, left, middle, right sensor across bar
TAPE_HALF = 0.95                        # cm, half width of 19 mm electrical tape
FOOT = 0.6                              # cm, sensor footprint radius
MIN_TOTAL = 0.15                        # total darkness below this = line not seen
WIDE_TOTAL = 1.6                        # v2 wide-tape threshold


def line_error(dark, last_error=0.0, min_total=MIN_TOTAL):
    """Continuous line position from -1 (left sensor) to +1 (right sensor)."""
    total = dark.sum()
    if total < min_total:
        return float(np.sign(last_error)) if last_error != 0 else 0.0, False
    return float(np.clip((dark * SENSOR_X).sum() / total / SENSOR_X[2], -1, 1)), True


def crisp_angle(dark, last_angle=0.0):
    """Stock style controller: 0/1 status, fixed 20 degree turns, hold angle if lost."""
    s = dark > 0.5
    if s[1]:
        return 0.0
    if s[0]:
        return -20.0
    if s[2]:
        return 20.0
    return last_angle


# ================================================================ Controller Constants
WHEELBASE = 9.5        # cm, front-to-rear axle distance
TRACK_WIDTH = 11.5     # cm, distance between left and right rear wheels
SENSOR_AHEAD = 12.0    # cm, rear axle to sensor bar
K_SPEED = 0.9          # cm/s per % power
K_TORQUE_VEC = 0.45    # empirical differential-drive yaw effectiveness (0.0=pure Ackermann, 1.0=ideal skid-steer)
SERVO_TAU = 0.08       # s, steering servo lag
SUB = 10               # integration substeps per control step

CTRL_DT_V1 = 0.05      # s, v1 control loop
CTRL_DT_V2 = 0.02      # s, v2 & 3d_rules control loop (50 Hz)
ALPHA_R = 0.15         # EMA on the error rate (v1/v2)
LOST_STOP_V1 = 1.5     # s, v1 stops after this long without the line
LOST_STOP_3D = 3.0     # s, 3d_rules stops after this long without the line

# 3D sticky memory parameters
HIGH_MAG_THRESH = 1.18     # ||d||_2 threshold to latch corner regime
HIGH_MEMORY_WINDOW = 1.0   # s, max time a corner latch stays armed during normal tracking
DIR_HISTORY_STEPS = 6      # ~0.12 s lookback at 50 Hz for normal-tracking prev_dir

# v2 corner parameters (kept for comparison)
TURN_POWER = 15.0
FWD_ARC = 14.0
REV_ARC = 10.0
MIN_ROT = 40.0
MAX_TRIES = 6
WIDE_COOLDOWN = 0.5
SETTLE = 1.0


class Follower:
    """One control step per call. mode = '3d_rules', 'v2', 'v1', or 'crisp'."""

    def __init__(self, mode="3d_rules", power=25.0, k_speed=K_SPEED):
        self.mode, self.base, self.k_speed = mode, float(power), k_speed
        self.dt = CTRL_DT_V2 if mode in ("v2", "3d_rules") else CTRL_DT_V1
        self.e_prev, self.rate, self.angle = 0.0, 0.0, 0.0
        self.side = 0                 # -1 = left, +1 = right, 0 = unknown
        self.state, self.t_state, self.lost, self.tries = "TRACK", 0.0, 0.0, 0
        self.t_last_turn = -10.0
        self.rot, self.min_rot = 0.0, MIN_ROT
        self.events = []

        # 3D FIS sticky state memory
        self.dir_history = deque([0.0] * DIR_HISTORY_STEPS, maxlen=DIR_HISTORY_STEPS)
        self.high_latch = False
        self.high_dir = 0.0
        self.t_high = -10.0

    def _go(self, state, t):
        if state != self.state:
            self.events.append((round(t, 2), self.state, state, self.side))
        self.state, self.t_state = state, t

    def step(self, dark, t, dt):
        """Returns (angle_deg, left_power, right_power, seen)."""
        dark = np.asarray(dark, float)
        if self.mode == "3d_rules":
            return self._step_3d_rules(dark, t, dt)
        if self.mode in ("v1", "crisp"):
            a, pw, seen = self._step_v1(dark, dt)
            return a, pw, pw, seen
        a, pw, seen = self._step_v2(dark, t, dt)
        return a, pw, pw, seen

    # ---------- 3D Torque-Vectored Fuzzy Controller
    def _step_3d_rules(self, d, t, dt):
        curr_mag, curr_dir = sensor_vector_features(d, self.side)
        seen = d.sum() >= MIN_TOTAL
        two_legs = d[0] > 0.5 and d[2] > 0.5 and d[1] < 0.3

        # Track which outer sensor last saw tape cleanly
        if d[0] > 0.5 and d[2] < 0.3:
            self.side = -1
        elif d[2] > 0.5 and d[0] < 0.3:
            self.side = +1
        elif seen and abs(curr_dir) > 0.30 and not two_legs:
            self.side = -1 if curr_dir < 0 else +1

        is_low = not seen
        is_high = (curr_mag >= HIGH_MAG_THRESH) or two_legs

        # Safety stop if the line is lost for too long
        self.lost = self.lost + dt if is_low else 0.0
        if self.lost > LOST_STOP_3D:
            self._go("STOP", t)
            self.angle = 0.0
            return 0.0, 0.0, 0.0, seen

        # Build effective (curr_mag, curr_dir, prev_mag, prev_dir) using sticky regime memory
        if is_high:
            self._go("CORNER", t)
            self.high_latch = True
            self.t_high = t
            eff_curr_mag = max(curr_mag, 1.35) if two_legs else curr_mag

            if two_legs:
                # Incoming leg was on the last tracked side; turn away from it if known
                corner_dir = float(-self.side) if self.side != 0 else -1.0
                self.high_dir = corner_dir
                eff_curr_dir = corner_dir
            elif abs(curr_dir) >= 0.15:
                self.high_dir = curr_dir
                eff_curr_dir = curr_dir
            else:
                if self.high_dir == 0.0:
                    self.high_dir = float(self.side) if self.side != 0 else -1.0
                eff_curr_dir = self.high_dir

            # Keep prev_mag latched at 'Normal' so Rules 3 & 4 remain active across the corner
            eff_prev_mag = 0.90
            eff_prev_dir = self.dir_history[0]

        elif is_low:
            self._go("RECOVER", t)
            eff_curr_mag = curr_mag
            eff_curr_dir = 0.0
            if self.high_latch:
                # Corner overshoot: keep prev_mag latched at 'High' so Rules 1 & 2 persist
                eff_prev_mag = 1.45
                eff_prev_dir = self.high_dir if self.high_dir != 0.0 else (float(self.side) or -1.0)
            else:
                # Plain line loss without a preceding corner (Rules 14 & 15)
                eff_prev_mag = 0.90
                eff_prev_dir = float(self.side) if self.side != 0 else (self.dir_history[0] or -1.0)

        else:
            # Normal tracking regime (Rules 5-13)
            # Clear corner latch once the middle sensor cleanly reacquires the tape (or after timeout)
            if self.high_latch and (d[1] > 0.5 or (t - self.t_high > HIGH_MEMORY_WINDOW)):
                self.high_latch = False
            self._go("TRACK", t)
            eff_curr_mag = curr_mag
            eff_curr_dir = curr_dir
            eff_prev_mag = 0.90
            eff_prev_dir = self.dir_history[0]
            self.dir_history.append(curr_dir)

        angle, left_pw, right_pw = evaluate_3d_fis(
            eff_curr_mag, eff_curr_dir, eff_prev_mag, eff_prev_dir, self.base
        )
        self.angle = angle
        return angle, left_pw, right_pw, seen

    # ---------- v1 behaviour, kept for comparison
    def _step_v1(self, dark, dt):
        e, seen = line_error(dark, self.e_prev)
        self.rate += ALPHA_R * ((e - self.e_prev) / dt - self.rate)
        self.angle = crisp_angle(dark, self.angle) if self.mode == "crisp" else evaluate(e, self.rate)
        self.e_prev = e
        self.lost = 0.0 if seen else self.lost + dt
        if self.lost > LOST_STOP_V1:
            self._go("STOP", 0.0)
            return self.angle, 0.0, seen
        return self.angle, self.base, seen

    # ---------- v2 behaviour, kept for comparison
    def _step_v2(self, d, t, dt):
        total = d.sum()
        seen = total >= MIN_TOTAL
        wide = total > WIDE_TOTAL
        two_legs = d[0] > 0.5 and d[2] > 0.5 and d[1] < 0.3
        lock = A_RANGE[1]

        if self.state == "TRACK":
            if d[0] > 0.5 and d[2] < 0.3:
                self.side = -1
            elif d[2] > 0.5 and d[0] < 0.3:
                self.side = +1
            if (wide or two_legs) and t - self.t_last_turn > WIDE_COOLDOWN:
                if two_legs:
                    self.side = -int(np.sign(self.e_prev)) or self.side or -1
                else:
                    self.side = -1 if d[0] >= d[2] else +1
                self.tries, self.rot, self.min_rot = 0, 0.0, MIN_ROT
                self._go("TURN", t)
            elif not seen:
                if self.side == 0:
                    self.side = int(np.sign(self.e_prev)) or -1
                self.tries, self.rot, self.min_rot = 0, 0.0, 0.0
                self._go("TURN", t)
            else:
                e, _ = line_error(d, self.e_prev)
                self.rate += ALPHA_R * ((e - self.e_prev) / dt - self.rate)
                self.e_prev = e
                self.angle = evaluate(e, self.rate)
                pw = self.base * evaluate_speed(e, self.rate) / 100.0
                if t - self.t_last_turn < SETTLE:
                    pw = min(pw, TURN_POWER)
                return self.angle, pw, seen

        if self.state in ("TURN", "REVERSE"):
            v = self.k_speed * (TURN_POWER if self.state == "TURN" else -TURN_POWER)
            self.rot += abs(np.degrees(v / WHEELBASE * np.tan(np.radians(self.angle)) * dt))
            centered = seen and d[1] > 0.5 and not wide and not two_legs
            if centered and self.rot >= self.min_rot:
                e, _ = line_error(d, 0.0)
                self.e_prev, self.rate, self.t_last_turn = e, 0.0, t
                self._go("TRACK", t)
                self.angle = evaluate(e, 0.0)
                return self.angle, min(TURN_POWER, self.base * evaluate_speed(e, 0.0) / 100.0), seen
            if self.state == "TURN" and t - self.t_state > FWD_ARC / (self.k_speed * TURN_POWER):
                self.tries += 1
                self._go("STOP" if self.tries > MAX_TRIES else "REVERSE", t)
            elif self.state == "REVERSE" and t - self.t_state > REV_ARC / (self.k_speed * TURN_POWER):
                self._go("TURN", t)
            if self.state == "TURN":
                self.angle = lock * self.side
                return self.angle, TURN_POWER, seen
            if self.state == "REVERSE":
                self.angle = -lock * self.side
                return self.angle, -TURN_POWER, seen

        self.angle = 0.0
        return 0.0, 0.0, seen


# ================================================================ Tracks & Simulator
def arc_track(segs, step=0.5):
    x, y, th = 0.0, 0.0, 0.0
    pts = [(x, y)]
    for s in segs:
        if s[0] == "S":
            for _ in range(int(s[1] / step)):
                x += step * np.cos(th); y += step * np.sin(th); pts.append((x, y))
        else:
            r, deg = s[1], s[2]
            sign = 1 if s[0] == "L" else -1
            n = int(np.radians(deg) * r / step)
            for _ in range(n):
                th += sign * np.radians(deg) / n
                x += step * np.cos(th); y += step * np.sin(th); pts.append((x, y))
    return np.array(pts)


def corner_track(interior_deg, turn="L", lead=60.0, tail=70.0):
    heading = np.radians(180.0 - interior_deg) * (1 if turn == "L" else -1)
    v = np.array([lead, 0.0])
    end = v + tail * np.array([np.cos(heading), np.sin(heading)])
    return np.array([[0.0, 0.0], v, end])


TRACKS = {
    "S track (v1)":        arc_track([("S", 50), ("L", 30, 90), ("S", 30), ("R", 25, 180),
                                      ("S", 30), ("L", 30, 90), ("S", 60)]),
    "90 deg corner":       corner_track(90),
    "55 deg acute corner": corner_track(55),
    "25 deg hairpin V":    corner_track(25),
}


def poly_dist(P, poly):
    A, B = poly[:-1], poly[1:]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    AP = P[:, None, :] - A[None]
    t = np.clip((AP * AB).sum(2) / L2, 0, 1)
    proj = A[None] + t[..., None] * AB[None]
    return np.sqrt(((P[:, None, :] - proj) ** 2).sum(2)).min(1)


def sensor_points(x, y, th):
    bx, by = x + SENSOR_AHEAD * np.cos(th), y + SENSOR_AHEAD * np.sin(th)
    rx, ry = np.sin(th), -np.cos(th)
    return np.column_stack([bx + SENSOR_X * rx, by + SENSOR_X * ry]), np.array([bx, by])


def darkness(poly, x, y, th):
    pts, bar = sensor_points(x, y, th)
    d = poly_dist(pts, poly)
    return np.clip((TAPE_HALF + FOOT - d) / (2 * FOOT), 0, 1), bar


def simulate(track, mode="3d_rules", power=25.0, t_max=40.0, noise=0.0, seed=0):
    """Simulate PiCar-X with combined Ackermann + differential torque-vectoring kinematics."""
    poly = TRACKS[track] if isinstance(track, str) else track
    end = poly[-1]
    ctl = Follower(mode, power, K_SPEED)
    x, y, th, delta, t = -SENSOR_AHEAD, 0.0, 0.0, 0.0, 0.0
    log, lost = [], 0.0
    result = "timeout"
    rng = np.random.default_rng(seed)

    while t < t_max:
        dark, bar = darkness(poly, x, y, th)
        if noise > 0:
            dark = np.clip(dark + rng.uniform(-noise, noise, 3), 0, 1)
        angle, left_pw, right_pw, seen = ctl.step(dark, t, ctl.dt)
        off = float(poly_dist(bar[None], poly)[0])
        lost += 0.0 if seen else ctl.dt
        log.append({
            "t": round(t, 3), "x": x, "y": y, "bx": bar[0], "by": bar[1],
            "offset": off, "angle": angle, "left_pw": left_pw, "right_pw": right_pw,
            "power": 0.5 * (left_pw + right_pw), "state": ctl.state, "seen": seen,
        })
        if np.hypot(*(bar - end)) < 4.0:
            result = "finished"
            break
        if ctl.state == "STOP":
            result = "stopped (search failed)" if mode == "v2" else "stopped (line lost)"
            break
        if off > 40:
            result = "left the track"
            break

        h = ctl.dt / SUB
        v_left = K_SPEED * left_pw
        v_right = K_SPEED * right_pw
        v = 0.5 * (v_left + v_right)
        omega_diff = ((v_right - v_left) / TRACK_WIDTH) * K_TORQUE_VEC
        for _ in range(SUB):
            delta += (np.radians(angle) - delta) * h / SERVO_TAU
            x += v * np.cos(th) * h
            y += v * np.sin(th) * h
            omega_ack = -(v / WHEELBASE) * np.tan(delta)   # +delta turns right (-th)
            th += (omega_ack + omega_diff) * h
        t += ctl.dt

    return log, {"result": result, "lost": lost, "events": ctl.events}


def metrics(log, info):
    off = np.array([r["offset"] for r in log])
    return {
        "result": info["result"],
        "time": log[-1]["t"],
        "rms_cm": float(np.sqrt(np.mean(off ** 2))),
        "max_cm": float(off.max()),
        "lost_s": info["lost"],
        "recoveries": sum(1 for e in info["events"] if e[2] in ("REVERSE", "RECOVER")),
    }


# ================================================================ Figures
def make_figures(out="figs_3d"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

    # 1. 3D FIS Membership Functions
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    specs = [
        ("Vector Magnitude ||d||_2", MAG_SETS, MAG_RANGE),
        ("Vector Direction", DIR_SETS, DIR_RANGE),
        ("Steering Angle (deg)", ANGLE_3D, A_RANGE),
        ("Motor Power Multiplier", MOTOR_3D, (-2.0, 1.2)),
    ]
    for ax, (title, sets, rng) in zip(axes.flat, specs):
        xx = np.linspace(rng[0], rng[1], 501)
        for k, v in sets.items():
            ax.plot(xx, trapmf(xx, v), lw=2.2, label=k)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 1.25)
        ax.set_xlim(*rng)
        ax.set_ylabel(r"$\mu$")
        ax.legend(fontsize=8.5, loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(f"{out}/fis_3d_mf.png", dpi=160)
    plt.close(fig)

    # 2. Corner Runs: v1 vs v2 vs 3d_rules
    names = ["90 deg corner", "55 deg acute corner", "25 deg hairpin V"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    for ax, name in zip(axes, names):
        poly = TRACKS[name]
        ax.plot(poly[:, 0], poly[:, 1], color="k", lw=8, alpha=0.2, label="Tape")
        for mode, lbl, c in [
            ("v1", "v1 fuzzy", "#d62728"),
            ("v2", "v2 corners", "#1f77b4"),
            ("3d_rules", "3D torque-vec", "#2ca02c"),
        ]:
            log, info = simulate(name, mode, 25)
            ax.plot([r["bx"] for r in log], [r["by"] for r in log], color=c, lw=2,
                    label="%s: %s" % (lbl, info["result"]))
            ax.plot(log[-1]["bx"], log[-1]["by"], "o", color=c, ms=7)
        ax.set_aspect("equal")
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("x (cm)")
        ax.legend(loc="lower left", fontsize=8.5)
        ax.set_xlim(-5, 95)
        ax.set_ylim(-35, 75)
    axes[0].set_ylabel("y (cm), path of sensor bar")
    fig.tight_layout()
    fig.savefig(f"{out}/corner_runs.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. 90 deg Corner Time Trace for 3d_rules
    log, _ = simulate("90 deg corner", "3d_rules", 25)
    t = [r["t"] for r in log]
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(t, [r["offset"] for r in log], lw=2)
    axes[0].set_ylabel("Offset (cm)")
    axes[1].plot(t, [r["angle"] for r in log], lw=2, color="#d62728")
    axes[1].set_ylabel("Steer (deg)")
    axes[2].plot(t, [r["left_pw"] for r in log], lw=2, label="Left motor")
    axes[2].plot(t, [r["right_pw"] for r in log], lw=2, ls="--", label="Right motor")
    axes[2].set_ylabel("Motor Power (%)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="lower right")
    shade = {"CORNER": "#ffe8cc", "RECOVER": "#f6d2d2"}
    for ax in axes:
        start = None
        for i, r in enumerate(log + [{"state": "END", "t": t[-1]}]):
            if start is not None and r["state"] != log[start]["state"]:
                st = log[start]["state"]
                if st in shade:
                    ax.axvspan(log[start]["t"], r["t"], color=shade[st], alpha=0.85, lw=0)
                start = None
            if start is None and r["state"] in shade:
                start = i
    axes[0].set_title("90 deg corner, 3D Torque-Vectored FIS (orange = CORNER, red = RECOVER)",
                      fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{out}/corner_trace_3d.png", dpi=160)
    plt.close(fig)

    print("Figures saved in ./%s/" % out)


# ================================================================ Robot Execution
CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grayscale_cal.json")


def check_calibration(white, black):
    ok = True
    for name, w, b in zip(["left", "middle", "right"], white, black):
        if w - b < 100:
            print("WARNING: %s sensor: white %.0f, black %.0f. Too little contrast. "
                  "Check the tape and recalibrate." % (name, w, b))
            ok = False
    return ok


def calibrate():
    from picarx import Picarx
    px = Picarx()

    def avg(n=40):
        vals = np.array([px.get_grayscale_data() for _ in range(n)], float)
        return vals.mean(axis=0).tolist()

    input("Place ALL THREE sensors over the white floor, then press Enter ")
    white = avg()
    input("Place ALL THREE sensors over the black tape (use a corner where tape overlaps), then press Enter ")
    black = avg()
    json.dump({"white": white, "black": black}, open(CAL_FILE, "w"), indent=2)
    print("white =", [round(v) for v in white], " black =", [round(v) for v in black])
    print("saved", CAL_FILE)
    check_calibration(white, black)


def load_calibration():
    if not os.path.exists(CAL_FILE):
        print("No grayscale calibration found (%s)." % CAL_FILE)
        ans = input("Calibrate now? [Y/n] ").strip().lower()
        if ans not in ("", "y", "yes"):
            raise SystemExit("Run first:  sudo python3 fuzzy_line_following.py --calibrate")
        calibrate()
    cal = json.load(open(CAL_FILE))
    white, black = np.array(cal["white"], float), np.array(cal["black"], float)
    if not check_calibration(white, black):
        raise SystemExit("Calibration is not usable. Run:  sudo python3 fuzzy_line_following.py --calibrate")
    return white, black


def run_robot(mode="3d_rules", power=25.0, log_file="line_log.csv"):
    from picarx import Picarx
    px = Picarx()
    white, black = load_calibration()
    ctl = Follower(mode, power)

    def read_dark():
        raw = np.array(px.get_grayscale_data(), float)
        return np.clip((white - raw) / (white - black), 0, 1)

    t0 = last = time.time()
    with open(log_file, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["t", "dL", "dM", "dR", "angle", "left_pw", "right_pw", "state", "controller"])
        try:
            while True:
                dark = read_dark()
                now = time.time()
                dt = max(now - last, 1e-3)
                last = now
                t = now - t0
                angle, left_pw, right_pw, _ = ctl.step(dark, t, dt)
                if ctl.state == "STOP":
                    print("line not found, stopping")
                    break

                px.set_dir_servo_angle(angle)
                set_tank_motors(px, left_pw, right_pw)

                wr.writerow([round(t, 3)] + [round(v, 3) for v in dark] +
                            [round(angle, 1), round(left_pw, 1), round(right_pw, 1), ctl.state, mode])
                print("t=%5.2f  dark=%s  %-7s angle=%+5.1f  L_pw=%+5.1f R_pw=%+5.1f"
                      % (t, np.round(dark, 2), ctl.state, angle, left_pw, right_pw))
                time.sleep(ctl.dt)
        except KeyboardInterrupt:
            pass
        finally:
            px.stop()
            px.set_dir_servo_angle(0)
            print("log saved to %s" % log_file)


def plot_log(path, out="figs_3d"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(path)))
    t = [float(r["t"]) for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for k, lbl in zip(["dL", "dM", "dR"], ["left", "middle", "right"]):
        axes[0].plot(t, [float(r[k]) for r in rows], lw=1.8, label=lbl)
    axes[0].set_ylabel("Darkness")
    axes[0].legend(loc="upper right")
    axes[1].plot(t, [float(r["angle"]) for r in rows], lw=2, color="#d62728")
    axes[1].set_ylabel("Angle (deg)")
    if "left_pw" in rows[0] and "right_pw" in rows[0]:
        axes[2].plot(t, [float(r["left_pw"]) for r in rows], lw=2, label="left_pw")
        axes[2].plot(t, [float(r["right_pw"]) for r in rows], lw=2, ls="--", label="right_pw")
        axes[2].legend(loc="lower right")
    else:
        axes[2].plot(t, [float(r["power"]) for r in rows], lw=2, color="#2ca02c")
    axes[2].set_ylabel("Power (%)")
    axes[2].set_xlabel("Time (s)")
    os.makedirs(out, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{out}/robot_run.png", dpi=160)
    print("saved %s/robot_run.png" % out)


# ================================================================ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--robot", action="store_true")
    ap.add_argument("--rules3d", action="store_true", help="3D torque-vectored FIS (default)")
    ap.add_argument("--v2", action="store_true", help="v2 fuzzy corner controller")
    ap.add_argument("--v1", action="store_true", help="v1 fuzzy controller")
    ap.add_argument("--crisp", action="store_true", help="stock crisp controller")
    ap.add_argument("--power", type=float, default=25.0)
    ap.add_argument("--plot-log")
    ap.add_argument("--no-figs", action="store_true")
    args = ap.parse_args()

    mode = (
        "crisp" if args.crisp
        else "v1" if args.v1
        else "v2" if args.v2
        else "3d_rules"
    )

    if args.calibrate:
        calibrate()
    elif args.robot:
        run_robot(mode, args.power)
    elif args.plot_log:
        plot_log(args.plot_log)
    else:
        # Worked examples exercising key rules (R5, R3, R1, R8)
        print_3d_steps([0.0, 1.0, 0.0], prev_mag=1.0, prev_dir=0.0, base_power=args.power)
        print_3d_steps([1.0, 1.0, 0.0], prev_mag=1.0, prev_dir=0.0, base_power=args.power)
        print_3d_steps([0.0, 0.0, 0.0], prev_mag=1.4, prev_dir=-0.5, base_power=args.power)
        print_3d_steps([0.0, 0.3, 0.9], prev_mag=1.0, prev_dir=0.0, base_power=args.power)

        print("\nCorner tests (19 mm tape, simulated PiCar-X)")
        print("  %-20s %5s  %-8s %-24s %6s %7s %6s %4s"
              % ("track", "power", "ctrl", "result", "time_s", "rms_cm", "lost_s", "rec"))
        for name in TRACKS:
            for pw in (25, 40):
                for mode_ in ("v1", "v2", "3d_rules"):
                    log, info = simulate(name, mode_, pw)
                    m = metrics(log, info)
                    print("  %-20s %5d  %-8s %-24s %6.1f %7.2f %6.2f %4d"
                          % (name, pw, mode_, m["result"], m["time"],
                             m["rms_cm"], m["lost_s"], m["recoveries"]))
        if not args.no_figs:
            make_figures()
