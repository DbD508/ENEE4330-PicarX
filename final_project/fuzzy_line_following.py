#!/usr/bin/env python3
"""
ENEE 4330 - Final Project, part B.1
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Torque-vectored Fuzzy Line Tracking for the PiCar-X
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Dickhut, Davey
Prichard, Austin

2026-12-09

Mamdani Type-1 FIS in Python.

Modifications from fuzzy_line_fis_v2.py:
	Recasts sensor readings as a 3-dimensional (right, left, center)
	vector. The magnitude and direction of this vector is used to
	integrate a "tank steering"-styled sharp corner handling routine
	(Magnitude & Direction, Current vs Previous).
	Torque-vectored steering output logic uses configurable motor
	channels and polarities for easy hardware adjustment. Additionally,
	motor power is defined proportionally to allow integration of
	battery-saver mode
"""
import argparse
import csv
import json
import os
import time

import numpy as np

# ============== DICKHUT/PRICHARD ADDITION: Motor Hardware Configuration

MOTOR_LEFT_ID = 1       # Motor channel for left motor.
MOTOR_RIGHT_ID = 2       # Motor channel for right motor.
LEFT_FORWARD_SIGN = 1   # Physical motor orientation determines
RIGHT_FORWARD_SIGN = 1  # 	whether positive=forward or not.

# Speed definitions (% power)
PWR_HARD		= 100.0
PWR_NORMAL		= 50.0
PWR_SLOW		= 25.0
PWR_REV_SLOW	=-25.0
PWR_NORMAL_REV	=-50.0
PWR_HARD_REV	=-100.0


def set_tank_motors(px, left_pw, right_pw):
    """Helper function to set left and right motor speeds accounting for
     hardware channel and polarity."""
    if px is None:
        return
    px.set_motor_speed(MOTOR_LEFT_ID, left_pw * LEFT_FORWARD_SIGN)
    px.set_motor_speed(MOTOR_RIGHT_ID, right_pw * RIGHT_FORWARD_SIGN)


# =============================================================== Step 1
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
    """Generic two input Mamdani FIS: AND = min,
    implication = min, aggregation = max, centroid.
    rules = [(name, set_in_1, set_in_2, set_out), ...]"""
	# Step 4
    mus = [fuzzify(v, s) for v, s in zip(inputs, input_sets)]
	# Step 5
    w = {n: min(mus[0][a], mus[1][b]) for n, a, b, _ in rules}
	# Step 6
    clipped = [np.minimum(w[n], trapmf(y, out_sets[o])) for n, _, _, o in rules]
	# Step 7
    agg = np.max(np.vstack(clipped), axis=0)
    # Step 8
    out = float((y * agg).sum() / agg.sum()) if agg.sum() > 0 else None
    return out, {"mu": mus, "w": w, "clipped": clipped, "agg": agg}


# ========================================= Step 2: steering FIS (as v1)
# This is unchanged from reference script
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

# ================================================================ Step 3: steering rules (as v1)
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
    """Steering angle in degrees (+ = right)."""
    error = float(np.clip(error, *E_RANGE))
    rate = float(np.clip(rate, *DE_RANGE))
    a, info = mamdani([error, rate], [ERROR, RATE], RULES, ANGLE, y_angle)
    a = 0.0 if a is None else a
    if details:
        return a, {"mu_e": info["mu"][0], "mu_r": info["mu"][1], "w": info["w"],
                   "clipped": info["clipped"], "agg": info["agg"]}
    return a


# ================================= DICKHUT/PRICHARD ADDITION: speed FIS
ABS_E = {"Small": [0, 0, 0.2, 0.6], "Large": [0.2, 0.6, 1, 1]}
ABS_DE = {"Slow": [0, 0, 0.5, 2.0], "Fast": [0.5, 2.0, 3, 3]}          # 1/s
SPEED = {"Slow": [30, 30, 40, 60], "Medium": [40, 60, 60, 80], "Full": [60, 80, 100, 100]}  # % of --power
y_speed = np.linspace(0, 100, 101)
SPEED_RULES = [
    ("S1", "Small", "Slow", "Full"),
    ("S2", "Small", "Fast", "Medium"),
    ("S3", "Large", "Slow", "Medium"),
    ("S4", "Large", "Fast", "Slow"),
]


def evaluate_speed(error, rate, details=False):
    """Speed as a percent of the base power setting."""
    ae = float(np.clip(abs(error), 0, 1))
    ar = float(np.clip(abs(rate), 0, 3))
    s, info = mamdani([ae, ar], [ABS_E, ABS_DE], SPEED_RULES, SPEED, y_speed)
    s = 100.0 if s is None else s
    return (s, info) if details else s


# ========================================= 3D Sensor Vector Integration
def classify_sensor_vector(dark):
    """
    Classifies 3D sensor reading into discrete Magnitude (Low, Normal, High)
    and Direction (Left, Center, Right) as defined in Preliminary_Rules.png.
    """
    total = dark.sum()
    if total < 0.25:
        mag = "Low"
    elif total > 0.75:
        mag = "High"
    else:
        mag = "Normal"

    # Direction based on peak sensor reading
    dL, dM, dR = dark[0], dark[1], dark[2]
    if dM >= dL and dM >= dR:
        direction = "Center"
    elif dL > dR:
        direction = "Left"
    else:
        direction = "Right"

    return mag, direction


def evaluate_3d_preliminary_rules(curr_dark, prev_dark, base_power=PWR_NORMAL):
    """
    Evaluates the 8 preliminary rules from Preliminary_Rules.png based on
    Current (Magnitude, Direction) vs Previous (Magnitude, Direction).

    Returns:
        (angle, left_power, right_power, matched_rule)
    """
    curr_mag, curr_dir = classify_sensor_vector(curr_dark)
    prev_mag, prev_dir = classify_sensor_vector(prev_dark)

    # Scale powers based on base_power
    p_norm = base_power
    p_slow = base_power * (PWR_SLOW / PWR_NORMAL)
    p_rev_slow = base_power * (PWR_REV_SLOW / PWR_NORMAL)
    p_hard_rev = base_power * (PWR_HARD_REV / PWR_NORMAL)

    # Rule 1: If current Mag is low, Prev Mag was High and left -> Left hard rev, Right norm fwd, Wheels hard right (+30 deg)
    if curr_mag == "Low" and prev_mag == "High" and prev_dir == "Left":
        return 30.0, p_hard_rev, p_norm, "Rule 1"

    # Rule 2: If current Mag is low, Prev Mag was High and right -> Right hard rev, Left norm fwd, Wheels hard left (-30 deg)
    if curr_mag == "Low" and prev_mag == "High" and prev_dir == "Right":
        return -30.0, p_norm, p_hard_rev, "Rule 2"

    # Rule 3: If current Mag is high & left, Prev Mag was normal -> Wheels hard left (-30 deg), Right norm fwd, Left rev slow
    if curr_mag == "High" and curr_dir == "Left" and prev_mag == "Normal":
        return -30.0, p_rev_slow, p_norm, "Rule 3"

    # Rule 4: If current Mag is high & right, Prev Mag was normal -> Wheels hard right (+30 deg), Left norm fwd, Right rev slow
    if curr_mag == "High" and curr_dir == "Right" and prev_mag == "Normal":
        return 30.0, p_norm, p_rev_slow, "Rule 4"

    # Rule 5: If current Mag is normal & center, Prev reading was center -> Both norm fwd, Wheels straight (0 deg)
    if curr_mag == "Normal" and curr_dir == "Center" and prev_dir == "Center":
        return 0.0, p_norm, p_norm, "Rule 5"

    # Rule 6: If current Mag is normal & center, Prev reading was right -> Wheels slightly left (-10 deg), Right norm fwd, Left slow fwd
    if curr_mag == "Normal" and curr_dir == "Center" and prev_dir == "Right":
        return -10.0, p_slow, p_norm, "Rule 6"

    # Rule 7: If current Mag is normal & center, Prev reading was left -> Wheels slightly right (+10 deg), Left norm fwd, Right slow fwd
    if curr_mag == "Normal" and curr_dir == "Center" and prev_dir == "Left":
        return 10.0, p_norm, p_slow, "Rule 7"

    # Rule 8: If current Mag is normal & right, Prev reading was center -> Wheels right (+20 deg), Left norm fwd, Right slow fwd
    if curr_mag == "Normal" and curr_dir == "Right" and prev_dir == "Center":
        return 20.0, p_norm, p_slow, "Rule 8"

    return 0.0, p_norm, p_norm, None


# ================================================================ Sensors
SENSOR_X = np.array([-2.0, 0.0, 2.0])   # cm, left, middle, right sensor across the bar
TAPE_HALF = 0.95                        # cm, half width of 19 mm electrical tape
FOOT = 0.6                              # cm, sensor footprint radius
MIN_TOTAL = 0.15                        # total darkness below this = line not seen
WIDE_TOTAL = 1.6                        # one tape gives at most 1.0, so above 1.6 = tape across the bar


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


# ================================================================ Controller with 3D Rules & Corner states
CTRL_DT_V1 = 0.05      # s, v1 control loop
CTRL_DT_V2 = 0.02      # s, v2 control loop (sees a 19 mm tape crossing at least once)
ALPHA_R = 0.15         # EMA on the error rate
LOST_STOP_V1 = 1.5     # s, v1 stops after this long without the line

TURN_POWER = 15.0      # % power while turning at a corner or searching
FWD_ARC = 14.0         # cm forward at full lock per turn segment
REV_ARC = 10.0         # cm backward at the opposite lock per reverse segment
MIN_ROT = 40.0         # deg the car must turn (dead reckoning) after a CORNER PATTERN before it accepts the line
MAX_TRIES = 6          # forward/reverse cycles (about 450 deg of rotation) before giving up
WIDE_COOLDOWN = 0.5    # s, ignore corner patterns right after a turn (crossing the tape steeply looks wide)
SETTLE = 1.0           # s, stay at turning speed after a corner while the car lines up with the new leg


class Follower:
    """One control step per call. mode = 'v2', 'v1', 'crisp', or '3d_rules'."""

    def __init__(self, mode="v2", power=25.0, k_speed=0.9):
        self.mode, self.base, self.k_speed = mode, float(power), k_speed
        self.dt = CTRL_DT_V2 if mode in ("v2", "3d_rules") else CTRL_DT_V1
        self.e_prev, self.rate, self.angle = 0.0, 0.0, 0.0
        self.prev_dark = np.array([0.0, 0.0, 0.0])
        self.side = 0                 # -1 = line went left, +1 = right, 0 = unknown
        self.state, self.t_state, self.lost, self.tries = "TRACK", 0.0, 0.0, 0
        self.t_last_turn = -10.0
        self.rot, self.min_rot = 0.0, MIN_ROT
        self.events = []

    def _go(self, state, t):
        if state != self.state:
            self.events.append((round(t, 2), self.state, state, self.side))
        self.state, self.t_state = state, t

    def step(self, dark, t, dt):
        """Returns (angle_deg, left_power, right_power, seen). Negative power = reverse."""
        dark = np.asarray(dark, float)
        if self.mode == "3d_rules":
            return self._step_3d_rules(dark, t, dt)
        elif self.mode in ("v1", "crisp"):
            a, pw, seen = self._step_v1(dark, dt)
            return a, pw, pw, seen
        else:
            a, pw, seen = self._step_v2(dark, t, dt)
            return a, pw, pw, seen

    def _step_3d_rules(self, dark, t, dt):
        """Step function incorporating the 3D Preliminary Rules."""
        total = dark.sum()
        seen = total >= MIN_TOTAL

        # Evaluate preliminary 3D rules
        angle, left_pw, right_pw, rule = evaluate_3d_preliminary_rules(dark, self.prev_dark, self.base)
        self.prev_dark = dark.copy()

        if rule is not None:
            self.angle = angle
            return angle, left_pw, right_pw, seen

        # Fallback to standard FIS tracking if no specific discrete rule triggered
        e, _ = line_error(dark, self.e_prev)
        self.rate += ALPHA_R * ((e - self.e_prev) / dt - self.rate)
        self.e_prev = e
        self.angle = evaluate(e, self.rate)
        pw = self.base * evaluate_speed(e, self.rate) / 100.0
        return self.angle, pw, pw, seen

    # ---------- v1 behaviour, kept for comparison
    def _step_v1(self, dark, dt):
        e, seen = line_error(dark, self.e_prev)
        self.rate += ALPHA_R * ((e - self.e_prev) / dt - self.rate)
        self.angle = crisp_angle(dark, self.angle) if self.mode == "crisp" else evaluate(e, self.rate)
        self.e_prev = e
        self.lost = 0.0 if seen else self.lost + dt
        if self.lost > LOST_STOP_V1:
            self.state = "STOP"
            return self.angle, 0.0, seen
        return self.angle, self.base, seen

    # ---------- v2 behaviour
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
            self.rot += abs(np.degrees(v / 9.5 * np.tan(np.radians(self.angle)) * dt))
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


# ================================================================ Robot Execution
CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grayscale_cal.json")


def calibrate():
    from picarx import Picarx
    px = Picarx()

    def avg(n=40):
        vals = np.array([px.get_grayscale_data() for _ in range(n)], float)
        return vals.mean(axis=0).tolist()

    input("Place ALL THREE sensors over the white floor, then press Enter ")
    white = avg()
    input("Place ALL THREE sensors over the black tape (use a corner where the tape overlaps), then press Enter ")
    black = avg()
    json.dump({"white": white, "black": black}, open(CAL_FILE, "w"), indent=2)
    print("white =", [round(v) for v in white], " black =", [round(v) for v in black])
    print("saved", CAL_FILE)


def load_calibration():
    if not os.path.exists(CAL_FILE):
        print("No grayscale calibration found (%s)." % CAL_FILE)
        ans = input("Calibrate now? [Y/n] ").strip().lower()
        if ans not in ("", "y", "yes"):
            raise SystemExit("Run first:  sudo python3 fuzzy_line_fis_v2.py --calibrate")
        calibrate()
    cal = json.load(open(CAL_FILE))
    return np.array(cal["white"], float), np.array(cal["black"], float)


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

                # Apply steering angle
                px.set_dir_servo_angle(angle)

                # Apply individual tank motor speeds based on configurable channels & signs
                set_tank_motors(px, left_pw, right_pw)

                wr.writerow([round(t, 3)] + [round(v, 3) for v in dark] +
                            [round(angle, 1), round(left_pw, 1), round(right_pw, 1), ctl.state, mode])
                print("t=%5.2f  dark=%s  %-7s angle=%+5.1f  L_pw=%5.1f R_pw=%5.1f"
                      % (t, np.round(dark, 2), ctl.state, angle, left_pw, right_pw))
                time.sleep(ctl.dt)
        except KeyboardInterrupt:
            pass
        finally:
            px.stop()
            px.set_dir_servo_angle(0)
            print("log saved to %s" % log_file)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--robot", action="store_true")
    ap.add_argument("--v1", action="store_true")
    ap.add_argument("--crisp", action="store_true")
    ap.add_argument("--rules3d", action="store_true", help="Use 3D Preliminary Rules controller")
    ap.add_argument("--power", type=float, default=25.0)
    args = ap.parse_args()

    mode = "crisp" if args.crisp else "v1" if args.v1 else "3d_rules" if args.rules3d else "v2"

    if args.calibrate:
        calibrate()
    elif args.robot:
        run_robot(mode, args.power)
    else:
        # Test evaluation of preliminary 3D rules
        test_curr = np.array([0.0, 0.0, 0.0])  # Low
        test_prev = np.array([0.8, 0.0, 0.0])  # High, Left
        ang, l_pw, r_pw, r_name = evaluate_3d_preliminary_rules(test_curr, test_prev, 25.0)
        print(f"Test Rule Evaluation: {r_name} -> Steer Angle: {ang}°, Left Motor: {l_pw}%, Right Motor: {r_pw}%")
