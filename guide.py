"""Module 2 - Guide & capture: rules -> ONE instruction -> automatic capture.

Each rule limits one measurement from check.py with "min", "max" or "max_abs",
e.g. {"max_abs": 11} on head_tilt. The limits live in config.json (fitted by benchmark.py).
Background and cropping are not rules: finish.py fixes those in software.
"""

from collections import deque
from time import monotonic

import numpy as np

# Rules in the order the user should fix them.
RULE_ORDER = [
    "distance_cm", "face_height", "offset_x", "offset_y", "head_turn", "head_nod",
    "head_tilt", "eye_closure", "gaze_x", "brightness", "shadow_ratio", "sharpness",
]
FIXED_INSTRUCTIONS = {
    "face_height": "Move a little closer",
    "head_turn": "Face the camera straight on",
    "head_tilt": "Straighten your head",
    "eye_closure": "Open your eyes",
    "gaze_x": "Look directly into the camera lens",
    "shadow_ratio": "Uneven light - turn toward the light",
    "sharpness": "Hold still - the image is blurry",
}


def passes(value, rule):
    """True if value is within the rule's limits. NaN (could not measure) fails. Works on arrays."""
    value = np.asarray(value, dtype=float)
    if "max_abs" in rule:
        return np.abs(value) <= rule["max_abs"]
    return (value >= rule.get("min", -np.inf)) & (value <= rule.get("max", np.inf))


def instruction(name, value, rule):
    """What to tell the user when rule `name` fails. The camera faces the user,
    so the image's right is the user's left."""
    if name == "distance_cm":
        return f"Step back - {value:.0f} cm is too close"
    if name == "offset_x":
        return "Move slightly to your right" if value > 0 else "Move slightly to your left"
    if name == "offset_y":
        return "Move down a little" if value < rule["min"] else "Move up a little"
    if name == "head_nod":
        return "Raise your chin a little" if value > rule["max"] else "Lower your chin a little"
    if name == "brightness":
        if value < rule["min"]:
            return "Too dark - add light in front of you"
        return "Too bright - move away from the light"
    return FIXED_INSTRUCTIONS[name]


def evaluate(measurements, rules):
    """List of (rule name, passed, instruction), in fixing order."""
    if measurements is None:
        return [("face", False, "Move into the frame")]
    results = []
    for name in RULE_ORDER:
        if name not in rules:
            continue
        value = measurements.get(name, np.nan)
        if value is None:          # not measured, e.g. distance when the camera is unknown
            continue
        passed = bool(passes(value, rules[name]))
        results.append((name, passed, instruction(name, value, rules[name])))
    return results


class Coach:
    """Smooths pass/fail over recent frames and decides when to take the photo."""

    SMOOTH = 5    # a rule passes if it passed in most of the last SMOOTH frames (no flicker)
    HOLD_SECONDS = 1.2
    MIN_PASSING_FRAMES = 6
    MAX_FRAME_GAP = 0.75  # a stalled stream cannot count as time spent holding still

    def __init__(self, rules):
        self.rules = rules
        self.reset()

    def reset(self):
        self.history = {}      # rule name -> recent pass/fail values
        self.last_frame_at = None
        self.clear_hold()

    def clear_hold(self):
        self.hold_started_at = None
        self.passing_frames = 0
        self.best_frame = None
        self.progress = 0.0

    def update(self, frame, measurements):
        """Returns (checks, instruction or None if all pass, (frame, measurements) to capture or None)."""
        now = monotonic()
        if self.last_frame_at is not None and now - self.last_frame_at > self.MAX_FRAME_GAP:
            self.reset()
        self.last_frame_at = now
        if measurements is None:
            self.history.clear()

        checks = []
        raw_checks = evaluate(measurements, self.rules)
        for name, passed, text in raw_checks:
            recent = self.history.setdefault(name, deque(maxlen=self.SMOOTH))
            recent.append(passed)
            checks.append((name, sum(recent) > len(recent) / 2, text))

        failing = [text for name, passed, text in checks if not passed]
        raw_failing = [text for _, passed, text in raw_checks if not passed]
        if raw_failing:
            self.clear_hold()
            return raw_checks, (failing or raw_failing)[0], None

        if self.hold_started_at is None:
            self.hold_started_at = now
        self.passing_frames += 1
        if self.best_frame is None or measurements["sharpness"] > self.best_frame[1]["sharpness"]:
            self.best_frame = frame, measurements
        self.progress = min((now - self.hold_started_at) / self.HOLD_SECONDS,
                            self.passing_frames / self.MIN_PASSING_FRAMES, 1.0)
        if self.progress < 1:
            return raw_checks, None, None
        sharpest = self.best_frame
        self.clear_hold()
        return raw_checks, None, sharpest
