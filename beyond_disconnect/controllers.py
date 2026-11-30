"""Resettable classical controllers using the shared env interface.

Every controller receives the same per-decision information: `info['state']` (raw-unit values of the
quantities in the RL observation), `info['target_deg']`, and the reset-time `info['trim']`. No controller
reads the simulator directly.
"""
from __future__ import annotations

import json
import math

import numpy as np

from .scenarios import EVIDENCE_DIR

DT = 0.1  # literal used by the evidence controller


def recorded_gains():
    """Selected fixed gains (outer attitude P, roll-rate P, pitch-rate P) from the evidence config."""
    return json.loads((EVIDENCE_DIR / 'pid_baseline' / 'configuration.json').read_text())['gains']


class FixedGainPID:
    """The October 26 fixed-gain cascade: outer attitude P -> inner rate PID, rudder beta/yaw damping, speed PI.

    Arithmetic order is copied from run_robustness.Controller (and the inline loop in run_baseline.run)
    so commands reproduce bit-for-bit. Outputs absolute commands [aileron, elevator, rudder, throttle].
    """

    action_mode = 'absolute'

    def __init__(self, gains=None, frozen=False):
        self.G = list(recorded_gains() if gains is None else gains)
        self.frozen = frozen  # open-loop check: integrators still update but trim is commanded
        self.tr = None

    def reset(self, info):
        self.tr = np.asarray(info['trim'], dtype=float).copy()
        self.integ = np.zeros(2)
        self.deriv = np.zeros(2)
        self.prev = None
        self.si = 0

    def act(self, obs, info):
        s, G, target = info['state'], self.G, info['target_deg']
        angle = np.array([s['phi_rad'], s['theta_rad']])
        rate = np.array([s['p_rad_s'], s['q_rad_s']])
        desired = np.clip(G[0] * (np.radians(target) - angle), [-.6, -.25], [.6, .25])
        desired[1] *= math.cos(angle[0])
        e = desired - rate
        self.deriv = .7 * self.deriv + .3 * (np.zeros(2) if self.prev is None else (rate - self.prev) / DT)
        self.prev = rate.copy()
        kp = np.array(G[1:])
        candidate = np.clip(self.integ + DT * e, -.4, .4)
        u = kp * (e + .25 * candidate - .015 * self.deriv)
        self.integ = np.where((abs(u) < .95) | (u * e < 0), candidate, self.integ)
        u = kp * (e + .25 * self.integ - .015 * self.deriv)
        self.si = np.clip(self.si + (100 - s['cas_kt']) * DT, -30, 30)
        a = np.clip(self.tr + np.array([u[0], -u[1], .6 * s['beta_rad'] - .08 * s['r_rad_s'],
                                        .025 * (100 - s['cas_kt']) + .003 * self.si]), [-1, -1, -1, 0], [1, 1, 1, 1])
        if self.frozen:
            a = self.tr.copy()
        return a


class ConstantPolicy:
    """Replays a fixed absolute command sequence (for old-vs-new replay checks)."""

    action_mode = 'absolute'

    def __init__(self, commands):
        self.commands = np.asarray(commands, dtype=float)

    def reset(self, info):
        self.k = 0

    def act(self, obs, info):
        a = self.commands[min(self.k, len(self.commands) - 1)]
        self.k += 1
        return a
