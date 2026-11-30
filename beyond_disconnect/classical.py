"""Milestone 3: stronger classical baselines (gate configs/m3_classical_v1.json).

All controllers use the shared interface of controllers.FixedGainPID: reset(info) and act(obs, info), reading only
info['state'], info['target_deg'] and the reset-time info['trim']; same 10 Hz decisions and actuator limits as every other
controller; absolute commands [aileron, elevator, rudder, throttle].

ParamPID      the October cascade (outer attitude P -> inner rate PID, rudder beta/yaw damping, speed PI) with every constant
              exposed as a parameter, plus optional features, each off by default:
                - separate outer gains and rate limits per axis (October: 1.8 and 0.6 / 0.25 rad/s);
                - a rate-limited pitch reference computed from the targets (as given to PPO from reward v9 on);
                - turn compensation: pitch-rate feedforward (g / V) sin^2(phi) / cos(phi) for a level turn;
                - gain schedule: inner gains x clip((100 kt / CAS)^n, 0.5, 2) (control power scales with dynamic pressure),
                  and pitch inner gain x clip(1 + k_load x elevator-trim offset, 0.5, 2), where the offset is a 5 s moving
                  average of the elevator command minus the reset trim: an observable proxy for CG/weight changes, which
                  shift the elevator needed to hold attitude.
              With the October parameters and every feature off it reproduces FixedGainPID bit for bit (checked by
              scripts/check_m3.py).
ScriptedRecovery
              an experimental upset-recovery state machine wrapped around a ParamPID, following FAA-style recovery
              principles: unload while badly banked or inverted, roll the shortest way to wings level, then recover pitch
              with load protection, with power managed by nose attitude and airspeed. It hands back to the tracking ParamPID
              once bank and pitch have stayed within the exit tolerance for the hold time. Inside the trigger envelope it is
              identical to its tracking ParamPID. Not a certified pilot procedure.
"""
from __future__ import annotations

import math

import numpy as np

DT = 0.1
G0 = 9.80665
KT = 0.514444

OCTOBER = dict(k_phi=1.8, k_theta=1.8, p_max=.6, q_max=.25, kp_p=1.5, kp_q=1.2, ki=.25, kd=.015, df=.7, dfn=.3, ilim=.4,
               k_beta=.6, k_r=.08, k_v=.025, ki_v=.003, si_lim=30.0,
               pitch_ref_rate_deg_s=0.0, turn_comp=0.0, sched_n=0.0, k_load=0.0)


class ParamPID:
    action_mode = 'absolute'

    def __init__(self, **params):
        unknown = set(params) - set(OCTOBER)
        assert not unknown, unknown
        self.P = dict(OCTOBER, **params)

    def reset(self, info):
        P = self.P
        self.tr = np.asarray(info['trim'], dtype=float).copy()
        self.integ = np.zeros(2)
        self.deriv = np.zeros(2)
        self.prev = None
        self.si = 0
        self.pref = float(info['target_deg'][1])
        self.elev_avg = 0.0
        self.Kout = np.array([P['k_phi'], P['k_theta']])
        self.lim = np.array([P['p_max'], P['q_max']])
        self.kp0 = np.array([P['kp_p'], P['kp_q']])

    def act(self, obs, info):
        P, s, target = self.P, info['state'], info['target_deg']
        if P['pitch_ref_rate_deg_s'] > 0:
            lim = P['pitch_ref_rate_deg_s'] * DT
            self.pref += min(lim, max(-lim, float(target[1]) - self.pref))
            target = np.array([target[0], self.pref])
        angle = np.array([s['phi_rad'], s['theta_rad']])
        rate = np.array([s['p_rad_s'], s['q_rad_s']])
        desired = np.clip(self.Kout * (np.radians(target) - angle), -self.lim, self.lim)
        desired[1] *= math.cos(angle[0])
        if P['turn_comp']:
            v = max(s['cas_kt'], 40.0) * KT
            c = max(math.cos(angle[0]), 0.3)
            desired[1] += P['turn_comp'] * G0 / v * math.sin(angle[0]) ** 2 / c
        e = desired - rate
        self.deriv = P['df'] * self.deriv + P['dfn'] * (np.zeros(2) if self.prev is None else (rate - self.prev) / DT)
        self.prev = rate.copy()
        kp = self.kp0
        if P['sched_n'] or P['k_load']:
            f = min(2.0, max(0.5, (100.0 / max(s['cas_kt'], 40.0)) ** P['sched_n']))
            fl = min(2.0, max(0.5, 1.0 + P['k_load'] * self.elev_avg))
            kp = self.kp0 * np.array([f, f * fl])
        candidate = np.clip(self.integ + DT * e, -P['ilim'], P['ilim'])
        u = kp * (e + P['ki'] * candidate - P['kd'] * self.deriv)
        self.integ = np.where((abs(u) < .95) | (u * e < 0), candidate, self.integ)
        u = kp * (e + P['ki'] * self.integ - P['kd'] * self.deriv)
        self.si = np.clip(self.si + (100 - s['cas_kt']) * DT, -P['si_lim'], P['si_lim'])
        a = np.clip(self.tr + np.array([u[0], -u[1], P['k_beta'] * s['beta_rad'] - P['k_r'] * s['r_rad_s'],
                                        P['k_v'] * (100 - s['cas_kt']) + P['ki_v'] * self.si]), [-1, -1, -1, 0], [1, 1, 1, 1])
        if P['k_load']:
            self.elev_avg += (a[1] - self.tr[1] - self.elev_avg) * (DT / 5.0)
        return a


RECOVERY_DEFAULT = dict(trig_bank_deg=60.0, trig_pitch_up_deg=30.0, trig_pitch_down_deg=-25.0,
                        unload_bank_deg=90.0, p_rec=1.2, k_roll=2.5, kp_p_rec=1.5, q_rec=0.5, k_pitch=2.0, kp_q_rec=1.2,
                        nz_max=3.0, k_nz=0.25, nz_unload=0.5, exit_tol_deg=10.0, exit_hold_s=0.5,
                        nose_low_deg=-5.0, nose_high_deg=10.0)


class ScriptedRecovery:
    """Recovery state machine around a tracking ParamPID (see module docstring). Phases:
    'track'  -> the tracking ParamPID; enter 'recover' when |bank| > trig_bank_deg or pitch outside the trigger band.
    'recover', each decision, in priority order:
       roll: desired roll rate toward wings level by the shortest way, k_roll x (-wrapped bank), limited to +/- p_rec;
       pitch: while |bank| > unload_bank_deg, hold the load near nz_unload (unload, do not pull while inverted); otherwise
              pull/push toward level pitch (k_pitch x (0 - theta), limited to +/- q_rec, x cos(bank));
       load protection: the elevator is pushed by k_nz per g above nz_max;
       power: idle while nose-low (theta < nose_low_deg) or above 120 kt, full while nose-high (theta > nose_high_deg) or below
              75 kt, otherwise the tracking speed law;
       exit: bank and pitch within exit_tol_deg of level for exit_hold_s -> back to 'track' (tracker integrators reset).
    """

    action_mode = 'absolute'

    def __init__(self, tracker_params=None, **rec):
        unknown = set(rec) - set(RECOVERY_DEFAULT)
        assert not unknown, unknown
        self.R = dict(RECOVERY_DEFAULT, **rec)
        self.tracker = ParamPID(**(tracker_params or {}))

    def reset(self, info):
        self.info0 = info
        self.tracker.reset(info)
        self.tr = np.asarray(info['trim'], dtype=float).copy()
        self.mode, self.hold = 'track', 0.0
        self.n_recoveries = 0

    def _triggered(self, s):
        R = self.R
        b, th = math.degrees(s['phi_rad']), math.degrees(s['theta_rad'])
        return abs(b) > R['trig_bank_deg'] or th > R['trig_pitch_up_deg'] or th < R['trig_pitch_down_deg']

    def act(self, obs, info):
        s, R = info['state'], self.R
        if self.mode == 'track':
            if not self._triggered(s):
                return self.tracker.act(obs, info)
            self.mode, self.hold = 'recover', 0.0
            self.n_recoveries += 1
        phi = math.atan2(math.sin(s['phi_rad']), math.cos(s['phi_rad']))
        th = s['theta_rad']
        p_des = min(R['p_rec'], max(-R['p_rec'], -R['k_roll'] * phi))
        ail = self.tr[0] + R['kp_p_rec'] * (p_des - s['p_rad_s'])
        if abs(math.degrees(phi)) > R['unload_bank_deg']:
            elev = self.tr[1] + R['k_nz'] * (s['nz_g'] - R['nz_unload'])
        else:
            q_des = min(R['q_rec'], max(-R['q_rec'], R['k_pitch'] * (0.0 - th))) * math.cos(phi)
            elev = self.tr[1] - R['kp_q_rec'] * (q_des - s['q_rad_s'])
            if s['nz_g'] > R['nz_max']:
                elev += R['k_nz'] * (s['nz_g'] - R['nz_max'])
        rud = self.tr[2] + .6 * s['beta_rad'] - .08 * s['r_rad_s']
        deg_th, cas = math.degrees(th), s['cas_kt']
        if deg_th < R['nose_low_deg'] or cas > 120:
            thr = 0.0
        elif deg_th > R['nose_high_deg'] or cas < 75:
            thr = 1.0
        else:
            thr = self.tr[3] + .025 * (100 - cas)
        a = np.clip(np.array([ail, elev, rud, thr]), [-1, -1, -1, 0], [1, 1, 1, 1])
        if abs(math.degrees(phi)) < R['exit_tol_deg'] and abs(deg_th) < R['exit_tol_deg']:
            self.hold += DT
            if self.hold >= R['exit_hold_s'] - 1e-9:
                self.mode = 'track'
                self.tracker.reset(dict(self.info0, target_deg=info['target_deg']))
        else:
            self.hold = 0.0
        return a
