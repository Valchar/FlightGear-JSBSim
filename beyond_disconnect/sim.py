"""JSBSim C172P simulator core shared by every controller (PID, scheduled PID, recovery script, PPO, SAC).

The reset and stepping order is copied from the October 26, 2026 evidence runners
(outputs/pid_baseline/run_baseline.py and outputs/pid_robustness/run_robustness.py) so the recorded
PID results can be reproduced exactly through this shared interface. Change the order of property
writes here only together with a new regression run.

Timing contract: physics 120 Hz, control 10 Hz, 12 physics steps per decision, 600 decisions (60 s).
"""
from __future__ import annotations

import os

os.environ['JSBSIM_DEBUG'] = '0'  # same as the evidence runners; must precede the jsbsim import
import jsbsim  # noqa: E402
import numpy as np  # noqa: E402
from math import isfinite  # noqa: E402

from .scenarios import Scenario  # noqa: E402

PHYSICS_HZ = 120
CONTROL_HZ = 10
SUBSTEPS = PHYSICS_HZ // CONTROL_HZ  # 12
DECISION_DT = 0.1  # the evidence runners use the literal 0.1 (not 1/CONTROL_HZ) in time and integrator terms
EPISODE_DECISIONS = 600
NOMINAL_ALTITUDE_FT = 5000.0
NOMINAL_CAS_KT = 100.0

ACTUATORS = ('aileron', 'elevator', 'rudder', 'throttle')
COMMAND_LOW = np.array([-1.0, -1.0, -1.0, 0.0])
COMMAND_HIGH = np.array([1.0, 1.0, 1.0, 1.0])

# Experimental autopilot-disconnect envelope (study thresholds, not certified autopilot limits).
ENVELOPE_BANK_DEG = 45.0
ENVELOPE_PITCH_UP_DEG = 25.0
ENVELOPE_PITCH_DOWN_DEG = -20.0
LOAD_LIMIT_G = 3.8

# Properties read after every physics step, in this column order.
SUBSTEP_FIELDS = ('time_s', 'phi_deg', 'theta_deg', 'cas_kt', 'altitude_ft', 'nz_g', 'stall_warn', 'stall_hyst')
_SUBSTEP_PROPS = ('attitude/phi-deg', 'attitude/theta-deg', 'velocities/vc-kts', 'position/h-sl-ft',
                  'accelerations/Nz', 'systems/stall-warn-norm', 'aero/stall-hyst-norm')

# Raw state available to controllers at each decision. The RL observation is a fixed scaling of these.
STATE_PROPS = {
    'phi_rad': 'attitude/phi-rad',
    'theta_rad': 'attitude/theta-rad',
    'p_rad_s': 'velocities/p-rad_sec',
    'q_rad_s': 'velocities/q-rad_sec',
    'r_rad_s': 'velocities/r-rad_sec',
    'alpha_rad': 'aero/alpha-rad',
    'beta_rad': 'aero/beta-rad',
    'cas_kt': 'velocities/vc-kts',
    'nz_g': 'accelerations/Nz',
    'stall_warn': 'systems/stall-warn-norm',
}


def _payload(f, weight_lb, x_in):
    f['inertia/pointmass-weight-lbs[2]'] = weight_lb
    for axis, v in [('X', x_in), ('Y', 0), ('Z', 24)]:
        f['inertia/pointmass-location-' + axis + '-inches[2]'] = v


class C172Simulator:
    """One independent JSBSim instance. Use one simulator per environment worker."""

    def __init__(self, terminate_below_agl_ft: float | None = None):
        # The nominal-baseline runner additionally stopped after a decision ending below 100 ft AGL.
        # The robustness runner did not. Neither rule fired in any recorded episode.
        self.terminate_below_agl_ft = terminate_below_agl_ft
        self.fdm = None

    # ------------------------------------------------------------------ reset
    def reset(self, scenario: Scenario) -> dict:
        f = jsbsim.FGFDMExec(None)
        f.set_debug_level(0)
        assert f.load_model('c172p')
        f.set_dt(1 / PHYSICS_HZ)
        f['ic/h-sl-ft'] = NOMINAL_ALTITUDE_FT
        f['ic/vc-kts'] = NOMINAL_CAS_KT
        assert f.run_ic()
        f['propulsion/set-running'] = -1
        f['simulation/do_simple_trim'] = 1
        trim = np.array([f['fcs/' + s + '-cmd-norm'] for s in ACTUATORS])
        trim_pitch_deg = f['attitude/theta-deg']
        nominal_weight = f['inertia/weight-lbs']
        nominal_cg = f['inertia/cg-x-in']

        if scenario.sim_seed is not None:
            f['simulation/randomseed'] = scenario.sim_seed
            f['atmosphere/randomseed'] = scenario.sim_seed
        if scenario.upset_bank_deg is not None:
            alpha = f['aero/alpha-deg']
            f['ic/phi-deg'] = scenario.upset_bank_deg
            f['ic/theta-deg'] = scenario.upset_pitch_deg
            f['ic/alpha-deg'] = alpha
            f['ic/beta-deg'] = 0
            f['ic/vc-kts'] = NOMINAL_CAS_KT
            for p in ['p', 'q', 'r']:
                f['ic/' + p + '-rad_sec'] = 0
            assert f.run_ic()
            f['propulsion/set-running'] = -1
            for s, v in zip(ACTUATORS, trim):
                f['fcs/' + s + '-cmd-norm'] = float(v)
        if scenario.event_s == 0:
            if scenario.payload_lb is not None:
                _payload(f, scenario.payload_lb, scenario.payload_x_in)
            if scenario.pilot_x_in is not None:
                f['inertia/pointmass-location-X-inches'] = scenario.pilot_x_in
        if scenario.turbulence_severity is not None:
            f['atmosphere/turb-type'] = 3
            f['atmosphere/turbulence/milspec/windspeed_at_20ft_AGL-fps'] = scenario.turbulence_windspeed_fps
            f['atmosphere/turbulence/milspec/severity'] = scenario.turbulence_severity

        self.fdm = f
        self._cache_nodes(f)
        self.scenario = scenario
        self.trim = trim
        self.trim_pitch_deg = trim_pitch_deg
        self.decision = 0
        self.event_applied = False
        self.stop = 'running'
        return dict(trim=trim.copy(), trim_pitch_deg=trim_pitch_deg, nominal_weight_lb=nominal_weight,
                    nominal_cg_in=nominal_cg,
                    initial=[f['attitude/phi-deg'], f['attitude/theta-deg'], f['velocities/vc-kts'], f['position/h-sl-ft']])

    def _cache_nodes(self, f):
        """Property nodes for the per-step reads and writes. Reading node.get_double_value() returns the same double as
        f[name] (both go through the node's getDoubleValue); it only skips the string lookup, which dominated the step."""
        pm = f.get_property_manager()
        node = lambda name: pm.get_node(name, False)  # noqa: E731
        self._n_cmd = [node('fcs/' + a + '-cmd-norm') for a in ACTUATORS]
        self._n_sub = [node(p) for p in _SUBSTEP_PROPS]
        self._n_agl = node('position/h-agl-ft')
        self._n_wow = [node('gear/unit[%d]/WOW' % k) for k in range(3)]
        self._n_state = [(k, node(p)) for k, p in STATE_PROPS.items()]
        self._n_mass = (node('inertia/weight-lbs'), node('inertia/cg-x-in'))
        missing = [n for n in [*self._n_cmd, *self._n_sub, self._n_agl, *self._n_wow, *self._n_mass]
                   + [n for _, n in self._n_state] if n is None]
        assert not missing, 'property node missing'

    # ------------------------------------------------------------------ queries
    def target_deg(self, decision: int | None = None) -> np.ndarray:
        """Commanded (bank, pitch) in degrees for a decision index, built exactly as in the runners."""
        i = self.decision if decision is None else decision
        s = self.scenario
        seg = s.commands[min(i // s.segment_decisions, len(s.commands) - 1)]
        if s.pitch_relative_to_trim:
            return np.array(seg) + np.array([0, self.trim_pitch_deg])
        return np.array(seg, dtype=float)

    def state(self) -> dict:
        return {k: n.get_double_value() for k, n in self._n_state}

    # ------------------------------------------------------------------ step
    def step(self, command) -> dict:
        """Apply one absolute command [aileron, elevator, rudder, throttle] and run 12 physics steps.

        `command` is clipped to the actuator limits; the clipped value is what reaches JSBSim and is logged.
        Returns the per-physics-step samples (array with SUBSTEP_FIELDS columns) and the stop reason.
        """
        assert self.stop == 'running', 'episode already ended; call reset()'
        f, s, i = self.fdm, self.scenario, self.decision
        t = i * DECISION_DT
        if s.event_s > 0 and t >= s.event_s and not self.event_applied:
            _payload(f, s.payload_lb, s.payload_x_in)
            self.event_applied = True
        command = np.clip(np.asarray(command, dtype=float), COMMAND_LOW, COMMAND_HIGH)
        for n, v in zip(self._n_cmd, command):
            n.set_double_value(float(v))

        samples = []
        stop = 'running'
        n_sub, n_agl, (w0, w1, w2) = self._n_sub, self._n_agl, self._n_wow
        for j in range(SUBSTEPS):
            if not f.run():
                stop = 'simulator_failure'
                break
            vals = [n.get_double_value() for n in n_sub]
            if not (isfinite(vals[0]) and isfinite(vals[1]) and isfinite(vals[2]) and isfinite(vals[3]) and isfinite(vals[4])):
                stop = 'nonfinite'
                break
            samples.append([t + (j + 1) / PHYSICS_HZ, *vals])
            if n_agl.get_double_value() <= 0 or w0.get_double_value() > 0 or w1.get_double_value() > 0 or w2.get_double_value() > 0:
                stop = 'ground_contact'
                break
        self.decision = i + 1
        if stop == 'running' and self.terminate_below_agl_ft is not None and f['position/h-agl-ft'] < self.terminate_below_agl_ft:
            stop = 'below_min_agl'
        if stop == 'running' and self.decision >= EPISODE_DECISIONS:
            stop = 'completed'
        self.stop = stop
        return dict(
            decision=i,
            time_s=t,
            end_time_s=t + (j + 1) / PHYSICS_HZ,  # same expression the robustness runner logged
            target_deg=self.target_deg(i),
            command=command,
            substeps_run=len(samples),
            samples=np.array(samples, dtype=float).reshape(-1, len(SUBSTEP_FIELDS)),
            weight_lb=self._n_mass[0].get_double_value(),
            cg_x_in=self._n_mass[1].get_double_value(),
            end_reads=dict(zip(('phi_deg', 'theta_deg', 'cas_kt', 'altitude_ft', 'nz_g', 'stall_warn', 'stall_hyst'),
                               [n.get_double_value() for n in n_sub])),
            stop=stop,
        )
