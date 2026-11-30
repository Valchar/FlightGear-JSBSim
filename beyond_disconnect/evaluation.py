"""Task metrics computed from an env episode log; independent of the reward.

Two scoring conventions exist in the evidence and both are kept, named after their source runner:

* `baseline_*` (pid_baseline/run_baseline.py): one row per decision; RMSE over decision-end samples;
  stall = stall-warn only; envelope time counted per physics step.
* `robustness_*` (pid_robustness/run_robustness.py): physics-rate RMSE and safety accumulation;
  stall = stall-warn OR stall-hysteresis; strict upset success; 5 s dwell windows.

The formulas, including float accumulation order, are copied from those runners so recorded metrics
reproduce exactly. New results should use the robustness convention (physics-rate scoring).
"""
from __future__ import annotations

import numpy as np

from . import sim as S

D = 0.1
BASELINE_ROW_FIELDS = ['time_s', 'roll_target_deg', 'pitch_target_deg', 'roll_deg', 'pitch_deg', 'cas_kt', 'altitude_ft',
                       'peak_g_interval', 'stall_warning_interval_max', 'outside_envelope_interval_s',
                       'aileron', 'elevator', 'rudder', 'throttle']
ROBUSTNESS_ROW_FIELDS = ['time_s', 'roll_target_deg', 'pitch_target_deg', 'roll_deg', 'pitch_deg', 'cas_kt', 'altitude_ft',
                         'g_end_interval', 'stall_warning_end_interval', 'stall_hyst_end_interval', 'weight_lb', 'cg_x_in',
                         'aileron', 'elevator', 'rudder', 'throttle']


# ---------------------------------------------------------------- nominal-baseline convention
def baseline_rows(log):
    rows = []
    for st in log['steps']:
        smp = st['samples'].tolist()
        e = st['end_reads']
        peak = -1e9
        stall = 0
        outside = 0
        for (_, phi, theta, _, _, n, sw, _) in smp:
            peak = max(peak, n)
            stall = max(stall, sw)
            outside += int(abs(phi) > 45 or theta > 25 or theta < -20 or sw > 0)
        rows.append([(st['decision'] + 1) * D, *st['target_deg'], e['phi_deg'], e['theta_deg'], e['cas_kt'],
                     e['altitude_ft'], peak, stall, outside / 120, *st['command']])
    return rows


def baseline_metrics(log, name):
    x = np.array(baseline_rows(log))
    rms = np.sqrt(np.mean((x[:, 3:5] - x[:, 1:3]) ** 2, axis=0))
    return dict(name=name, roll_rmse_deg=float(rms[0]), pitch_rmse_deg=float(rms[1]), duration_s=len(x) * D,
                peak_g=float(max(x[:, 7])), stall_warning_s=float(sum(x[:, 8] > 0) * D),
                outside_envelope_s=float(sum(x[:, 9])), altitude_change_ft=float(x[-1, 6] - 5000),
                min_cas_kt=float(min(x[:, 5])), max_cas_kt=float(max(x[:, 5])),
                surface_saturation_fraction=float(np.mean(abs(x[:, 10:13]) >= .999)),
                action_total_variation=float(abs(np.diff(x[:, 10:], axis=0)).sum()))


def baseline_tuning_score(metrics_list):
    return float(np.mean([m['roll_rmse_deg'] + 2 * m['pitch_rmse_deg'] + 100 * (60 - m['duration_s']) + m['outside_envelope_s']
                          for m in metrics_list]))


# ---------------------------------------------------------------- robustness convention
def robustness_rows(log):
    rows = []
    for st in log['steps']:
        e = st['end_reads']
        rows.append([st['end_time_s'], *st['target_deg'], e['phi_deg'], e['theta_deg'], e['cas_kt'], e['altitude_ft'],
                     e['nz_g'], e['stall_warn'], e['stall_hyst'], st['weight_lb'], st['cg_x_in'], *st['command']])
    return rows


def robustness_metrics(log, case=None):
    """Per-episode metrics with the robustness runner's definitions. `case` is the original case dict, if any."""
    sc = log['scenario']
    case = case or sc.extra.get('original_case') or {}
    event_s = sc.event_s
    peak, ming, stall_s, envelope_s, overspeed_s, minh = -1e9, 1e9, 0, 0, 0, 5000
    dwell, recovered, post_dwell, return_time = 0, None, 0, None
    samples = []
    stop = 'completed'
    for st in log['steps']:
        target = st['target_deg']
        event_applied = event_s > 0 and st['time_s'] >= event_s
        for (tm, phi, theta, v, h, n, sw, sh) in st['samples'].tolist():
            peak = max(peak, n); ming = min(ming, n); minh = min(minh, h)
            stalled = sw > 0 or sh > 0
            stall_s += stalled / 120
            envelope_s += (abs(phi) > 45 or theta > 25 or theta < -20 or stalled) / 120
            overspeed_s += (v > 163) / 120
            dwell = dwell + 1 / 120 if abs(phi) <= 10 and abs(theta) <= 10 else 0
            if dwell >= 5 - 1e-8 and recovered is None:
                recovered = tm
            if event_s > 0 and event_applied:
                post_dwell = post_dwell + 1 / 120 if abs(phi - target[0]) <= 2 and abs(theta - target[1]) <= 2 and abs(v - 100) <= 5 else 0
                if post_dwell >= 5 - 1e-8 and return_time is None:
                    return_time = tm - event_s
            samples.append([tm, phi - target[0], theta - target[1]])
        if st['stop'] not in ('running', 'completed'):
            stop = st['stop']
    x = np.array(robustness_rows(log))
    ss = np.array(samples)
    rmse = np.sqrt(np.mean(ss[:, 1:] ** 2, axis=0)) if len(ss) else [float('nan')] * 2
    success = recovered is not None and stall_s == 0 and peak <= S.LOAD_LIMIT_G and stop == 'completed'
    initial = log['reset']['initial']
    return dict(name=sc.name, family=sc.family, seed=case.get('seed', sc.sim_seed), severity=case.get('severity', ''),
                initial_bank_deg=initial[0], initial_pitch_deg=initial[1], initial_cas_kt=initial[2],
                duration_s=float(x[-1, 0]), termination=stop, roll_rmse_deg=float(rmse[0]), pitch_rmse_deg=float(rmse[1]),
                attitude_recovery_time_s=recovered,
                strict_recovery_success=bool(success) if sc.family == 'upset' else None,
                peak_g=float(peak), min_g=float(ming), stall_s=float(stall_s), outside_envelope_s=float(envelope_s),
                above_163kt_s=float(overspeed_s), max_altitude_loss_ft=float(5000 - minh),
                final_altitude_change_ft=float(x[-1, 6] - 5000), weight_after_first_step_lb=float(x[0, 10]),
                cg_after_first_step_in=float(x[0, 11]), final_weight_lb=float(x[-1, 10]), final_cg_in=float(x[-1, 11]),
                nominal_weight_lb=log['reset']['nominal_weight_lb'], nominal_cg_in=log['reset']['nominal_cg_in'],
                return_after_event_s=return_time, action_total_variation=float(abs(np.diff(x[:, 12:], axis=0)).sum()))
