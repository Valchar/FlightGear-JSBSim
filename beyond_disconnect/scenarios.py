"""Scenario definitions, the recorded regression cases, and seeded samplers for new episodes.

Regression cases are the exact cases of the October 26, 2026 evidence. They are already known and have
shaped discussion: keep them for regression/historical comparison, and generate fresh, disjoint manifests
for any final generalisation claim.
"""
from __future__ import annotations

import json
from dataclasses import replace, asdict, dataclass, field
from pathlib import Path

import numpy as np

EVIDENCE_DIR = Path(__file__).resolve().parents[1] / 'outputs'

TURBULENCE_COMMANDS = ((0, 0), (20, 0), (-20, 0), (0, 3), (0, -3), (0, 0))
LEVEL = ((0, 0),) * 6


@dataclass(frozen=True)
class Scenario:
    """One episode definition. Commands are (bank_deg, pitch_deg) held for `segment_decisions` each.

    With pitch_relative_to_trim=True the pitch command is an offset from the nominal trim pitch.
    """
    name: str
    family: str  # 'nominal' | 'upset' | 'loading' | 'turbulence'
    commands: tuple = LEVEL
    pitch_relative_to_trim: bool = True
    segment_decisions: int = 100
    sim_seed: int | None = None
    upset_bank_deg: float | None = None
    upset_pitch_deg: float | None = None
    payload_lb: float | None = None
    payload_x_in: float | None = None
    pilot_x_in: float | None = None
    event_s: float = 0.0
    turbulence_severity: int | None = None
    turbulence_windspeed_fps: float = 75.0
    extra: dict = field(default_factory=dict, compare=False)

    def to_dict(self):
        return asdict(self)


def _tuplify(c):
    return tuple(tuple(x) for x in c)


# ---------------------------------------------------------------- recorded nominal-baseline cases
BASELINE_TUNING_COMMANDS = (
    ((0, 0), (15, 0), (-15, 0), (0, 3), (10, -3), (0, 0)),
    ((0, 0), (-10, 2), (10, -2), (-20, 0), (0, 4), (0, 0)),
)
BASELINE_GAIN_GRID = [(a, b, c) for a in [1., 1.8] for b in [.5, 1., 1.5] for c in [.6, 1.2, 1.8]]  # itertools.product order


def generate_baseline_commands(seed: int = 20261026) -> dict:
    """Regenerate the 24 nominal evaluation command sets exactly as run_baseline.py did."""
    cases = {
        'trim_hold': [(0, 0)] * 6,
        'roll_steps': [(0, 0), (20, 0), (-20, 0), (30, 0), (-30, 0), (0, 0)],
        'pitch_steps': [(0, 0), (0, 5), (0, -5), (0, 3), (0, -3), (0, 0)],
        'combined_steps': [(0, 0), (25, 4), (-25, -4), (15, 3), (-15, -3), (0, 0)],
    }
    rng = np.random.default_rng(seed)
    for n in range(20):
        cases[f'heldout_{n:02d}'] = [(0, 0)] + [(float(rng.uniform(-30, 30)), float(rng.uniform(-5, 5))) for _ in range(4)] + [(0, 0)]
    return cases


def baseline_regression_cases() -> dict:
    """The 24 controlled nominal evaluations (names match pid_baseline/*.csv), from the evidence config."""
    cfg = json.loads((EVIDENCE_DIR / 'pid_baseline' / 'configuration.json').read_text())
    return {name: Scenario(name=name, family='nominal', commands=_tuplify(c)) for name, c in cfg['commands'].items()}


# ---------------------------------------------------------------- recorded robustness cases
def generate_robustness_cases(seed: int = 20261027) -> list:
    """Regenerate the 270 off-nominal case dicts exactly as run_robustness.py did."""
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(100):
        cases.append(dict(name=f'upset_{i:03}', family='upset', seed=1000 + i,
                          bank=float(rng.choice([-1, 1]) * rng.uniform(90, 135)), pitch=float(rng.uniform(-35, 35))))
    cases.append(dict(name='loading_control', family='loading', seed=2000))
    for pct in [.2, .25]:
        for x in [35, 95, 140]:
            cases.append(dict(name=f'loading_plus{int(pct * 100)}_x{x}', family='loading', seed=2000, payload_lb=1880 * pct, payload_x=x))
    for x in [0, 140]:
        cases.append(dict(name=f'cg_pilot_x{x}', family='loading', seed=2000, pilot_x=x))
    cases.append(dict(name='payload_step250', family='loading', seed=2000, payload_lb=250, payload_x=140, event_s=30))
    for severity in [0, 1, 2, 3, 4, 5, 6, 7]:
        for s in range(20):
            cases.append(dict(name=f'turb_s{severity}_{s:02}', family='turbulence', severity=severity, seed=3000 + s))
    return cases


def scenario_from_robustness_case(c: dict) -> Scenario:
    fam = c['family']
    common = dict(name=c['name'], family=fam, sim_seed=c['seed'], extra=dict(original_case=c))
    if fam == 'upset':
        return Scenario(commands=LEVEL, pitch_relative_to_trim=False, upset_bank_deg=c['bank'], upset_pitch_deg=c['pitch'], **common)
    if fam == 'loading':
        return Scenario(commands=LEVEL, payload_lb=c.get('payload_lb'), payload_x_in=c.get('payload_x'),
                        pilot_x_in=c.get('pilot_x'), event_s=c.get('event_s', 0), **common)
    if fam == 'turbulence':
        return Scenario(commands=TURBULENCE_COMMANDS, turbulence_severity=c['severity'], **common)
    raise ValueError(fam)


def robustness_regression_cases() -> list:
    """The 270 recorded off-nominal scenarios, in recorded order, from the evidence config."""
    cfg = json.loads((EVIDENCE_DIR / 'pid_robustness' / 'configuration.json').read_text())
    return [scenario_from_robustness_case(c) for c in cfg['cases']]


# ---------------------------------------------------------------- samplers for new episodes
class NominalCommandSampler:
    """Calm nominal attitude-tracking episodes: level first/last segment, four random segments between.

    Defaults match the recorded held-out distribution (bank +/-30 deg, pitch offset +/-5 deg from trim).
    Draws only from the env's seeded np_random, so reset(seed=...) fully determines the episode.
    """

    def __init__(self, bank_deg: float = 30.0, pitch_deg: float = 5.0, segments: int = 4):
        self.bank_deg, self.pitch_deg, self.segments = bank_deg, pitch_deg, segments

    def __call__(self, rng: np.random.Generator) -> Scenario:
        mid = [(float(rng.uniform(-self.bank_deg, self.bank_deg)), float(rng.uniform(-self.pitch_deg, self.pitch_deg)))
               for _ in range(self.segments)]
        return Scenario(name='sampled_nominal', family='nominal', commands=((0, 0), *mid, (0, 0)),
                        segment_decisions=600 // (self.segments + 2))


# ---------------------------------------------------------------- Milestone 4 samplers (added Nov 27)
# Each draws only from the given rng, so a seeded rng fully determines the episode. Off-nominal tracking episodes use the
# nominal command distribution; upsets use the recorded upset distribution with level targets.
class UpsetSampler:
    """Extreme-attitude starts as in the recorded upset family: |bank| 90-135 deg (either sign), pitch -35..35 deg, 100 kt,
    zero body rates; targets level (absolute pitch 0) for the whole episode."""

    def __call__(self, rng: np.random.Generator) -> Scenario:
        bank = float(rng.choice([-1, 1]) * rng.uniform(90, 135))
        pitch = float(rng.uniform(-35, 35))
        return Scenario(name='sampled_upset', family='upset', commands=LEVEL, pitch_relative_to_trim=False,
                        upset_bank_deg=bank, upset_pitch_deg=pitch)


class LoadingSampler:
    """Nominal commands plus one mass/CG change, chosen uniformly: a static payload of 0-25 % of 1880 lb at x 35-140 in; the
    pilot point mass moved to x 0-140 in; or a 100-300 lb payload step at x 35-140 in at t = 10-40 s (rounded to 0.1 s).
    Ranges follow the recorded loading family (which used +20/25 % at x 35/95/140, pilot x 0/140 and a 250 lb step at 30 s)."""

    def __call__(self, rng: np.random.Generator) -> Scenario:
        sc = NominalCommandSampler()(rng)
        kind = int(rng.integers(0, 3))
        if kind == 0:
            kw = dict(payload_lb=float(1880 * rng.uniform(0, 0.25)), payload_x_in=float(rng.uniform(35, 140)))
        elif kind == 1:
            kw = dict(pilot_x_in=float(rng.uniform(0, 140)))
        else:
            kw = dict(payload_lb=float(rng.uniform(100, 300)), payload_x_in=float(rng.uniform(35, 140)),
                      event_s=round(float(rng.uniform(10, 40)), 1))
        return replace(sc, name='sampled_loading', family='loading', **kw)


class TurbulenceSampler:
    """Nominal commands in MIL-spec turbulence (type 3, 75 ft/s at 20 ft AGL as recorded), severity 0-7 uniform, own seed.

    severity_weights (training only, sampler 'robust3'): relative weights of severities 0-7. None (the default, used for every
    validation, test and check set) keeps the uniform draw and the exact rng stream."""

    def __init__(self, severity_weights=None):
        self.sw = None if severity_weights is None else np.asarray(severity_weights, float) / np.sum(severity_weights)

    def __call__(self, rng: np.random.Generator) -> Scenario:
        sc = NominalCommandSampler()(rng)
        sev = int(rng.integers(0, 8)) if self.sw is None else int(rng.choice(8, p=self.sw))
        return replace(sc, name='sampled_turbulence', family='turbulence', turbulence_severity=sev,
                       sim_seed=int(rng.integers(0, 2 ** 31 - 1)))


class MixtureSampler:
    """Draw the family first (by weight), then the episode from that family's sampler."""

    def __init__(self, samplers, weights):
        self.samplers, self.p = list(samplers), np.asarray(weights, float) / np.sum(weights)

    def __call__(self, rng: np.random.Generator) -> Scenario:
        return self.samplers[int(rng.choice(len(self.samplers), p=self.p))](rng)


SAMPLERS = {'nominal': lambda: NominalCommandSampler(), 'upset': lambda: UpsetSampler(),
            'robust': lambda: MixtureSampler([NominalCommandSampler(), LoadingSampler(), TurbulenceSampler()], [1, 1, 1]),
            # m4_robust_v2: nominal 1/5, loading 2/5, turbulence 2/5 (the graded families get more of the training data)
            'robust2': lambda: MixtureSampler([NominalCommandSampler(), LoadingSampler(), TurbulenceSampler()], [1, 2, 2]),
            # m4_robust_v3: as robust2, but severe turbulence is drawn more often (severity 6-7: 6/13 of turbulence episodes, was 2/8)
            'robust3': lambda: MixtureSampler([NominalCommandSampler(), LoadingSampler(),
                                               TurbulenceSampler(severity_weights=[1, 1, 1, 1, 1, 2, 3, 3])], [1, 2, 2])}
FAMILY_SAMPLERS = {'nominal': NominalCommandSampler, 'upset': UpsetSampler, 'loading': LoadingSampler,
                   'turbulence': TurbulenceSampler}

