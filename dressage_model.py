"""Hierarchical dressage scoring model.

This is the December 2026 calibrated population/conditional-horse model.
- Horse-level training is bounded symmetric Beta, with stated population SD.
- Movement residual is a bounded mean-zero Beta conditional on horse training.
- Judge-level error is independent symmetric Beta(-0.5, 0.5), with stated SD.
- Marks are clipped to 0..10 and awarded in half-point increments.
- All score probabilities are evaluated by quadrature and exact convolution;
  no Monte Carlo error is introduced.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import betainc, roots_jacobi, logsumexp

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "test_definitions.json"
MARKS = np.arange(21) / 2  # 0, 0.5, ..., 10
ROUNDING_CUTS = MARKS[:-1] + 0.25
GAIT_VALUES = (6.0, 6.5, 7.0, 7.5, 8.0)
MATCHUPS = ((6.0, 7.0), (7.0, 8.0), (6.0, 8.0))
SCORE_TARGETS = (60.0, 63.0, 70.0)
CHANCE_TARGETS = (0.5, 0.9)


@dataclass(frozen=True)
class ModelParameters:
    z0: float = 6.0
    lam: float = 0.62
    r: float = -0.14
    x: float = 2.5
    sigma_h: float = 0.36
    sigma_m: float = 0.25
    sigma_e: float = 0.05

    def validate(self) -> None:
        vals = np.array(list(asdict(self).values()), dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError("All model inputs must be finite.")
        if not (0 <= self.z0 <= 10):
            raise ValueError("The baseline z₀ must be between 0 and 10.")
        if not (0 <= self.lam <= 2):
            raise ValueError("Gait sensitivity λ must be between 0 and 2.")
        if not (0 < self.x <= 5):
            raise ValueError("The total training bound x must be between 0 and 5.")
        if not (0 < self.sigma_h < self.x):
            raise ValueError("Horse training SD σₕ must lie strictly between 0 and x.")
        if not (0 < self.sigma_m < self.x):
            raise ValueError("Movement training SD σₘ must lie strictly between 0 and x.")
        if not (0 < self.sigma_e < .5):
            raise ValueError("Judging error SD σₑ must lie strictly between 0 and 0.5.")

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def tests() -> dict:
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


@lru_cache(maxsize=64)
def _noise_rule(sigma_e: float, order: int = 28):
    q = 1 / (8 * sigma_e * sigma_e) - .5
    nodes, weights = roots_jacobi(order, q-1, q-1)
    return nodes / 2, weights / sum(weights), q


@lru_cache(maxsize=64)
def _horse_rule(x: float, sigma_h: float, order: int = 25):
    concentration = (x / sigma_h)**2 - 1
    shape = concentration / 2
    nodes, weights = roots_jacobi(order, shape - 1, shape - 1)
    return x * nodes, weights / sum(weights)


class HierarchicalScoreModel:
    def __init__(self, test: str, params: ModelParameters):
        params.validate()
        all_tests = tests()
        if test not in all_tests:
            raise ValueError(f"Unknown dressage test: {test}")
        self.params = params
        self.test = test
        self.test_data = all_tests[test]
        self.weight = int(self.test_data['total_weight'])
        self.score_grid = 5 * np.arange(20*self.weight+1) / self.weight
        self.epsilon, self.epsilon_weights, self.error_beta_shape = _noise_rule(params.sigma_e)
        self.kappa_m = (params.x/params.sigma_m)**2 - 1
        self.kappa_h = (params.x/params.sigma_h)**2 - 1
        self._score_cache = {}
        self._movement_cache = {}
        self._movement_classes = [(int(m['weight']), int(m['brilliance'])) for m in self.test_data['movements']]

    def pmf_movement(self, gait: float, training: float, c: int) -> np.ndarray:
        """Awarded half-mark PMF conditional on a fixed horse-level training value."""
        key = (float(gait), float(training), int(c))
        if key in self._movement_cache:
            return self._movement_cache[key]
        p = self.params
        if not -p.x - 1e-12 <= training <= p.x + 1e-12:
            raise ValueError(f"Horse training t_h={training:.3f} is outside [-x,x].")
        a = p.z0 + p.lam*c*(gait-p.z0) + p.r + training
        left = max(-p.x-training, -a)
        right = min(p.x-training, 10-a)
        # At already infeasible pre-execution A, the residual is omitted.
        # The judging error is still present, then clipped and half-mark rounded.
        if not (0 < a < 10) or right <= left + 1e-13 or not(left < 0 < right):
            cdf = betainc(self.error_beta_shape, self.error_beta_shape,
                          np.clip(ROUNDING_CUTS - a + .5, 0, 1))
        else:
            mu = -left / (right-left)
            alpha = self.kappa_m * mu
            beta = self.kappa_m * (1-mu)
            u = np.clip((ROUNDING_CUTS[:,None] - a - self.epsilon[None,:] - left)/(right-left), 0, 1)
            cdf = betainc(alpha,beta,u) @ self.epsilon_weights
        v = np.maximum(0.0, np.diff(np.r_[0.0, np.clip(cdf,0,1), 1.0]))
        v /= v.sum()
        self._movement_cache[key] = v
        return v

    def pmf_score(self, gait: float, training: float) -> np.ndarray:
        """Distribution of scored test percentage at fixed g and t_h."""
        key = (float(gait),float(training))
        if key in self._score_cache:
            return self._score_cache[key]
        laws = {c: self.pmf_movement(gait, training, c) for _,c in self._movement_classes}
        out = np.array([1.0])
        for w,c in self._movement_classes:
            expanded = np.zeros(20*w+1)
            expanded[::w] = laws[c]
            out = np.convolve(out,expanded)
        out = np.maximum(0, out)
        out /= sum(out)
        self._score_cache[key] = out
        return out

    def score_chance(self, gait: float, training: float, target: float) -> float:
        p=self.pmf_score(gait,training)
        return float(p[self.score_grid + 1e-12 >= target].sum())

    def required_training(self, gait: float, target: float, chance: float) -> float:
        """t_h such that P(score >= target | g, t_h) = chance; NaN if infeasible."""
        p = self.params
        f=lambda t: self.score_chance(gait, float(t), target)-chance
        left,right=f(-p.x),f(p.x)
        if left > 0: return float(-p.x)  # target already exceeded at lowest training
        if right < 0: return float('nan')  # no feasible training achieves probability
        if abs(left)<1e-13: return float(-p.x)
        if abs(right)<1e-13: return float(p.x)
        return float(brentq(f,-p.x,p.x,xtol=2e-8))

    def win_and_tie(self, lower: float, higher: float, advantage: float,
                    pair_order: int = 16) -> tuple[float,float,float]:
        """P(strict win), P(tie), P(loss) averaged over horse pairs with t_low-t_high=d.

        The two horse training values have the same independent symmetric Beta
        population prior, then the difference is conditioned to equal d.
        Thus the conditional density of t_high is proportional to
        f_h(t_high) * f_h(t_high+d), not fixed at t_high=0.
        """
        d=float(advantage)
        x=self.params.x
        if abs(d) >= 2*x:
            raise ValueError("The training gap must lie within the possible [-2x,2x] range.")
        shape=self.kappa_h/2
        # Jacobi quadrature already includes factors (t+x)^(shape-1)
        # and (x-d-t)^(shape-1) from the two paired Beta densities.
        nodes, weights=roots_jacobi(pair_order,shape-1,shape-1)
        lo=max(-x,-x-d)
        hi=min(x,x-d)
        t_high=lo+(nodes+1)*(hi-lo)/2
        t_low=t_high+d
        # Remaining factors: (x-t_high)^(shape-1) and
        # (t_low+x)^(shape-1); normalize weights with log-sum-exp.
        log_w=np.log(weights)+(shape-1)*(np.log(np.maximum(x-t_high,1e-300))
                                      +np.log(np.maximum(t_low+x,1e-300)))
        w=np.exp(log_w-logsumexp(log_w))
        win=tie=0.0
        for v,th,tl in zip(w,t_high,t_low):
            a=self.pmf_score(lower,float(tl))
            b=self.pmf_score(higher,float(th))
            win+=float(v)*float(np.dot(a[1:],np.cumsum(b)[:-1]))
            tie+=float(v)*float(a@b)
        return win,tie,max(0.0,1.0-win-tie)

    def population_score_pmf(self, gait: float, order: int=151) -> np.ndarray:
        """Integrate over bounded symmetric Beta-distributed population horse training."""
        offsets,weights=_horse_rule(self.params.x,self.params.sigma_h,order)
        # Population training is centered at tau_g = 0 for each gait group.
        return sum((w*self.pmf_score(gait,float(t)) for t,w in zip(offsets,weights)),np.zeros(len(self.score_grid)))


def threshold_grid(model: HierarchicalScoreModel,
                   gaits=GAIT_VALUES, targets=SCORE_TARGETS, chances=CHANCE_TARGETS):
    return [dict(test=model.test,gait=g,score_pct=int(target),probability=chance,
                 t_h=model.required_training(g,target,chance))
            for g in gaits for target in targets for chance in chances]


def wins_grid(model: HierarchicalScoreModel, d_max: float=1.5, d_step:float=.03):
    ds=np.linspace(0,d_max,max(2,int(round(d_max/d_step))+1))
    rows=[]
    for lo,hi in MATCHUPS:
        for d in ds:
            win,tie,loss=model.win_and_tie(lo,hi,float(d))
            rows.append(dict(test=model.test,lower_gait=lo,higher_gait=hi,
                             d=float(d),win=win,tie=tie,loss=loss))
    return rows


def win_crossing(model: HierarchicalScoreModel, lower:float, higher:float,
                 probability:float, max_d:float=1.5):
    f=lambda d: model.win_and_tie(lower,higher,d)[0]-probability
    if f(0)>=0: return 0.0
    if f(max_d)<0: return float('nan')
    return float(brentq(f,0,max_d,xtol=1e-7))
