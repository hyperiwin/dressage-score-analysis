"""Numerical engine extracted from Dressage_Drive_Sweep.ipynb.

The original model uses Beta CDF integration and exact convolution, not sampling.
Rearrangement moves notebook-global parameters inside each analysis call while
retaining the original analytical functions, formulas and validation checks.
"""
from pathlib import Path
from typing import Any

DEFAULT_MANUAL_PMFS = {
    "p6":  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .04,.16,.38,.26,.10,.06, 0,  0,  0, 0, 0],
    "p7":  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .04,.16,.38,.26,.10,.06, 0,  0, 0, 0],
    "p8":  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .04,.16,.38,.26,.10,.06, 0, 0, 0],
    "p_N": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .04,.16,.38,.26,.10,.06, 0,  0,  0, 0, 0],
}


def run_analysis(
    *,
    test: str,
    book: str | Path,
    model: str = "Beta",
    z_0: float = 6.0,
    r: float = 0.2,
    gait_sensitivity: float = 0.5,
    x: float = 2.0,
    reference_tau: float = 0.0,
    grid_step: float = 0.05,
    kappa: float = 60.0,
    error_sd: float = 0.05,
    manual_pmfs: dict[str, list[float]] | None = None,
    training_deltas: tuple[float, ...] = (0., .2, .4, .6, .8),
    parity_only: bool = False,
) -> dict[str, Any]:
    """Compute all results for one independent user's scenario.

    Returns pure data (no figures, file-writing or Streamlit objects) so that
    the results can be safely cached and reused across interface reruns.
    """
    import numpy as np
    import pandas as pd
    from scipy.special import betainc, roots_legendre, softmax
    from scipy.optimize import brentq
    from scipy.stats import wasserstein_distance
    from functools import lru_cache

    book = Path(book)
    if not book.is_file():
        raise FileNotFoundError(f"Missing test workbook: {book}")
    if manual_pmfs is None:
        manual_pmfs = DEFAULT_MANUAL_PMFS
    p6, p7, p8, p_N = (manual_pmfs[k] for k in ("p6", "p7", "p8", "p_N"))
    if not (np.isfinite(kappa) and kappa > 0 and np.isfinite(error_sd) and 0 < error_sd < .5):
        raise ValueError("kappa must be positive and error_sd between 0 and 0.5")
    if not (np.isfinite(grid_step) and grid_step > 0):
        raise ValueError("grid_step must be a positive finite number")
    # @title Compute the movement count and weighted brilliance proportion
    from scipy.special import betainc, roots_legendre, softmax
    from scipy.optimize import brentq
    from scipy.stats import wasserstein_distance
    from functools import lru_cache
    import pandas as pd

    def read_sheet(path, key):
        df = pd.read_excel(path, sheet_name=key, usecols="A:D").dropna(how="all")
        if list(df.columns) != ["Row","Movement","Coefficient","Brilliance"]:
            raise ValueError("Restore the four column headers in the selected test.")
        df.columns = ["row","movement","weight","c"]
        if df.empty or df.isna().any().any() or df.movement.astype(str).str.strip().eq("").any():
            raise ValueError("Check for missing marks, labels or coefficients.")
        for col in ["row","weight","c"]:
            df[col] = pd.to_numeric(df[col],errors="raise")
        if sorted(df.row.tolist()) != list(range(1,len(df)+1)):
            raise ValueError("Movement numbers must be unique and consecutive from 1.")
        if not (df.weight.gt(0) & df.weight.mod(1).eq(0)).all() or not df.c.isin([0,1]).all():
            raise ValueError("Use positive integer coefficients and 0 or 1 for brilliance.")
        return df.astype({"row":int,"weight":int,"c":int}).set_index("row").sort_index()

    name=test
    sheet=read_sheet(book,test)
    W=int(sheet.weight.sum())
    B=float(sheet.weight@sheet.c/W)
    N=len(sheet)
    if not np.isfinite([x,reference_tau,grid_step]).all() or x<0 or grid_step<=0:
        raise ValueError("Use finite inputs, a nonnegative adjustment bound and a positive grid step.")
    if model not in ("Beta","Manual PMFs"): raise ValueError("Choose a model from the menu.")
    if model=="Beta" and not (np.isfinite([z_0,r,gait_sensitivity]).all() and 0<=z_0<=10):
        raise ValueError("Use a baseline between 0 and 10 and finite rider and sensitivity values.")
    gaits=(6,7,8)
    marks=np.arange(21)/2
    kinds=sorted(set(sheet.c))
    shares={c:float(sheet.loc[sheet.c==c,"weight"].sum()/W) for c in kinds}
    scores=np.arange(20*W+1)*5/W
    # @title Compute the half-point PMFs and feasible intervals
    def beta_law(a,order):
        lo,hi=max(-x,-a),min(x,10-a)
        if lo>hi: raise ValueError(f"No training adjustment can bring baseline {a:g} into [0,10]. Increase x or revise the settings.")
        cuts=marks[:-1]+.25-a
        shape=(.25/error_sd**2-1)/2
        nodes,weights=roots_legendre(order)
        edges=np.unique(np.clip(np.r_[-.5,.5,0.,cuts-lo,cuts-hi],-.5,.5))
        v=(nodes+1)/2
        es,ws=[],[]
        for left,right in zip(edges,edges[1:]):
            for side in (1,-1):
                e=(left if side==1 else right)+side*(right-left)/2*v**4
                es.extend(e)
                ws.extend(weights*(right-left)*v**3*np.maximum(0,1-4*e**2)**(shape-1))
        weights=np.array(ws)/sum(ws)
        if hi>lo:
            q=np.clip((cuts[:,None]-np.array(es)-lo)/(hi-lo),0,1)
            active=np.where((q>0)&(q<1))
            base=(q==1).astype(float)@weights
        @lru_cache(maxsize=20000)
        def pmf(t):
            if t<=lo or t>=hi:
                cdf=betainc(shape,shape,np.clip(cuts-t+.5,0,1))
            else:
                vals=betainc(kappa*(t-lo)/(hi-lo),kappa*(hi-t)/(hi-lo),q[active])
                cdf=base+np.bincount(active[0],weights=vals*weights[active[1]],minlength=20)
            p=np.maximum(0,np.diff(np.r_[0,cdf,1]))
            return p/p.sum()
        return lo,hi,pmf

    def manual_law(row,label):
        p=np.asarray(row,dtype=float)
        if p.shape!=(21,) or not np.isfinite(p).all() or min(p)<0 or abs(p.sum()-1)>1e-8:
            raise ValueError(f"{label} requires exactly 21 finite nonnegative probabilities summing to 1. Received sum {p.sum():g}.")
        p=p/p.sum()
        keep=p>0
        s=marks[keep]
        logp=np.log(p[keep])
        m=float(p@marks)
        @lru_cache(maxsize=20000)
        def pmf(t):
            if t==0:return p.copy()
            y=m+t
            out=np.zeros_like(p)
            if y<=s[0]+1e-13 or y>=s[-1]-1e-13:
                out[np.argmin(abs(marks-y))]=1
            else:
                def tilted(k):return softmax(logp+k*(s-y))
                k=brentq(lambda k:float(tilted(k)@s-y),-4096,4096,xtol=1e-13)
                out[keep]=tilted(k)
            return out
        return max(-x,s[0]-m),min(x,s[-1]-m),pmf

    def build(order=24):
        laws={}
        cache={}
        for g in gaits:
            for c in kinds:
                if model=="Manual PMFs":
                    row={6:p6,7:p7,8:p8}[g] if c else p_N
                    laws[g,c]=manual_law(row,f"Gait {g}" if c else "Non-brilliance")
                else:
                    a=z_0+gait_sensitivity*c*(g-z_0)+r
                    if a not in cache: cache[a]=beta_law(a,order)
                    laws[g,c]=cache[a]
        return laws
    laws=build()
    bounds={g:(max(laws[g,c][0] for c in kinds),min(laws[g,c][1] for c in kinds)) for g in gaits}
    for g,(low,high) in bounds.items():
        if low>high: raise ValueError(f"Gait {g} has no shared feasible training value across movement types. Check the settings.")
    def expected(g,t,source=None):
        if source is None: source=laws
        return 10*sum(shares[c]*(source[g,c][2](float(t))@marks) for c in kinds)
    def inverse(g,target):
        lo,hi=bounds[g]
        a,b=expected(g,lo),expected(g,hi)
        if target<a-1e-10 or target>b+1e-10: return np.nan
        if target<=a:return lo
        if target>=b:return hi
        return brentq(lambda t:expected(g,t)-target,lo,hi,xtol=1e-12)
    def total(g,t):
        probs={c:laws[g,c][2](float(t)) for c in kinds}
        p=np.array([1.])
        for w,c in zip(sheet.weight,sheet.c):
            weighted=np.zeros(20*w+1)
            weighted[::w]=probs[c]
            p=np.convolve(p,weighted)
        assert abs(p.sum()-1)<1e-10
        return p/p.sum()
    if parity_only:
        # Efficient across-test parity: omit the sweep and its convolutions.
        lo_ref, hi_ref = bounds[6]
        chosen_tau = float(np.clip(reference_tau, lo_ref, hi_ref))
        target = expected(6, chosen_tau)
        matched = {g: float(inverse(g, target)) for g in (7, 8)}
        return {
            "test": test,
            "B": B,
            "N": N,
            "W": W,
            "tau6": chosen_tau,
            "mean_pct": target,
            "gap_7": chosen_tau - matched[7] if np.isfinite(matched[7]) else np.nan,
            "gap_8": chosen_tau - matched[8] if np.isfinite(matched[8]) else np.nan,
        }

    # @title Sweep the feasible range and validate the solutions
    ranges={g:tuple(expected(g,t) for t in bounds[g]) for g in gaits}
    limits=[]
    lo,hi=bounds[6]
    focus=float(np.clip(reference_tau,lo,hi))
    if focus!=reference_tau: print(f"Reference setting outside feasible range. Showing nearest feasible value {focus:g}.")
    points=[lo,hi,focus,inverse(6,63)]
    for g in gaits:
        a,b=ranges[g]
        start,end=max(a,ranges[6][0]),min(b,ranges[6][1])
        left,right=(inverse(6,start),inverse(6,end)) if start<=end else (np.nan,np.nan)
        limits.append([g,*bounds[g],a,b,left,right])
        points.extend([left,right])
        if lo<=0<=hi:points.append(0.)
    limits=pd.DataFrame(limits,columns=["gait","min tau","max tau","min score","max score","first matching tau6","last matching tau6"])
    regular=np.arange(np.ceil(lo/grid_step),np.floor(hi/grid_step)+1)*grid_step
    grid=np.unique(np.clip(np.r_[regular,[v for v in points if np.isfinite(v)]],lo,hi))
    grid=grid[np.r_[True,np.diff(grid)>1e-10]]
    def metrics(p,ref):
        m=float(p@scores)
        var=float(p@(scores-m)**2)
        skew=p@(scores-m)**3/var**1.5 if var>1e-16 else np.nan
        return [m,var,skew,p[scores>63].sum(),5/W*np.abs(np.cumsum(p-ref)).sum()]
    cols=["tau6","gait","matched","tau","training_disadvantage","mean_pct","variance_pp2","skewness","prob_gt_63","W1_vs6_pp"]
    rows=[]
    max_error=0.
    for i,t in enumerate(grid):
        target=expected(6,t)
        ref=total(6,t)
        for g in gaits:
            u=t if g==6 else inverse(g,target)
            if not np.isfinite(u):
                rows.append([t,g,False]+[np.nan]*7)
                continue
            p=ref if g==6 else total(g,u)
            stats=metrics(p,ref)
            max_error=max(max_error,abs(stats[0]-target))
            if i%40==0:
                assert abs(wasserstein_distance(scores,scores,p,ref)-stats[-1])<1e-9
            rows.append([t,g,True,u,t-u,*stats])
    assert max_error<1e-7
    results=pd.DataFrame(rows,columns=cols)
    if model=="Beta":
        fine=build(48)
        check=max(abs(expected(g,t)-expected(g,t,fine)) for g in gaits for t in np.linspace(*bounds[g],13))
        assert check<1e-6

    # @title Read the matched results and compare distributions
    focus=grid[np.argmin(abs(grid-focus))]
    detail=results[results.tau6==focus]
    curves=pd.DataFrame({"score_pct":scores})
    neutral=pd.DataFrame({"score_pct":scores})
    for g in gaits:
        if bounds[g][0]<=0<=bounds[g][1]:
            neutral[f"gait_{g}"]=total(g,0)
    for row in detail.itertuples():
        if row.matched:curves[f"gait_{row.gait}"]=total(row.gait,row.tau)


    # Additional density curves for selectable increments in training, at each gait.
    offsets = {}
    for gait in gaits:
        offsets[gait] = {}
        low, high = bounds[gait]
        for delta in training_deltas:
            tau = focus + float(delta)
            if low - 1e-12 <= tau <= high + 1e-12:
                offsets[gait][float(delta)] = total(gait, float(np.clip(tau, low, high)))

    # Return only data; plotting is performed separately from numerical analysis.
    settings = {
        "test": test, "model": model, "z_0": z_0, "r": r,
        "gait_sensitivity": gait_sensitivity, "x": x,
        "reference_tau": float(focus), "requested_reference_tau": reference_tau,
        "grid_step": grid_step, "kappa": kappa, "error_sd": error_sd,
        "B": B, "movements": N, "total_weight": W,
    }
    if model == "Manual PMFs":
        settings["manual_pmfs"] = {k: list(map(float, manual_pmfs[k])) for k in ("p6", "p7", "p8", "p_N")}
    return {
        "settings": settings,
        "sheet": sheet,
        "results": results,
        "limits": limits,
        "detail": detail,
        "curves": curves,
        "neutral": neutral,
        "scores": scores,
        "bounds": bounds,
        "focus": focus,
        "offsets": offsets,
    }
