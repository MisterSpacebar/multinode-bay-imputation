"""Render extra empirical appendix plots from local observed-only exports."""
import argparse
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read(path, columns, observed=True):
    df = pd.read_csv(path)
    if not set(columns).issubset(df.columns) or df.empty:
        raise ValueError(f"Missing columns or empty export: {path}")
    if observed and ("provenance" not in df or not df.provenance.eq("observed_only").all()):
        raise ValueError(f"Expected observed_only provenance: {path}")
    return df

def save(fig, out, name):
    fig.tight_layout()
    for suffix in ("pdf", "png", "svg"):
        fig.savefig(out / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)

def gam(path, out):
    df = read(path, ["outcome","threshold_mgL","predictor","grid_value","fitted_response","n_fitted"])
    for (outcome, th, predictor), g in df.groupby(["outcome","threshold_mgL","predictor"], dropna=False):
        g = g.sort_values("grid_value")
        if not np.isfinite(g[["grid_value","fitted_response"]].to_numpy(float)).all() or g.grid_value.duplicated().any():
            raise ValueError("Invalid GAM curve")
        recovery = outcome == "next_day_recovery"
        if recovery and not g.fitted_response.between(0,1).all():
            raise ValueError("Invalid recovery probability")
        fig, ax = plt.subplots(figsize=(5,3.3))
        ax.plot(g.grid_value,g.fitted_response,color="#176b96")
        ax.set(xlabel={"temp_mean":"Water temperature (°C)","sal_mean":"Salinity (ppt)"}.get(predictor,predictor),
               ylabel="Next-day recovery probability" if recovery else "Daily minimum DO (mg/L)",
               title=f"Conditional GAM | n={int(g.n_fitted.iloc[0])}")
        if recovery: ax.set_ylim(0,1)
        ax.grid(alpha=.2)
        suffix = str(int(th)) if pd.notna(th) else "daily"
        save(fig,out,f"gam_{outcome}_{suffix}_{predictor}")

def reliability(path,out):
    keys=["node","issue_date","horizon_days"]
    df=read(path, keys+["model","label","probability"])
    df=df[df.model.isin(["markov","do_history","environmental","state_climatology"])].copy()
    if df.empty or df.duplicated(keys+["model"]).any() or not df.label.isin([0,1]).all() or not df.probability.between(0,1).all():
        raise ValueError("Invalid forecast export")
    if df.groupby(keys).label.nunique().gt(1).any():
        raise ValueError("Conflicting matched labels")
    for h,g in df.groupby("horizon_days"):
        models=sorted(g.model.unique())
        valid=g.groupby(keys).model.nunique().eq(len(models))
        matched=g.merge(valid[valid].rename("matched").reset_index(),on=keys)
        if matched.empty: raise ValueError(f"No matched cases for horizon {h}")
        fig,ax=plt.subplots(figsize=(5,4))
        ax.plot([0,1],[0,1],ls=":",color="gray")
        tables=[]
        for model, m in matched.groupby("model"):
            m=m.assign(bin=pd.cut(m.probability,np.linspace(0,1,6),include_lowest=True))
            b=m.groupby("bin",observed=True).agg(mean_probability=("probability","mean"),event_rate=("label","mean"),n=("label","size")).reset_index()
            b["model"]=model; tables.append(b)
            ax.plot(b.mean_probability,b.event_rate,"o-",label=model)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted probability",ylabel="Observed event frequency",title=f"{h:g}-day matched windows")
        ax.legend(fontsize=8); ax.grid(alpha=.2)
        pd.concat(tables).to_csv(out/f"reliability_{h:g}_bins.csv",index=False)
        save(fig,out,f"reliability_{h:g}")

def recovery(hazard_path,risk_path,out):
    h=read(hazard_path,["threshold_mgL","model","term","coefficient"],observed=False)
    r=read(risk_path,["threshold_mgL","elapsed_days","hours_below_threshold"])
    for th,g in h[h.model.eq("cloglog_pooled")].groupby("threshold_mgL"):
        if g.term.duplicated().any(): raise ValueError("Duplicate coefficients")
        coef=g.set_index("term").coefficient
        terms=["intercept","log_elapsed_days","hours_below_per_6h"]
        if not set(terms).issubset(coef.index) or not np.isfinite(coef.loc[terms]).all(): raise ValueError("Invalid coefficients")
        rr=r[r.threshold_mgL.eq(th)]
        if rr.empty: continue
        if not np.isfinite(rr[["elapsed_days","hours_below_threshold"]]).all().all() or not rr.elapsed_days.ge(1).all() or not rr.hours_below_threshold.between(0,24).all(): raise ValueError("Invalid risk support")
        days=np.arange(1,min(30,int(rr.elapsed_days.max()))+1)
        edges=np.arange(0,25,3); hours=(edges[:-1]+edges[1:])/2
        d,e=np.meshgrid(days,hours)
        eta=coef[terms[0]]+coef[terms[1]]*np.log(d)+coef[terms[2]]*e/6
        pred=-np.expm1(-np.exp(np.clip(eta,-50,50)))
        support=np.histogram2d(rr.hours_below_threshold,rr.elapsed_days,bins=(edges,np.arange(.5,days[-1]+1.5)))[0]
        pred=np.ma.masked_where(support==0,pred)
        fig,ax=plt.subplots(figsize=(5,3.7))
        im=ax.pcolormesh(np.arange(.5,days[-1]+1.5),edges,pred,vmin=0,vmax=1,cmap="viridis")
        fig.colorbar(im,ax=ax,label="Next-day recovery probability")
        ax.set(xlabel="Elapsed episode days",ylabel="Observed exposure (h)",title=f"Baseline cloglog | DO < {th:g} mg/L")
        save(fig,out,f"recovery_surface_{th:g}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("gam","predictions","hazard","risk"): p.add_argument("--"+name,type=Path)
    p.add_argument("--out",type=Path,default=Path("trustworthy_outputs/extra_figures"))
    a=p.parse_args()
    if bool(a.hazard)!=bool(a.risk) or not any((a.gam,a.predictions,a.hazard)): p.error("Specify at least one export; hazard and risk must be paired")
    if a.out.exists() and any(a.out.iterdir()): p.error("Use a new or empty output directory")
    a.out.mkdir(parents=True,exist_ok=True)
    if a.gam: gam(a.gam,a.out)
    if a.predictions: reliability(a.predictions,a.out)
    if a.hazard: recovery(a.hazard,a.risk,a.out)
    sources={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in vars(a).items() if k!="out" and v}
    (a.out/"manifest.json").write_text(json.dumps({"inputs_sha256":sources,"outputs":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in a.out.iterdir() if f.is_file()}},indent=2))
if __name__=="__main__": main()
