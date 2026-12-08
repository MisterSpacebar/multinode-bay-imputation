"""Render manuscript figures from existing analysis artifacts; never refit models."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

STATES = ("Normal", "Moderate", "Severe")
MODELS = ("fcm_linear_physical", "fcm_linear_do", "ridge_physical", "persistence")
MODEL_NAMES = ("Physical concept map", "DO-only concept map", "Physical ridge", "Persistence")
BLUE, ORANGE, GRAY = "#176B96", "#C36D27", "#646C74"
EDGES = (
    ("Net Water (Rain−PET)", "Chlorophyll-a", "Water balance → Chlorophyll-a"),
    ("Net Water (Rain−PET)", "NO₂+NO₃", "Water balance → NO₂+NO₃"),
    ("Net Water (Rain−PET)", "DIN", "Water balance → DIN"),
    ("Water Temp", "DIN", "Water temperature → DIN"),
    ("Water Temp", "Chlorophyll-a", "Water temperature → Chlorophyll-a"),
    ("Water Temp", "NO₂+NO₃", "Water temperature → NO₂+NO₃"),
    ("NO₂+NO₃", "Chlorophyll-a", "NO₂+NO₃ → Chlorophyll-a"),
    ("DIN", "Secchi Depth", "DIN → Secchi depth"),
)
LEGACY = {
    "seasonal_maps": "report/paper_seasonal_maps.png",
    "coverage_heatmap": "multinode_visuals/02_coverage_heatmap.png",
    "event_spatial": "visualizations/17a_dieoff_spatial_basemap.png",
    "event_anomalies_original": "visualizations/16_dieoff_anomaly_heatmap.png",
}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42,
                     "svg.fonttype": "none", "savefig.facecolor": "white"})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(values, name, lo=-np.inf, hi=np.inf):
    a = np.asarray(values, dtype=float)
    require(np.isfinite(a).all() and (a >= lo).all() and (a <= hi).all(),
            f"Invalid {name}")
    return a


def save(fig, out, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def pathways(out):
    fig, ax = plt.subplots(figsize=(7.1, 4.6))
    ax.set(xlim=(0, 10), ylim=(0, 7))
    ax.axis("off")
    boxes = {
        "heat": (2, 6, "Heat / warming"), "water": (7.8, 6, "Hydrologic surplus"),
        "oxygen": (1.5, 4.2, "Lower O₂ solubility"),
        "metabolism": (4.1, 4.2, "Metabolic demand"),
        "nutrients": (7.8, 4.2, "Nutrient delivery\nand productivity"),
        "exchange": (2, 2.3, "Restricted exchange /\npossible stratification"),
        "respiration": (7.8, 2.3, "Respiration and\norganic matter decay"),
        "hypoxia": (5, .65, "Localized oxygen depletion"),
    }
    for key, (x, y, label) in boxes.items():
        width = 3.1 if key == "hypoxia" else 2.45
        ax.add_patch(FancyBboxPatch((x-width/2, y-.43), width, .86,
                     boxstyle="round,pad=.04", fc="#EAF3F7" if key != "hypoxia"
                     else "#F8E7D8", ec=BLUE if key != "hypoxia" else ORANGE, lw=1))
        ax.text(x, y, label, ha="center", va="center", fontsize=8.5)
    for a, b in (("heat","oxygen"), ("heat","metabolism"), ("water","nutrients"),
                 ("nutrients","respiration"), ("oxygen","hypoxia"),
                 ("metabolism","hypoxia"), ("exchange","hypoxia"),
                 ("respiration","hypoxia")):
        x,y,_=boxes[a]; u,v,_=boxes[b]
        if a == "oxygen":
            ax.plot([x, .1, .1, 3.6], [y-.46, y-.65, 1.1, 1.1], color=GRAY, lw=1.1)
            ax.annotate("", (3.6, .65), (3.6, 1.1), arrowprops={"arrowstyle":"->","color":GRAY,"lw":1.1})
        else:
            ax.annotate("", (u,v+.46), (x,y-.46),
                        arrowprops={"arrowstyle":"->","color":GRAY,"lw":1.1})
    ax.set_title("Hypothesized pathways, not estimated causal effects", fontsize=10)
    save(fig, out, "environmental_pathways")


def nutrient_values(frame):
    require(frame.index.is_unique and frame.columns.is_unique, "Duplicate FCM labels")
    return finite([frame.loc[a,b] for a,b,_ in EDGES], "FCM weights", -1, 1)


def nutrient(frame, out):
    values = nutrient_values(frame)
    fig, ax = plt.subplots(figsize=(7.1, 3.8))
    y = np.arange(len(values))
    ax.barh(y, values, color=[BLUE if v >= 0 else ORANGE for v in values])
    ax.set_yticks(y, [e[2] for e in EDGES]); ax.invert_yaxis()
    ax.axvline(0, color=GRAY, lw=.8)
    ax.set(xlabel="Normalized lagged association (not causal)", xlim=(min(-.1, float(values.min())-.13), max(.1, float(values.max())+.13)))
    for i,v in enumerate(values):
        ax.text(v + (.015 if v >= 0 else -.015), i, f"{v:+.3f}",
                ha="left" if v >= 0 else "right", va="center", fontsize=8)
    save(fig, out, "nutrient_associations")
    return [{"source": a, "target": b, "weight": float(v)}
            for (a,b,_),v in zip(EDGES,values)]


def anomalies(frame, out):
    columns = ["temp","sal","do_per","do_mgL","ph","chl_exo_ugL",
               "secchi","no2no3","nh4","po4","din"]
    labels = ["Temperature","Salinity","DO saturation","DO concentration","pH",
              "Chlorophyll-a","Secchi depth","NO₂+NO₃","NH₄","PO₄","DIN"]
    require(frame.period.is_unique, "Duplicate event period")
    a = finite(frame.set_index("period").loc[["2021-09","2022-10"],columns],
               "event anomalies")
    fig, ax = plt.subplots(figsize=(7.1, 3.7))
    y = np.arange(len(labels))
    ax.barh(y-.18,a[0],height=.34,color=BLUE,label="September 2021")
    ax.barh(y+.18,a[1],height=.34,color=ORANGE,label="October 2022")
    ax.set_yticks(y,labels); ax.invert_yaxis(); ax.axvline(0,color=GRAY,lw=.8)
    ax.set_xlabel("Standardized anomaly relative to historical baseline")
    ax.legend(frameon=False,loc="lower left")
    save(fig,out,"event_anomalies")


def transition_counts(frame):
    require(len(frame)==9 and not frame.duplicated(["from_state","to_state"]).any(),
            "Expected exactly nine unique transition rows")
    require(set(frame.from_state)==set(STATES) and set(frame.to_state)==set(STATES),
            "Unexpected transition states")
    m=frame.set_index(["from_state","to_state"]).reindex(
        pd.MultiIndex.from_product([STATES,STATES]))
    c=finite(m.n_transitions,"transition counts",0).reshape(3,3)
    require((c==np.floor(c)).all() and (c.sum(axis=1)>0).all(),
            "Undefined or noninteger transition denominator")
    p=c/c.sum(axis=1,keepdims=True)
    require(np.allclose(m.row_total.to_numpy(float),np.repeat(c.sum(axis=1),3))
            and np.allclose(m.probability.to_numpy(float),p.ravel(),atol=1e-8),
            "Transition probability or denominator disagrees with counts")
    return c.astype(int),p


def first_hit(p, horizon=7):
    q=p[:2,:2]
    return np.array([1-np.linalg.matrix_power(q,h)@np.ones(2)
                     for h in range(1,horizon+1)])


def transitions(frame,out):
    c,p=transition_counts(frame)
    fig,ax=plt.subplots(figsize=(4.4,3.7))
    im=ax.imshow(p,cmap="Blues",vmin=0,vmax=1)
    ax.set_xticks(range(3),STATES)
    ax.set_yticks(range(3),[f"{s} (n={n})" for s,n in zip(STATES,c.sum(axis=1))])
    ax.set(xlabel="Next observed day",ylabel="Origin state",
           title=f"{c.sum():,} adjacent eligible station-days")
    for i in range(3):
        for j in range(3):
            ax.text(j,i,f"{p[i,j]:.1%}\n({c[i,j]})",ha="center",va="center",
                    color="white" if p[i,j]>.55 else "#222222")
    fig.colorbar(im,ax=ax,label="Conditional probability",fraction=.046)
    save(fig,out,"transition_matrix")
    fig,ax=plt.subplots(figsize=(4.6,3.2))
    hit=first_hit(p)
    for i,(s,col) in enumerate(zip(STATES[:2],(BLUE,ORANGE))):
        ax.plot(range(1,8),100*hit[:,i],marker="o",color=col,label=s)
    ax.set(xlabel="Days after observed origin state",ylabel="Probability of first Severe day (%)",
           ylim=(0,100),xticks=range(1,8),title="Pooled stationary Markov model")
    ax.legend(frameon=False); ax.grid(axis="y",alpha=.2)
    save(fig,out,"markov_first_hit")
    return {"transition_counts":c.tolist(),"first_hit_1_to_7":hit.tolist()}


def survival(frame,out):
    pooled=frame[frame.scope.eq("pooled")]
    require(set(pooled.threshold_mgL)=={2,4},"Missing pooled survival threshold")
    fig,ax=plt.subplots(figsize=(5.1,3.4))
    for th,col in ((2,ORANGE),(4,BLUE)):
        g=pooled[pooled.threshold_mgL.eq(th)].sort_values("duration_days")
        d=finite(g.duration_days,"duration",1)
        s=finite(g.survival_probability,"survival",0,1)
        risk=finite(g.n_at_risk,"risk set",1)
        rec=finite(g.n_recoveries,"recoveries",0)
        cens=finite(g.n_censored,"censored",0)
        require(np.all(np.diff(d)>0) and np.all(np.diff(s)<=1e-9)
                and np.all(rec+cens<=risk)
                and np.allclose(risk[1:],(risk-rec-cens)[:-1])
                and risk[-1]==rec[-1]+cens[-1]
                and np.allclose(s,np.cumprod(1-rec/risk)), "Invalid KM sequence")
        ax.step(np.r_[0,d],np.r_[1,s],where="post",color=col,
                label=f"DO < {th} mg/L (n={int(risk[0])})")
        ax.scatter(d[cens>0],s[cens>0],marker="+",color=col,s=35)
    ax.axhline(.5,color=GRAY,ls=":",lw=.9)
    ax.set(xlabel="Consecutive eligible hypoxic days",ylabel="Probability of persistence",
           ylim=(0,1.04))
    ax.legend(frameon=False); ax.grid(axis="y",alpha=.2)
    save(fig,out,"episode_survival")


def exposure(fcm,baseline,out):
    from fcm_v2.diagnostics import KEYS,load_predictions
    p=load_predictions(fcm,baseline,models=MODELS)
    p=p[p.horizon_days.eq(7)].copy()
    finite(p.actual_hours_lt4,"actual exposure",0,24)
    finite(p.predicted_hours_lt4,"predicted exposure",0,24)
    require(not p[list(KEYS)].isna().any().any(),"Missing exposure key")
    require(((p.target_date-p.issue_date).dt.days==7).all(),"Invalid horizon dates")
    keys=list(KEYS)
    # Use the intersection of all four models, not four separate samples.
    # This denominator may differ from pairwise comparisons in the paper.
    shared=p.groupby(keys).model.nunique()
    shared=shared[shared.eq(len(MODELS))].reset_index()[keys]
    require(len(shared)>0,"No four-model common seven-day cases")
    p=p.merge(shared,on=keys,validate="many_to_one")
    p["se"]=(p.actual_hours_lt4-p.predicted_hours_lt4)**2
    rmse=np.sqrt(p.groupby("model").se.mean().reindex(MODELS))
    n=len(shared); stations=shared.node.nunique()
    fig,ax=plt.subplots(figsize=(6,3.1))
    ax.barh(range(4),rmse,color=[BLUE,BLUE,GRAY,GRAY])
    ax.set_yticks(range(4),MODEL_NAMES);ax.invert_yaxis()
    ax.set(xlabel="RMSE of daily hours below 4 mg/L (h)",
           title=f"Seven-day target | {n} shared cases, {stations} stations",
           xlim=(0,max(1,float(rmse.max())*1.2)))
    for i,v in enumerate(rmse):
        ax.text(v+.08,i,f"{v:.2f}",va="center")
    save(fig,out,"exposure_forecast")
    return {"n_cases":n,"n_stations":stations,"rmse_hours":rmse.to_dict()}


def warning(frame,out):
    f=frame[frame.model.isin(["do_history","clim_state"])
            & frame.horizon_days.isin([1,3]) & frame.cost_ratio.isin([2,5,10])]
    require(len(f)==12 and not f.duplicated(["model","horizon_days","cost_ratio"]).any(),
            "Expected both policies, both horizons and all three cost ratios")
    finite(f.det_credited,"credited detection",0,1)
    finite(f.alerts100,"alert burden",0,100)
    for _,g in f.groupby("horizon_days"):
        require(g.n_issue_days.nunique()==g.evaluable_onsets.nunique()==1,
                "Policy denominators differ within a horizon")
        require(g.n_issue_days.iloc[0]>0 and g.evaluable_onsets.iloc[0]>0,
                "Empty policy population")
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.5),sharey=True)
    for ax,h in zip(axes,(1,3)):
        g=f[f.horizon_days.eq(h)]
        for model,col,marker,label in (("do_history",BLUE,"o","DO history"),
                                       ("clim_state",ORANGE,"s","State climatology")):
            s=g[g.model.eq(model)].sort_values("cost_ratio")
            for rr, row in enumerate(s.itertuples()):
                x,y=row.alerts100,100*row.det_credited
                ax.scatter(x,y,color=col,marker=marker,label=label if rr==0 else None,zorder=3)
                ax.annotate(f"{row.cost_ratio:g}:1",(x,y),xytext=(4,6 if model=="do_history" else -10),
                            textcoords="offset points",fontsize=7,color=col)
        ax.set(xlim=(-4,110),ylim=(-5,108),xlabel="Alert days per 100 issue-days",
               title=f"{h}-day | {g.evaluable_onsets.iloc[0]} onsets\n{g.n_issue_days.iloc[0]} issue-days")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Distinct onsets credited (%)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=2,frameon=False)
    fig.subplots_adjust(bottom=.25,wspace=.15)
    save(fig,out,"warning_tradeoff")
    return f[["model","horizon_days","cost_ratio","n_issue_days","evaluable_onsets",
              "det_credited","alerts100"]].to_dict("records")


def brier(frame,out):
    f=frame[frame.reference.eq("clim_state") & frame.model.isin(
        ["markov","do_history","environmental"]) & frame.horizon_days.isin([1,3,7])]
    require(len(f)==9 and not f.duplicated(["model","horizon_days"]).any(),
            "Incomplete paired Brier comparison")
    # This is an absolute paired Brier difference, not a normalized skill
    # ratio: positive values favor the model (lower probability error).
    finite(f.brier_reference_minus_model,"Brier difference",-1,1)
    fig,ax=plt.subplots(figsize=(6.2,3.6))
    for i,h in enumerate((1,3,7)):
        for j,(m,col) in enumerate(zip(("markov","do_history","environmental"),
                                      (GRAY,BLUE,ORANGE))):
            r=f[(f.horizon_days==h)&(f.model==m)].iloc[0]
            x=i+(j-1)*.2;y=r.brier_reference_minus_model
            ax.scatter(x,y,color=col,label=m.replace("_"," ") if i==0 else None)
            if np.isfinite([r.lo,r.hi]).all():
                require(-1<=r.lo<=r.hi<=1,"Invalid Brier interval")
                ax.vlines(x,r.lo,r.hi,color=col,lw=1.2)
    ax.axhline(0,color=GRAY,ls=":")
    ax.set(xticks=range(3),xticklabels=["1 day","3 days","7 days"],
           ylabel="Brier(state climatology) − Brier(model)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(bottom=.24)
    ax.grid(axis="y",alpha=.2)
    save(fig,out,"brier_skill")
    return json.loads(f[["horizon_days","model","n","brier_reference_minus_model","lo","hi"]].to_json(orient="records")) if "n" in f else json.loads(f[["horizon_days","model","brier_reference_minus_model","lo","hi"]].to_json(orient="records"))



PHYSICAL_EDGES = (
    ("Net Water (Rain−PET)", "Salinity", ""),
    ("Water Temp", "ODO (mg/L)", ""),
    ("Water Temp", "ODO (%Sat)", ""),
    ("Salinity", "ODO (mg/L)", ""),
    ("Salinity", "ODO (%Sat)", ""),
)
SHORT_LABEL = {
    "Net Water (Rain−PET)": "Net water balance",
    "Water Temp": "Water temperature",
    "ODO (mg/L)": "DO concentration",
    "ODO (%Sat)": "DO saturation",
    "NO₂+NO₃": "NO₂ + NO₃",
}


def fcm_network(frame, edges, out, name, title):
    """Selected signed lagged edges; repeated concepts on either side are intentional."""
    require(frame.index.is_unique and frame.columns.is_unique, "Duplicate FCM labels")
    values = finite([frame.loc[a,b] for a,b,_ in edges], "FCM weights", -1, 1)
    left = list(dict.fromkeys(a for a,_,_ in edges))
    right = list(dict.fromkeys(b for _,b,_ in edges))
    ly = dict(zip(left, np.linspace(.83,.17,len(left))))
    ry = dict(zip(right, np.linspace(.85,.15,len(right))))
    fig, ax = plt.subplots(figsize=(7.1,3.5))
    ax.set(xlim=(0,1), ylim=(0,1))
    ax.axis("off")
    for name_, y in ly.items():
        ax.text(.23,y,SHORT_LABEL.get(name_,name_),ha="right",va="center",
                fontsize=9,bbox=dict(boxstyle="round,pad=.35",fc="#EAF3F7",ec=BLUE,lw=.8))
    for name_, y in ry.items():
        ax.text(.77,y,SHORT_LABEL.get(name_,name_),ha="left",va="center",
                fontsize=9,bbox=dict(boxstyle="round,pad=.35",fc="#F1F3F4",ec=GRAY,lw=.8))
    for (a,b,_),w in zip(edges,values):
        if w == 0:
            continue
        ax.add_patch(FancyArrowPatch((.25,ly[a]),(.75,ry[b]),arrowstyle="-|>",
                     mutation_scale=10,color=BLUE if w>0 else ORANGE,
                     linestyle="-" if w>0 else "--",lw=.8+4*abs(w),alpha=.85,
                     shrinkA=0,shrinkB=0))
    ax.text(.23,.96,"Source at t",ha="right",weight="bold")
    ax.text(.77,.96,"Target at t+1",ha="left",weight="bold")
    fig.suptitle(title,fontsize=11)
    fig.legend(handles=[Line2D([0],[0],color=BLUE,label="Positive"),
                        Line2D([0],[0],color=ORANGE,ls="--",label="Negative")],
               loc="lower center",ncol=2,frameon=False)
    fig.text(.5,.11,"Width scales with |weight|; selected lagged associations, not causal effects.",
             ha="center",fontsize=8)
    fig.subplots_adjust(bottom=.18,top=.9)
    save(fig,out,name)
    return [{"source":a,"target":b,"weight":float(w)}
            for (a,b,_),w in zip(edges,values)]


def read_graph_locations(path):
    """Read published legacy graph-node metadata without executing map code."""
    module=ast.parse(path.read_text(encoding="utf-8"))
    matches=[n.value for n in module.body if isinstance(n,ast.Assign)
             and any(isinstance(t,ast.Name) and t.id=="SENSOR_NODES" for t in n.targets)]
    require(len(matches)==1,"Expected one SENSOR_NODES literal")
    raw=ast.literal_eval(matches[0])
    g=pd.DataFrame.from_dict(raw,orient="index")
    require(len(g)>0 and g.index.is_unique,"Empty or duplicate graph metadata")
    finite(g.lat,"latitude",-90,90); finite(g.lon,"longitude",-180,180)
    return g


def study_area(graph, survey, out, basemap=False):
    """Geographic location inventory, not a hydrodynamic map or deployment audit."""
    fig, ax = plt.subplots(figsize=(6.4,6.3))
    n=0
    if survey is not None:
        d=survey.copy()
        require({"site_name","lat_dec","lon_dec","sample_type"}.issubset(d.columns),
                "Survey lacks location columns")
        d=d[d.sample_type.eq("Surface")].copy()
        for col in ("lat_dec","lon_dec"):
            d[col]=pd.to_numeric(d[col],errors="coerce")
        d=d.dropna(subset=["site_name","lat_dec","lon_dec"])
        require(len(d)>0,"No historical surface station coordinates")
        finite(d.lat_dec,"survey latitude",-90,90)
        finite(d.lon_dec,"survey longitude",-180,180)
        d=d.groupby("site_name")[["lat_dec","lon_dec"]].median()
        n=len(d)
        ax.scatter(d.lon_dec,d.lat_dec,s=22,facecolors="white",edgecolors=GRAY,
                   linewidths=.8,label=f"Historical surface survey sites (n={n})",zorder=3)
    ax.scatter(graph.lon,graph.lat,s=48,marker="D",color=BLUE,edgecolors="white",
               linewidths=.7,label=f"Legacy graph nodes (n={len(graph)})",zorder=4)
    for key,row in graph.iterrows():
        ax.annotate(row["label"],(row.lon,row.lat),xytext=(6,4),
                    textcoords="offset points",fontsize=8,zorder=5,
                    bbox=dict(fc="white",ec="none",alpha=.8,pad=1))
    ax.set(xlabel="Longitude (°)",ylabel="Latitude (°)",
           title="Biscayne Bay monitoring locations" if n else "Biscayne Bay legacy graph-node locations")
    ax.ticklabel_format(useOffset=False,style="plain")
    ax.set_aspect(1/np.cos(np.deg2rad(float(graph.lat.mean()))))
    ax.margins(.14)
    if basemap:
        try:
            import contextily as ctx
        except ImportError as exc:
            raise ValueError("--basemap requires contextily and its dependencies") from exc
        ctx.add_basemap(ax,crs="EPSG:4326",source=ctx.providers.Esri.WorldGrayCanvas,
                        reset_extent=True)
    else:
        ax.grid(alpha=.22)
    ax.annotate("N",xy=(.06,.96),xytext=(.06,.86),xycoords="axes fraction",
                ha="center",arrowprops=dict(arrowstyle="->",color=GRAY))
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",frameon=False)
    fig.subplots_adjust(bottom=.16)
    save(fig,out,"study_area")
    return {"legacy_graph_nodes":len(graph),"historical_surface_sites":n,
            "basemap":"Esri WorldGrayCanvas" if basemap else "none; coordinate plot",
            "location_scope":"legacy graph nodes; not verified individual deployments"}


def build(root, trusted, fcm, out, public_only=False, survey=None, basemap=False):
    root,trusted,fcm,out=map(Path,(root,trusted,fcm,out))
    sources={"nutrient":root/"analysis/fcm_weights_nutrient.csv",
             "physical":root/"analysis/fcm_weights_physical.csv",
             "graph_locations":root/"paper_figure.py",
             "anomalies":root/"analysis/dieoff_anomalies.csv",
             **{k:root/v for k,v in LEGACY.items()}}
    if survey is not None:
        require(not public_only,"Survey coordinates are local; omit --survey in public-only mode")
        sources["survey"]=Path(survey)
    elif not public_only and (root/"water_data/2021_to_2024/BB_thru2024.csv").is_file():
        sources["survey"]=root/"water_data/2021_to_2024/BB_thru2024.csv"
    # Public mode deliberately omits local observed-only inputs; never
    # substitute illustrative or manuscript values for missing results.
    if not public_only:
        sources.update(matrix=trusted/"episode_dynamics/transition_matrix_pooled.csv",
                       survival=trusted/"episode_dynamics/survival_curves.csv",
                       fcm=fcm/"predictions.csv",baseline=trusted/"backtest_predictions.csv",
                       warning=trusted/"warning_evaluation/episode_policy_summary.csv",
                       brier=trusted/"warning_evaluation/brier_comparisons.csv")
    missing=[k for k,p in sources.items() if not p.is_file()]
    require(not missing,"Missing required artifacts: "+", ".join(missing))
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())),
            "Use a new or empty output directory; do not mix figure runs")
    out.mkdir(parents=True,exist_ok=True)
    manifest={"mode":"public_only" if public_only else "local_analysis",
              "sources":{k:{"file":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
                         for k,p in sources.items()},
              "results":{}}
    def read(k,**kw): return pd.read_csv(sources[k],**kw)
    for name in LEGACY:
        shutil.copyfile(sources[name],out/f"{name}.png")
    pathways(out)
    manifest["results"]["nutrient_edges"]=nutrient(read("nutrient",index_col=0),out)
    anomalies(read("anomalies"),out)
    manifest["results"]["study_area"]=study_area(read_graph_locations(sources["graph_locations"]),
        read("survey",encoding="latin-1") if "survey" in sources else None,out,basemap)
    manifest["results"]["physical_network_edges"]=fcm_network(read("physical",index_col=0),
        PHYSICAL_EDGES,out,"fcm_physical_network","Selected physical FCM associations (daily lag)")
    fcm_network(read("nutrient",index_col=0),EDGES,out,"fcm_nutrient_network",
                "Selected nutrient FCM associations (monthly lag)")
    if not public_only:
        manifest["results"].update(transitions(read("matrix"),out))
        survival(read("survival"),out)
        manifest["results"]["exposure"]=exposure(read("fcm"),read("baseline"),out)
        manifest["results"]["warning"]=warning(read("warning"),out)
        manifest["results"]["brier"]=brier(read("brier"),out)
    manifest["outputs"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(out.iterdir()) if p.is_file()}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return manifest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("."))
    ap.add_argument("--trusted",type=Path,default=Path("trustworthy_outputs"))
    ap.add_argument("--fcm",type=Path,default=Path("fcm_v2_outputs"))
    ap.add_argument("--out",type=Path,default=Path("trustworthy_outputs/publication_figures"))
    ap.add_argument("--public-only",action="store_true")
    ap.add_argument("--survey",type=Path,help="Local historical survey CSV (full mode only)")
    ap.add_argument("--basemap",action="store_true",help="Opt in to online Esri tiles; requires contextily")
    args=ap.parse_args()
    try:
        result=build(args.root,args.trusted,args.fcm,args.out,args.public_only,args.survey,args.basemap)
    except (ValueError,KeyError,FileNotFoundError) as exc:
        ap.error(str(exc))
    print(f"Generated {len(result['outputs'])} figure assets in {args.out}")


if __name__=="__main__":
    main()
