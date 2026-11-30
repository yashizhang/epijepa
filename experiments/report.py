"""Regenerate benchmark and pilot tables and plots from durable run outputs."""
import csv
import datetime
import hashlib
import json
import statistics
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import OUT, ROOT, PROTOCOL, Run, atomic, read_json, save_json
from .plan import CANDIDATES, FINAL, SCIENTIFIC
from .queue import locked, refresh

NAMES={"local":"LocalEpi","slice":"SliceEpi","cond":"CondEpi","epi":"EpiJEPA","align":"Alignment","sigreg":"SIGReg"}
COLORS=dict(zip(NAMES,["#a33c2d","#007b78","#704494","#2666a4","#696969","#b37a00"]))
COMPARISONS=(("cifar","reference"),("cifar","raw"),("imagenette","raw"))
EVIDENCE=ROOT/"evidence"
PLOTS=EVIDENCE/"figures"


def table(path,rows):
    cols=list(dict.fromkeys(k for row in rows for k in row))
    import io
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=cols,lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k:json.dumps(v,separators=(",",":"),allow_nan=False) if isinstance(v,(dict,list,tuple)) else v
                    for k,v in row.items()})
    atomic(path,lambda f:f.write(buf.getvalue().encode()))


def measurement_digest(rows):
    fields=("key","status","epoch","S0","backbone_validation_accuracy","backbone_test_accuracy","backbone_knn20",
            "raw_head_trace","raw_head_effective_rank","final_normalized_score","training_hours")
    values=[[r.get(k) for k in fields] for r in sorted(rows,key=lambda r:r["key"])]
    return hashlib.sha256(json.dumps(values,separators=(",",":")).encode()).hexdigest()


def load_rows(plan):
    rows, traces, costs=[],{},[]
    for job in plan.jobs.values():
        if job["official"]:
            continue
        spec=Run(**job["run"])
        path=spec.folder
        result=read_json(path/"result.json",{})
        state=read_json(path/"status.json",{})
        hist=read_json(path/"history.json",[])
        ini=read_json(path/"initial.json",{})
        cal=read_json(path/"calibration.json",{})
        conf=read_json(path/"config.json",{})
        row=dict(key=spec.key,**job["run"],stage=job["stage"],status=job["status"],
                 reason=state.get("reason",job.get("depends_on")),epoch=result.get("epochs",hist[-1]["epoch"] if hist else 0),
                 target_epochs=spec.recipe["epochs"],A0=cal.get("A0"),S0=cal.get("S0"),inner_lr=cal.get("inner_lr"),
                 calibration_attempts=len(cal.get("score_attempts",[])),experiment_revision=conf.get("code_revision"),
                 gpu=conf.get("gpu"),artifact_directory=str(path))
        final=result.get("final_fixed",{})
        observations=read_json(path/"optimizer-observations.json",[])
        health=read_json(path/"optimizer-final.json") or (observations[-1] if observations else None)
        if health:
            row.update(optimizer_finite=health["optimizer_finite"],optimizer_checked_epoch=health["epoch"],
                       observed_skipped_updates=health["skipped_updates"],observed_adam_steps=min(health["adam_steps"],default=0),
                       nonfinite_first_moments=health["nonfinite_optimizer_coordinates"]["exp_avg"],
                       nonfinite_second_moments=health["nonfinite_optimizer_coordinates"]["exp_avg_sq"])
        for k,loc in final.items():
            for metric in ("trace","trace_ratio","effective_rank","participation_ratio","mean_norm","sample_norm","pairwise_distance"):
                row[k+"_"+metric]=loc[metric]
            for threshold,flag in loc["sensitivity"].items():
                row[f"{k}_collapsed_at_{threshold}"]=flag
        for loc,metrics in result.get("metrics",{}).items():
            for k,v in metrics.items():
                if loc=="backbone" and k=="effective_rank":
                    row["backbone_reference_validation_rank"]=v
                else:
                    row[loc+"_"+k]=v
        if "online_final" in result:
            row.update(online_final=result["online_final"],online_best=result["online_best"])
        if spec.dataset=="imagenette" and hist:
            best=max(hist,key=lambda h:h["online_validation_accuracy"])
            row.update(highest_observed_online=best["online_validation_accuracy"],best_online_epoch=best["epoch"],
                       last_observed_online=hist[-1]["online_validation_accuracy"])
        official=(read_json(path/"official.json") if plan.test_lock and spec.key in plan.test_lock["official_runs"] else None)
        if official:
            for loc,metrics in official["metrics"].items():
                row[loc+"_test_accuracy"]=metrics["test_accuracy"]
                row[loc+"_test_knn20"]=metrics["test_knn20"]
            row["official_probe_seconds"]=official["seconds"]["official_probe"]
            row["official_peak_GiB"]=official["peak_bytes"]["official_probe"]/2**30
        costspec=result.get("cost",state)
        seconds=costspec.get("seconds",{})
        peak=costspec.get("peak_allocated_bytes",costspec.get("peak_bytes",{}))
        if seconds:
            wall=costspec.get("total_wall_seconds")
            source="training process timer" if wall is not None else None
            logs=sorted(path.glob("train-*.log"))
            if wall is None and row["status"] in SCIENTIFIC and len(logs)==1 and state.get("updated"):
                start=datetime.datetime.strptime(logs[0].stem,"train-%Y%m%dT%H%M%S.%fZ").replace(tzinfo=datetime.timezone.utc)
                wall=state["updated"]-start.timestamp()
                source="attempt start to terminal status, including process startup"
            costs.append(dict(key=spec.key,status=row["status"],**{k+"_s":v for k,v in seconds.items()},
                              **{k+"_peak_GiB":v/2**30 for k,v in peak.items()},official_probe_seconds=row.get("official_probe_seconds"),
                              official_probe_peak_GiB=row.get("official_peak_GiB"),total_wall_s=wall,wall_source=source,
                              total_gpu_h=wall/3600 if wall is not None else None))
            row["training_hours"]=seconds.get("training",0)/3600
            row["peak_training_GiB"]=peak.get("training",0)/2**30
        if hist:
            row.update(final_score=hist[-1]["score"],final_normalized_score=hist[-1]["normalized_score"],
                       examples_per_second=sum(h["steps"]*spec.recipe["batch"] for h in hist)/sum(h["training_seconds"] for h in hist))
        rows.append(row)
        traces[spec.key]=(ini,hist)
    return rows,traces,costs


def grouped(rows):
    groups=defaultdict(list)
    for r in rows:
        if r["status"] in FINAL:
            groups[(r["dataset"],r["norm"],r["method"],r["weight"],r["only"])].append(r)
    result=[]
    for key,rs in groups.items():
        entry=dict(zip(("dataset","norm","method","weight","only"),key),seeds=",".join(str(r["seed"]) for r in rs),n=len(rs))
        for col in ("backbone_validation_accuracy","backbone_test_accuracy","backbone_knn20","raw_head_trace","raw_head_trace_ratio",
                    "raw_head_effective_rank","raw_head_participation_ratio","loss_input_effective_rank","training_hours",
                    "peak_training_GiB","examples_per_second","online_final","online_best","final_normalized_score"):
            values=[r[col] for r in rs if r.get(col) is not None]
            if values:
                entry[col+"_mean"]=statistics.mean(values)
                entry[col+"_sample_sd"]=statistics.stdev(values) if len(values)>1 else None
                entry[col+"_n"]=len(values)
        result.append(entry)
    return result


def relevant(r,dataset,comparison):
    if r["dataset"]!=dataset:
        return False
    norm="bn" if dataset=="cifar" and comparison=="reference" and r["method"]!="sigreg" else "raw"
    return r["norm"]==norm


def choice_weight(plan,dataset,comparison,method):
    if method=="align": return 0.
    if method=="sigreg": return 10. if dataset=="cifar" else .02
    if method=="epi" and dataset=="cifar" and comparison=="reference": return .3
    if method=="epi" and dataset=="imagenette": return .1
    norm="bn" if comparison=="reference" else "raw"
    return plan.selections.get(f"{dataset}/{norm}/{method}",{}).get("weight")


def representative(rows,plan,dataset,comparison,method):
    choices=[r for r in rows if relevant(r,dataset,comparison) and r["method"]==method and r["seed"]==0 and not r["only"]]
    weight=choice_weight(plan,dataset,comparison,method)
    if weight is None:
        weight=.1 if dataset=="cifar" else .05
    return next((r for r in choices if r["weight"]==weight),None)


def measurement_axis(ax):
    curves=[np.asarray(line.get_ydata(),dtype=float) for line in ax.lines]
    if not curves:
        return
    values=np.concatenate(curves)
    values=values[np.isfinite(values)]
    if not len(values):
        return
    if values.min()>0:
        ax.set_yscale("log")
        return
    nonzero=np.abs(values[values!=0])
    if not len(nonzero):
        ax.set_yticks([0])
        return
    # Use the smallest measured magnitude for the linear region around zero.
    # A fixed tiny threshold would add empty decades and obscure exact collapse.
    low=int(np.floor(np.log10(nonzero.min())))
    ax.set_yscale("symlog",linthresh=10.**low)
    pos,neg=values[values>0],-values[values<0]
    hi_pos=int(np.floor(np.log10(pos.max()))) if len(pos) else low-1
    hi_neg=int(np.floor(np.log10(neg.max()))) if len(neg) else low-1
    step=max(1,int(np.ceil((hi_pos+hi_neg-2*low+2)/6)))
    first=low+step//2
    ticks=sorted([-10.**e for e in range(first,hi_neg+1,step)]+[0.]+[10.**e for e in range(first,hi_pos+1,step)])
    ax.set_yticks(ticks)
    if not len(neg):
        ax.set_ylim(bottom=0)
    elif not len(pos):
        ax.set_ylim(top=0)


def plots(rows,traces,plan,pilots):
    PLOTS.mkdir(parents=True,exist_ok=True)
    paths=[]
    def save(fig,name):
        fig.tight_layout()
        dest=PLOTS/(name+".png")
        fig.savefig(dest,dpi=145,bbox_inches="tight")
        plt.close(fig)
        paths.append(name)
    if pilots:
        fig,ax=plt.subplots(figsize=(9,max(3,len(pilots)*.28)))
        ax.barh([f"{r['dataset'].capitalize()} · {NAMES[r['method']]} · {r['norm'].upper()}" for r in pilots],[r["images_per_second"] for r in pilots],color=[COLORS[r["method"]] for r in pilots])
        ax.set_xlabel("Images per second over four updates, including first-step gradient diagnostics")
        ax.set_title("Real-data profiles on one H100")
        save(fig,"pilot_throughput")
    final=[r for r in rows if r["status"] in FINAL]
    if final:
        fig,axes=plt.subplots(1,3,figsize=(14,4),sharey=True)
        for ax,(ds,comp) in zip(axes,COMPARISONS):
            for m in NAMES:
                subset=[r for r in final if relevant(r,ds,comp) and r["method"]==m and not r["only"] and r["seed"]==0]
                if not subset: continue
                subset.sort(key=lambda r:r["weight"])
                xs=[r["weight"] for r in subset]
                ys=[r["backbone_validation_accuracy"]*100 for r in subset]
                if xs==[0.]:
                    ax.axhline(ys[0],label=NAMES[m],color=COLORS[m],ls=":")
                else:
                    ax.plot(xs,ys,"o-",label=NAMES[m],color=COLORS[m])
            ax.set(xscale="log",xlabel="Regularization weight",title=f"{ds} · {comp}")
            if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=7)
        axes[0].set_ylabel("Seed-0 frozen validation accuracy (%)")
        save(fig,"validation_accuracy")
        if any(v.get("weight") is not None for v in plan.selections.values()):
            fig,axes=plt.subplots(1,3,figsize=(14,4.7),sharey=True)
            for ax,(ds,comp) in zip(axes,COMPARISONS):
                official=ds=="cifar" and plan.test_lock is not None
                metric="backbone_test_accuracy" if official else "backbone_validation_accuracy"
                labels=[]
                for m in ("align","epi","sigreg",*CANDIDATES):
                    weights=([.1,.2] if ds=="imagenette" and m=="epi" else [choice_weight(plan,ds,comp,m)])
                    for weight in weights:
                        label=NAMES[m]+(f" {weight:g}" if len(weights)>1 else "")
                        index=len(labels)
                        labels.append(label)
                        vals=[100*r[metric] for r in final if relevant(r,ds,comp) and r["method"]==m and
                              r["weight"]==weight and not r["only"] and r.get(metric) is not None]
                        if vals:
                            ax.errorbar(index,statistics.mean(vals),yerr=statistics.stdev(vals) if len(vals)>1 else None,
                                        color=COLORS[m],marker="o",capsize=4,markersize=6)
                        elif m in CANDIDATES:
                            norm="bn" if comp=="reference" else "raw"
                            decision=plan.selections.get(f"{ds}/{norm}/{m}")
                            if decision and decision["weight"] is None:
                                ax.text(index,.04,"No eligible\nrun",transform=ax.get_xaxis_transform(),
                                        ha="center",va="bottom",fontsize=8,color="#555555")
                ax.set_xticks(range(len(labels)),labels,rotation=38,ha="right")
                ax.set_xlim(-.6,len(labels)-.4)
                ax.set_ylim(0,100)
                split="Official test" if official else "Validation"
                dataset="CIFAR-10" if ds=="cifar" else "Imagenette"
                label="reference recipes" if comp=="reference" else "raw outputs"
                ax.set_title(f"{dataset} · {label}\n{split}")
                ax.grid(axis="y",alpha=.25)
            axes[0].set_ylabel("Frozen backbone accuracy (%), mean ± sample SD")
            save(fig,"selected_accuracy")
    observed=any(h for _,h in traces.values())
    if not observed: return paths
    for kind,labels in [("variance_rank",("Raw-head trace / initial trace","Covariance effective rank")),
                         ("scale_behavior",("Raw-head mean-vector norm","Score / fixed initial scale")),
                         ("covariance_spectra",("Raw-head covariance eigenvalue","Backbone covariance eigenvalue")),
                         ("training_cost",("Cumulative training GPU-hours","Training images per second"))]:
        fig,axes=plt.subplots(2,3,figsize=(15,7),squeeze=False)
        any_line=False
        for col,(ds,comp) in enumerate(COMPARISONS):
            for m in NAMES:
                row=representative(rows,plan,ds,comp,m)
                if not row: continue
                ini,hist=traces[row["key"]]
                if not hist: continue
                points=[(0,ini)]+[(h["epoch"],h["fixed"]) for h in hist if "fixed" in h]
                if not ini: continue
                epochs=[e for e,_ in points]
                locs=[f["raw_head"] for _,f in points]
                ep=[h["epoch"] for h in hist]
                name=f"{NAMES[m]} ({row['weight']:g})"
                if row["status"] in ("diverged","collapsed"):
                    name+=f" · {row['status']}"
                if kind=="variance_rank":
                    pairs=[(epochs,[v["trace_ratio"] for v in locs]),(epochs,[v["effective_rank"] for v in locs])]
                elif kind=="scale_behavior":
                    pairs=[(epochs,[v["mean_norm"] for v in locs]),(ep,[h["normalized_score"] for h in hist])]
                elif kind=="covariance_spectra":
                    last_e,last=points[-1]
                    name+=f" e{last_e}"
                    pairs=[(np.arange(1,len(last[k]["spectrum"])+1),last[k]["spectrum"]) for k in ("raw_head","backbone")]
                else:
                    pairs=[(ep,np.cumsum([h["training_seconds"] for h in hist])/3600),
                           (ep,[h["examples_per_second"] for h in hist])]
                for line,(xs,ys) in enumerate(pairs):
                    ax=axes[line,col]
                    ax.plot(xs,ys,label=name,color=COLORS[m],lw=1.35,marker="." if len(xs)<20 else None)
                    any_line=True
            for line in range(2):
                ax=axes[line,col]
                ax.grid(alpha=.2)
                ax.set_xlabel("Eigenvalue index" if kind=="covariance_spectra" else "Epoch")
                if col==0: ax.set_ylabel(labels[line])
                if line==0: ax.set_title(f"{ds} · {comp}")
                if kind=="covariance_spectra" or (kind=="variance_rank" and line==0) or kind=="scale_behavior":
                    measurement_axis(ax)
                if line==0 and ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=7)
        if any_line: save(fig,kind)
        else: plt.close(fig)
    return paths


def fmt(group,col,digits=2,mult=1):
    values=[r[col]*mult for r in group if r.get(col) is not None]
    if not values: return "—"
    def number(x):
        if x and (abs(x)<max(10**(-digits),1e-3) or abs(x)>=1e6):
            return f"{x:.2e}"
        return f"{x:.{digits}f}"
    sd=" ± "+number(statistics.stdev(values)) if len(values)>1 else ""
    return number(statistics.mean(values))+sd


def comparison_report(lines,rows,plan,ds,comp):
    selected={}
    for m in ("align","sigreg","epi",*CANDIDATES):
        w=choice_weight(plan,ds,comp,m)
        selected[m]=[r for r in rows if relevant(r,ds,comp) and r["method"]==m and r["weight"]==w and not r["only"] and r["status"] in FINAL]
    if not any(selected.values()):
        lines.append("Frozen validation measurements for the fixed controls and selected configurations are pending.\n")
        return
    lines.extend(["| Method | Weight | Seeds | Frozen validation % | 20-NN % | Raw trace | Raw trace / init | Raw covariance rank | Loss-input rank | Training GPU-h |",
                  "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
    comparisons=list(selected.items())
    if ds=="imagenette":
        other=[r for r in rows if r["dataset"]==ds and r["status"] in FINAL and r["method"]=="epi" and r["weight"]==.2 and not r["only"]]
        comparisons.insert(3,("epi",other))
    for m,rs in comparisons:
        if not rs:
            norm="bn" if comp=="reference" else "raw"
            decision=plan.selections.get(f"{ds}/{norm}/{m}")
            if m in CANDIDATES and decision and decision["weight"] is None:
                lines.append(f"| {NAMES[m]} | No eligible weight | "+" | ".join(["—"]*8)+" |")
            continue
        seeds=", ".join(str(r["seed"]) for r in rs)
        lines.append(f"| {NAMES[m]} | {rs[0]['weight']:g} | {seeds} | {fmt(rs,'backbone_validation_accuracy',2,100)} | {fmt(rs,'backbone_knn20',2,100)} | {fmt(rs,'raw_head_trace',4)} | {fmt(rs,'raw_head_trace_ratio',4)} | {fmt(rs,'raw_head_effective_rank',2)} | {fmt(rs,'loss_input_effective_rank',2)} | {fmt(rs,'training_hours',2)} |")
    lines.append("")


def imagenette_measurements(lines,rows):
    measured=[r for r in rows if r["dataset"]=="imagenette" and
              (r["status"] in SCIENTIFIC or r.get("backbone_validation_accuracy") is not None)]
    if not measured:
        return
    lines.extend(["The final online and frozen columns require the full 800 epochs. The highest observed online accuracy uses the available complete epochs. Its epoch appears in parentheses. The frozen backbone probe determines selection.","",
                  "| Method | λ or objective | Seed | Status | Epochs | Final online % | Highest online % (epoch) | Frozen validation % | 20-NN % |",
                  "|---|---|---:|---|---:|---:|---:|---:|---:|"])
    for r in measured:
        best=fmt([r],"highest_observed_online",2,100)
        if r.get("best_online_epoch") is not None:
            best+=f" ({r['best_online_epoch']})"
        objective="score only" if r["only"] else f"{r['weight']:g}"
        lines.append(f"| {NAMES[r['method']]} | {objective} | {r['seed']} | {r['status']} | {r['epoch']} | {fmt([r],'online_final',2,100)} | {best} | {fmt([r],'backbone_validation_accuracy',2,100)} | {fmt([r],'backbone_knn20',2,100)} |")
    lines.append("")
    controls=[r for r in measured if r["method"] in ("align","epi","sigreg") and r.get("backbone_reference_standardized_train_rank") is not None]
    if controls:
        lines.extend(["The upstream Imagenette rank uses coordinate-standardized backbone features from the training set. The raw backbone and head ranks below use 2,048 fixed validation images in evaluation mode.","",
                      "| Control | λ | Seed | Standardized training backbone rank | Raw validation backbone rank | Raw validation head rank |",
                      "|---|---:|---:|---:|---:|---:|"])
        for r in controls:
            lines.append(f"| {NAMES[r['method']]} | {r['weight']:g} | {r['seed']} | {fmt([r],'backbone_reference_standardized_train_rank')} | {fmt([r],'backbone_effective_rank')} | {fmt([r],'raw_head_effective_rank')} |")
        lines.append("")


def cifar_search(lines,rows,plan):
    methods=[(n,m) for n in ("bn","raw") for m in CANDIDATES]+[("raw","epi")]
    index={(r["norm"],r["method"],r["weight"],r["seed"]):r for r in rows if r["dataset"]=="cifar" and not r["only"]}
    def cell(r):
        if r is None:
            return "—"
        if r.get("backbone_validation_accuracy") is not None:
            measured=f"{100*r['backbone_validation_accuracy']:.2f}"
            return measured if r["status"]=="completed" else measured+f" ({r['status']})"
        if r["status"]=="diverged":
            return f"failed e{r['epoch']+1}"
        return r["status"]
    lines.extend(["## CIFAR validation search","",
                  "The first table gives seed-0 frozen backbone percentages. The 0.003 and 3 rows contain only boundary extensions. A numerical failure after 100 epochs keeps its measured probe and status. Early failures show the first unfinished epoch.","",
                  "| β | "+" | ".join(f"{NAMES[m]} {n.upper()}" for n,m in methods)+" |",
                  "|---:|"+"---:|"*len(methods)])
    weights=sorted({r["weight"] for r in rows if r["dataset"]=="cifar" and not r["only"] and r["seed"]==0 and (r["norm"],r["method"]) in methods})
    for w in weights:
        lines.append(f"| {w:g} | "+" | ".join(cell(index.get((n,m,w,0))) for n,m in methods)+" |")
    finalists=[r for r in rows if r["stage"]=="2-confirm"]
    if finalists:
        lines.extend(["","The confirmation means require three eligible seeds. The selected row has the highest three-seed mean in its comparison.","",
                      "| Head | Method | β | Seed 0 % | Seed 1 % | Seed 2 % | Mean ± SD % | Decision |",
                      "|---|---|---:|---:|---:|---:|---:|---|"])
        for n,m in methods:
            decision=plan.selections.get(f"cifar/{n}/{m}")
            for w in sorted({r["weight"] for r in finalists if (r["norm"],r["method"])==(n,m)}):
                triple=[index[n,m,w,s] for s in range(3)]
                valid=all(r["status"]=="completed" for r in triple)
                outcome="eligible" if valid else "ineligible"
                if decision is None:
                    outcome="pending"
                elif decision["weight"]==w:
                    outcome="selected"
                avg=fmt(triple,"backbone_validation_accuracy",2,100) if valid else "—"
                lines.append(f"| {n} | {NAMES[m]} | {w:g} | "+" | ".join(cell(r) for r in triple)+f" | {avg} | {outcome} |")
    lines.append("")


def official_measurements(lines,rows):
    observed=[r for r in rows if r.get("backbone_test_accuracy") is not None]
    if not observed:
        lines.append("No new official-test measurement is available.")
        return
    by_config=defaultdict(list)
    for r in observed:
        by_config[r["norm"],r["method"],r["weight"]].append(r)
    lines.extend(["Each seed column gives the frozen backbone validation / official test percentages. Aggregates use the sample SD across seeds. The raw SIGReg control serves both CIFAR comparisons.","",
                  "| Head | Method | β | Seed 0 | Seed 1 | Seed 2 | Official backbone % | Official 20-NN % |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for (norm,method,weight),observations in by_config.items():
        seed_results={r["seed"]:f"{100*r['backbone_validation_accuracy']:.2f} / {100*r['backbone_test_accuracy']:.2f}" for r in observations}
        cells=" | ".join(seed_results.get(i,"—") for i in range(3))
        lines.append(f"| {norm} | {NAMES[method]} | {weight:g} | {cells} | {fmt(observations,'backbone_test_accuracy',2,100)} | {fmt(observations,'backbone_test_knn20',2,100)} |")


def ablation_measurements(lines,rows):
    groups=defaultdict(list)
    for r in rows:
        if r["only"]:
            groups[r["dataset"],r["norm"],r["method"]].append(r)
    if not groups:
        return
    lines.extend(["","The ablation removes agreement and trains on −S/S₀. Each seed cell gives the full-budget frozen backbone accuracy when available. A dagger marks a retained probe from a run with nonfinite optimizer state. The group summaries use eligible full-budget runs. Early failures show the epoch in which the objective diverged.","",
                  "| Dataset | Head | Score only | Seed 0 % | Seed 1 % | Seed 2 % | Eligible mean % | Raw trace / init | Raw covariance rank |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|"])
    for (dataset,norm,method),observations in sorted(groups.items()):
        cells={}
        for r in observations:
            acc=r.get("backbone_validation_accuracy")
            if acc is not None:
                suffix={"diverged":"†","collapsed":" (collapsed)"}.get(r["status"],"")
                cells[r["seed"]]=f"{100*acc:.2f}"+suffix
            elif r["status"]=="diverged":
                cells[r["seed"]]=f"failed e{r['epoch']+1}"
            else:
                cells[r["seed"]]=r["status"]
        seeds=" | ".join(cells.get(i,"—") for i in range(3))
        eligible=[r for r in observations if r["status"]=="completed"]
        lines.append(f"| {dataset} | {norm} | {NAMES[method]} | {seeds} | {fmt(eligible,'backbone_validation_accuracy',2,100)} | {fmt(eligible,'raw_head_trace_ratio',4)} | {fmt(eligible,'raw_head_effective_rank')} |")


def report():
    EVIDENCE.mkdir(exist_ok=True)
    with locked(OUT/"locks/manifest.lock"):
        plan=refresh()
    rows,traces,costs=load_rows(plan)
    groups=grouped(rows)
    cohort_keys=("dataset","norm","method","weight","only","optimizer_finite")
    cohorts=defaultdict(list)
    for row in rows:
        if row.get("raw_head_trace") is not None:
            cohorts[tuple(row.get(k) for k in cohort_keys)].append(row)
    sensitivity=[]
    for key,members in cohorts.items():
        for loc in ("backbone","raw_head","loss_input"):
            counts={f"below_{t}":sum(r[f"{loc}_collapsed_at_{t}"] for r in members) for t in PROTOCOL["collapse"]["sensitivity"]}
            sensitivity.append({**dict(zip(cohort_keys,key)),"location":loc,"n":len(members),**counts})
    table(EVIDENCE/"collapse_sensitivity.csv",sensitivity)
    table(EVIDENCE/"runs.csv",rows)
    table(EVIDENCE/"groups.csv",groups)
    table(EVIDENCE/"cost.csv",costs)
    reference={(r["method"],r["beta"],r["seed"]):r for r in read_json(ROOT/"results/cifar_validation.json")}
    replications=[]
    for r in rows:
        if r["stage"]!=1: continue
        ref=reference[(r["method"],r["weight"],r["seed"])]
        measured=r.get("backbone_validation_accuracy")
        replications.append(dict(key=r["key"],status=r["status"],seed=r["seed"],
            external_validation_pct=ref["backbone_val"],reproduction_validation_pct=100*measured if measured is not None else None,
            difference_pp=100*measured-ref["backbone_val"] if measured is not None else None,
            external_embedding_rank=ref["embedding_rank"],reproduction_embedding_rank=r.get("embedding_effective_rank")))
    table(EVIDENCE/"reproduction.csv",replications)
    digest=measurement_digest(rows)
    save_json(EVIDENCE/"aggregate.json",dict(rows=rows,groups=groups,contingent=plan.reservations,selections=plan.selections,
                                             measurement_sha256=digest))
    trajectory=[]
    objectives=[]
    for r in rows:
        ini,hist=traces[r["key"]]
        for h in hist:
            curve=h.get("scale_curve")
            scale=curve[-1] if curve else [None]*4
            objectives.append(dict(key=r["key"],epoch=h["epoch"],alignment=h["alignment"],score=h["score"],
                normalized_score=h["normalized_score"],alignment_term=h["alignment_term"],regularization_term=h["regularization_term"],
                alignment_grad_norm=h.get("alignment_grad_norm"),regularizer_grad_norm=h.get("regularizer_grad_norm"),
                gradient_ratio=h.get("regularizer_over_alignment"),fit_curve=h.get("fit_curve"),held_curve=h.get("held_curve"),
                initial_view_nll=h.get("initial_nll"),view_scores=h.get("view_scores"),negative_task_fraction=h.get("negative_task_fraction"),
                mean_batch_min_scale=scale[0],mean_batch_max_scale=scale[1],scale_saturation_fraction=scale[2],nonfinite_scale_fraction=scale[3]))
        for ep,fixed in ([(0,ini)] if ini else [])+[(h["epoch"],h["fixed"]) for h in hist if "fixed" in h]:
            for loc,values in fixed.items():
                trajectory.append(dict(key=r["key"],epoch=ep,location=loc,**{k:values[k] for k in
                    ("trace","trace_ratio","effective_rank","participation_ratio","rank_fraction","mean_norm","sample_norm","pairwise_distance","collapsed")}))
    table(EVIDENCE/"trajectories.csv",trajectory)
    table(EVIDENCE/"objectives.csv",objectives)
    failures=[]
    for row in rows:
        failure=read_json(OUT/"runs"/row["key"]/"nonfinite.json")
        if not failure: continue
        diag=failure.get("auxiliary",{})
        failures.append(dict(key=row["key"],epoch=failure["epoch"],step=failure["step"],score=failure.get("score"),
                             alignment=failure.get("alignment"),loss=failure.get("loss"),gradients=failure.get("gradients"),
                             view_scores=diag.get("view_scores"),fit_nll=diag.get("fit_curve"),held_nll=diag.get("held_curve"),
                             density_scale_curve=diag.get("scale_curve"),negative_task_fraction=diag.get("negative_task_fraction")))
    table(EVIDENCE/"nonfinite_steps.csv",failures)
    pilots=[]
    for r in plan.pilots.values():
        spec=Run(**r["run"])
        res=read_json(spec.folder/"result.json")
        if not res: continue
        h=read_json(spec.folder/"history.json")[-1]
        pilots.append(dict(key=spec.key,dataset=spec.dataset,method=spec.method,norm=spec.norm,S0=res["calibration"]["S0"],
                           last_trace_ratio=h["fixed"]["raw_head"]["trace_ratio"],loss=h["loss"],score=h["score"],
                           alignment_grad_norm=h["alignment_grad_norm"],regularizer_grad_norm=h["regularizer_grad_norm"],
                           covariance_rank=h["fixed"]["raw_head"]["effective_rank"],images_per_second=h["examples_per_second"],
                           training_peak_GiB=res["cost"]["peak_allocated_bytes"]["training"]/2**30))
    table(EVIDENCE/"pilot_profiles.csv",pilots)
    attempts=[]
    for kind in ("pilots","runs","failure-replays/runs"):
        for path in sorted((OUT/kind).glob("*/*.log")):
            log=path.read_text(errors="replace").splitlines()
            errors=[line for line in log if ("Error:" in line or "Exception:" in line) and not line.startswith(" ")]
            attempts.append(dict(kind=kind,key=path.parent.name,attempt=path.name,log=str(path),
                                 error=errors[-1] if errors else None,last_line=log[-1] if log else None))
    table(EVIDENCE/"attempts.csv",attempts)
    replays=[dict(key=p.parent.name,**read_json(p)) for p in sorted((OUT/"runs").glob("*/failure-replay.json"))]
    if replays:
        table(EVIDENCE/"failure_replays.csv",replays)
    figures=plots(rows,traces,plan,pilots)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    counts=Counter(r["status"] for r in rows)
    complete=not plan.reservations and all(r["status"] in SCIENTIFIC for r in plan.jobs.values())
    if complete:
        n_probed=sum(r.get("backbone_validation_accuracy") is not None for r in rows)
        n_test=sum(r.get("backbone_test_accuracy") is not None for r in rows)
        n_failed_full=sum(r.get("backbone_validation_accuracy") is not None and r.get("optimizer_finite") is False for r in rows)
        overview=(f"All {len(rows)} scheduled training trials reached a terminal outcome. {n_probed} reached the full epoch budget and produced frozen probes, "
                  f"including {n_failed_full} with nonfinite optimizer state. The other {len(rows)-n_probed} ended early. "
                  "Terminal classifications are "+", ".join(f"{v} {k}" for k,v in sorted(counts.items()))+
                  f". The validation lock authorized {n_test} official CIFAR evaluations.")
    else:
        overview=(f"Snapshot at {stamp}. The resolved training manifest contains "+", ".join(f"{v} {k}" for k,v in sorted(counts.items()))+
                  f". An additional {len(plan.reservations)} groups depend on earlier measurements.")
    lines=["# EpiJEPA study results","",overview+" [Per-run observations](evidence/runs.csv) · [Manifest](../artifacts/manifest.json)",""]
    if complete and (EVIDENCE/"completion.json").is_file():
        lines.extend(["[Independent trial, selection and checkpoint audit](evidence/completion.json) · [Update budgets and source integrity](evidence/study-audit.json) · [Experiment revision for each run](evidence/code_provenance.csv)",""])
    discussion=read_json(EVIDENCE/"interpretation.json",{})
    if discussion.get("measurement_sha256")!=digest or not complete:
        discussion={}
    if discussion:
        lines.extend([discussion["overview"],""])
    lines.extend(["## External reference results","",
           "| Measurement | Alignment | EpiJEPA | SIGReg |","|---|---:|---:|---:|",
           "| CIFAR validation backbone, three seeds | 68.19 ± 0.43 | 77.55 ± 0.61 | 78.41 ± 0.22 |",
           "| CIFAR official test backbone, three seeds | 68.50 ± 0.35 | 76.64 ± 0.36 | 77.53 ± 0.34 |",
           "| Imagenette frozen validation backbone | 23.31 at 231 epochs | 87.16 at λ=0.1 and 87.67 at λ=0.2 | 90.22 at λ=0.02 |","",
           "These are published percentages. The reference CIFAR embedding covariance ranks are 58.4 for post-BN EpiJEPA and 24.7 for raw SIGReg. The original score-only EpiJEPA validation backbone reached 44.21 ± 0.63% on CIFAR and 37.35% on Imagenette. The saved CIFAR ablation summary does not independently identify its output-normalization flag. [Pinned reference results](https://github.com/the-puzzler/epijepa/blob/0d43616d8c362c97cbf431e6a1cc69a87545d17b/README.md)","",
           "## Reproduction of fixed controls",""])
    for m,w,n,external in [("align",0.,"bn",68.19),("epi",.3,"bn",77.55),("sigreg",10.,"raw",78.41)]:
        rs=[r for r in rows if r["dataset"]=="cifar" and r["method"]==m and r["norm"]==n and r["weight"]==w and not r["only"] and r["status"] in FINAL]
        text=f"{NAMES[m]} has {len(rs)}/3 full-schedule CIFAR probe results"
        if rs: text+=f", with validation accuracy {fmt(rs,'backbone_validation_accuracy',2,100)}%"
        if len(rs)==3:
            difference=statistics.mean(r["backbone_validation_accuracy"] for r in rs)*100-external
            text+=f" and a {difference:+.2f} percentage-point difference from the published validation mean"
            if abs(difference)>2: text+=". The difference exceeds the predeclared 2-point investigation threshold"
        lines.append(text+".")
    lines.append("[Per-seed comparisons against the published validation table](evidence/reproduction.csv)")
    reproduced=[r for r in rows if r["stage"]==1 and r.get("embedding_effective_rank") is not None]
    if len(reproduced)==9:
        ranks=[f"{NAMES[m]} {fmt([r for r in reproduced if r['method']==m],'embedding_effective_rank')}" for m in ("align","epi","sigreg")]
        lines.extend(["","On all 5,000 validation examples, the original covariance-rank calculation on the loss input gives "+", ".join(ranks)+
                      ". EpiJEPA and alignment use post-BatchNorm embeddings, and SIGReg uses raw embeddings. The raw-head and loss-input ranks in the comparison tables use the fixed 2,048-example diagnostic set."])
    lines.extend(["","## Reference recipes on CIFAR-10","",
                  "Alignment, EpiJEPA and the three candidates use non-affine output BatchNorm. SIGReg uses raw outputs. Accuracies refer to the backbone. Multiple seeds are summarized with the sample SD.",""])
    comparison_report(lines,rows,plan,"cifar","reference")
    lines.extend(["## Standalone comparison on CIFAR-10","","The loss receives raw head outputs in every arm. Backbone normalization is retained.",""])
    comparison_report(lines,rows,plan,"cifar","raw")
    cifar_search(lines,rows,plan)
    lines.extend(["## Imagenette transfer","","Both comparisons share the raw projector. The selected result is exploratory and validation-selected.",""])
    comparison_report(lines,rows,plan,"imagenette","raw")
    imagenette_measurements(lines,rows)
    lines.extend(["## Official CIFAR test","","The global lock permits evaluations only after all potentially dependent CIFAR selections resolve.",""])
    official_measurements(lines,rows)
    lines.extend(["","## Candidate outcomes",""])
    for m in CANDIDATES:
        rs=[r for r in rows if r["method"]==m]
        measured=[r for r in rs if r["status"] in FINAL and not r["only"]]
        lines.extend(["### "+NAMES[m],""])
        if discussion:
            lines.extend([discussion[m],""])
        probed=[r for r in rs if not r["only"] and r.get("backbone_validation_accuracy") is not None]
        if not probed:
            lines.append(f"No full-schedule frozen probe for {NAMES[m]} is available. The matched experiments have yet to establish variance retention, dimensional diversity, semantic accuracy or relative training cost.")
        if probed and len(probed)>len(measured):
            lines.append(f"{len(probed)-len(measured)} full-budget agreement runs have frozen probes alongside nonfinite optimizer state. Their per-seed accuracies remain in the failure table.")
        for ds,comp in COMPARISONS:
            screen=[r for r in measured if relevant(r,ds,comp) and r["seed"]==0]
            if len(screen)>=3:
                from scipy.stats import spearmanr
                scores=[r["final_normalized_score"] for r in screen]
                associations=[]
                for col,label in (("backbone_validation_accuracy","backbone accuracy"),("raw_head_trace","raw trace"),
                                  ("raw_head_sample_norm","sample norm"),("raw_head_effective_rank","covariance rank")):
                    outcomes=[r[col] for r in screen]
                    if len(set(scores))>1 and len(set(outcomes))>1:
                        associations.append(f"{label} {float(spearmanr(scores,outcomes).statistic):+.2f}")
                if associations:
                    lines.append(f"Across {len(screen)} seed-0 weights with a full schedule and finite optimizer state on {ds} {comp}, the Spearman correlations of the final normalized score are "+", ".join(associations)+". These associations use the same validation sweep as selection.")
            w=choice_weight(plan,ds,comp,m)
            selected=[r for r in measured if relevant(r,ds,comp) and r["weight"]==w]
            if not selected:
                norm="bn" if comp=="reference" else "raw"
                decision=plan.selections.get(f"{ds}/{norm}/{m}")
                if decision and decision["weight"] is None:
                    lines.append(f"For {ds} {comp}, {decision['reason']}. There is no selected full-budget comparison for this setting.")
                continue
            t=fmt(selected,"raw_head_trace_ratio",4)
            score=fmt(selected,"final_normalized_score",3)
            text=f"For {ds} {comp}, the selected weight {w:g} gives raw-head trace {fmt(selected,'raw_head_trace',4)} ({t}× initialization), covariance rank {fmt(selected,'raw_head_effective_rank')} and participation ratio {fmt(selected,'raw_head_participation_ratio')}. The final normalized score is {score} and mean sample norm is {fmt(selected,'raw_head_sample_norm')}. Frozen backbone accuracy is {fmt(selected,'backbone_validation_accuracy',2,100)}% and 20-NN is {fmt(selected,'backbone_knn20',2,100)}%. Training costs {fmt(selected,'training_hours')} GPU-hours at {fmt(selected,'examples_per_second',1)} images/s."
            comps=[]
            for base in ("align","epi","sigreg"):
                refw=choice_weight(plan,ds,comp,base)
                ref=[r for r in rows if relevant(r,ds,comp) and r["method"]==base and r["weight"]==refw and not r["only"] and r["status"] in FINAL]
                if ref:
                    diff=100*(statistics.mean(r["backbone_validation_accuracy"] for r in selected)-statistics.mean(r["backbone_validation_accuracy"] for r in ref))
                    rel_cost=statistics.mean(r["training_hours"] for r in selected)/statistics.mean(r["training_hours"] for r in ref)
                    comps.append(f"{diff:+.2f} points at {rel_cost:.2f}× the training cost of {NAMES[base]}")
            if comps: text+=" The backbone validation differences are "+", ".join(comps)+"."
            lines.append(text)
        failed=[r for r in rs if r["status"] in {"diverged","collapsed","invalid_calibration"}]
        unhealthy=[r for r in rs if r.get("optimizer_finite") is False]
        if unhealthy:
            lines.append(f"Saved AdamW states contain nonfinite coordinates in {len(unhealthy)} {NAMES[m]} runs. The per-run table gives the observed epoch, number of affected moments and skipped optimizer steps. Full-schedule probe observations are retained when available.")
        if failed:
            lines.append(f"The failure table records the last epoch, available measurements and cause for each affected run (n = {len(failed)}).")
        lines.append("")
    lines.extend(["## Search accounting, ablations and incomplete work",""])
    stages=Counter(str(r["stage"]) for r in rows)
    lines.append("Resolved training trial counts by stage are "+", ".join(f"{k} ({v})" for k,v in sorted(stages.items()))+". The initial CIFAR candidate screen uses one seed per coefficient. The two best eligible configurations receive two further seeds. [Configuration groups](evidence/groups.csv) · [Validation selections and contingent slots](evidence/aggregate.json)")
    ablation_measurements(lines,rows)
    if discussion:
        lines.extend(["",discussion["ablations"],""])
    failed=[r for r in rows if r["status"] in {"blocked","diverged","invalid_calibration","collapsed"}]
    if failed:
        lines.extend(["","| Run | Status | Last complete epoch | Frozen validation % | Raw covariance rank | Reason |","|---|---|---:|---:|---:|---|"])
        for r in failed: lines.append(f"| {r['key']} | {r['status']} | {r['epoch']} | {fmt([r],'backbone_validation_accuracy',2,100)} | {fmt([r],'raw_head_effective_rank')} | {r['reason'] or 'Raw-head trace below the declared threshold'} |")
    lines.extend(["","## Implementation checks and cost","","FP64 directional derivatives cover each candidate and both halves of the held-out rollout. On CIFAR, a deterministic small-batch check reproduced calibration, one AdamW update and BatchNorm state for all three reference controls. A CPU continuation check reproduced the model, optimizer, calibration and RNG states exactly. [Candidate checks](evidence/candidate-validation.txt) · [Reference and resume checks](evidence/protocol-validation.txt)",""])
    allocation=read_json(EVIDENCE/"eai_cost.json")
    if allocation:
        lines.append(f"The scheduler records {allocation['total_gpu_hours']:.2f} allocated GPU-hours across {allocation['verified_jobs']} single-H100 jobs on {allocation['account']} as of {allocation['as_of']}. This includes profiling, replay and verification. The cost table breaks down timed phases within benchmark runs. [EAI job accounting](evidence/eai_jobs.csv)")
        lines.append("")
    replay=read_json(EVIDENCE/"imagenette-resume.json")
    if replay:
        lines.append(f"On a real Imagenette CUDA continuation, the next image tensor, batch IDs, learning rates and scaler matched. The maximum next-loss difference was {replay['max_loss_difference']:.3g}. The largest parameter or buffer difference after the update was {replay['max_parameter_or_buffer_difference']:.3g}. [GPU replay evidence](evidence/imagenette-resume.json)")
    lines.extend(["",f"{len(pilots)} four-update real-data profiles have measurements at the prescribed input shapes. Their timings include startup and the first-step gradient diagnostic. [Pilot measurements](evidence/pilot_profiles.csv) · [Measured benchmark phase costs](evidence/cost.csv)","",
                  "In the fixed synthetic check all three methods assigned a positive score to a constant input. This establishes a failure mode of the score and leaves trained-representation behavior to the benchmark measurements. [Scores and perturbation responses](evidence/synthetic.json)","",
                  "The sweep, trajectory and spectrum plots use seed 0. The selected-accuracy plot shows sample SD for multiple observations and labels methods with no eligible run. Where a candidate has no selected weight, trajectory panels show β=0.1 or λ=0.05. Spectrum legends give the last measured epoch.",""])
    startup=[r for r in attempts if r["error"] and "No such file or directory: 'git'" in r["error"]]
    if replays:
        matched=sum(r["reproduced_at_same_step"] for r in replays)
        same_epoch=sum(r["replay_epoch"]==r["original_epoch"] for r in replays)
        lines.append(f"{len(replays)} early failures lacked an original epoch checkpoint. Independent replays started from the original seeds and configurations and saved their own diagnostic checkpoints. {same_epoch} reproduced divergence in the original failure epoch and {matched} at the original update. The replay inventory links the separately stored evidence. [Replay inventory](evidence/failure_replays.csv)")
        lines.append("")
    if startup:
        lines.append(f"The first Imagenette profiling job recorded {len(startup)} startup failures because its container lacked the Git executable. Reading the mounted checkout revision directly allowed the rerun to proceed. [Attempt log inventory](evidence/attempts.csv)")
        lines.append("")
    for fig in figures: lines.append(f"- [{fig.replace('_',' ').capitalize()}](evidence/figures/{fig}.png)")
    lines.extend(["","[Launch, resume, evaluation and regeneration commands](METHOD.md) · [Collapse-threshold sensitivity](evidence/collapse_sensitivity.csv) · [Raw-feature trajectories](evidence/trajectories.csv) · [Losses, auxiliary learning curves and scale saturation](evidence/objectives.csv) · [Failing updates and held-out NLL curves](evidence/nonfinite_steps.csv) · [Reference audit](REFERENCE_AUDIT.md)",""])
    atomic(ROOT/"RESULTS.md",lambda f:f.write("\n".join(lines).encode()))
    print("Generated",len(rows),"training rows,",len(groups),"measured configuration groups and",len(figures),"figures",flush=True)


if __name__=="__main__":
    report()
