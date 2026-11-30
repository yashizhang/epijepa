"""Derive runnable work and validation-only selections from durable artifacts."""
import dataclasses

from .common import OUT, PROTOCOL, Run, read_json
from .profile import pilot_specs

CANDIDATES = ("local","slice","cond")
SCIENTIFIC = {"completed","collapsed","invalid_calibration","diverged"}
FINAL = {"completed","collapsed"}


class Plan:
    def __init__(self):
        self.jobs, self.reservations, self.selections = {}, [], {}
        self.test_lock = None
        self.pilots = {}
        for dataset in ("cifar","imagenette"):
            for spec in pilot_specs(dataset):
                status = read_json(spec.folder/"status.json",{"status":"pending"})
                self.pilots[spec.key] = {"run":dataclasses.asdict(spec),**status}

    def add(self,dataset,method,norm,w,seed,stage,only=False,official=False):
        spec = Run(dataset,method,norm,w,seed,only)
        key = ("official/" if official else "")+spec.key
        if key in self.jobs:
            return self.jobs[key]
        status_path = spec.folder/("official-status.json" if official else "status.json")
        status = read_json(status_path,{"status":"pending"})
        if not official and status["status"] in FINAL:
            from .health import reconcile_full_result
            status = reconcile_full_result(spec.folder,status)
        if official and (spec.folder/"official.json").is_file():
            status = {"status":"completed"}
        row = {"key":key,"run":dataclasses.asdict(spec),"stage":stage,"official":official,**status}
        if not official:
            pilots = [p for p in self.pilots.values() if p["run"]["dataset"]==dataset and
                      p["run"]["method"]==method and p["run"]["norm"]==norm]
            if not pilots or pilots[0]["status"] not in SCIENTIFIC:
                row["depends_on"] = "real-data profile "+(Run(**pilots[0]["run"]).key if pilots else key)
        self.jobs[key]=row
        return row

    def reserve(self,dataset,method,norm,stage,seeds,count,reason):
        self.reservations.append(dict(dataset=dataset,method=method,norm=norm,stage=stage,seeds=seeds,
                                      maximum_runs=count,status="pending",depends_on=reason))

    @staticmethod
    def accuracy(row):
        res=read_json(Run(**row["run"]).folder/"result.json")
        return res["metrics"]["backbone"]["validation_accuracy"]

    def cifar(self):
        controls=[]
        for m,n,w in (("align","bn",0.),("epi","bn",.3),("sigreg","raw",10.),("align","raw",0.)):
            for seed in range(3):
                controls.append(self.add("cifar",m,n,w,seed,1 if (m,n)!=("align","raw") else 2))
        groups=[(m,n) for n in ("bn","raw") for m in CANDIDATES]+[("epi","raw")]
        grid=PROTOCOL["cifar"]["weights"]
        screens={}
        for m,n in groups:
            screens[m,n]=[self.add("cifar",m,n,w,0,2) for w in grid]
        all_screen=all(row["status"] in SCIENTIFIC for group in screens.values() for row in group)
        completed_groups=[]
        selected=[]
        for m,n in groups:
            label=f"cifar/{n}/{m}"
            rows=screens[m,n]
            base_done=all(r["status"] in SCIENTIFIC for r in rows)
            if base_done:
                ranked=sorted((r for r in rows if r["status"]=="completed"),
                              key=lambda r:(-self.accuracy(r),r["run"]["weight"]))
                if ranked and ranked[0]["run"]["weight"] in (grid[0],grid[-1]):
                    side=int(ranked[0]["run"]["weight"]==grid[-1])
                    rows=rows+[self.add("cifar",m,n,PROTOCOL["cifar"]["boundary_weights"][side],0,"2-extension")]
            ready=all_screen and all(r["status"] in SCIENTIFIC for r in rows)
            if not ready:
                self.reserve("cifar",m,n,"2-confirm",[1,2],4,"seed-0 screens and any boundary extension")
                if m in CANDIDATES:
                    self.reserve("cifar",m,n,3,[0,1,2],3,"validation selection or documented failure of all configurations")
                continue
            ranking=sorted((r for r in rows if r["status"]=="completed"),key=lambda r:(-self.accuracy(r),r["run"]["weight"]))
            confirmed=[]
            for r in ranking[:2]:
                w=r["run"]["weight"]
                confirmed.append([r]+[self.add("cifar",m,n,w,s,"2-confirm") for s in (1,2)])
            if any(r["status"] not in SCIENTIFIC for group in confirmed for r in group):
                if m in CANDIDATES:
                    self.reserve("cifar",m,n,3,[0,1,2],3,"three-seed confirmation")
                continue
            completed_groups.append(label)
            valid=[group for group in confirmed if all(r["status"]=="completed" for r in group)]
            winner=min(valid,key=lambda g:(-sum(self.accuracy(r) for r in g)/3,g[0]["run"]["weight"])) if valid else []
            selected.extend(winner)
            self.selections[label]={"weight":winner[0]["run"]["weight"] if winner else None,
                                    "screened_weights":[r["run"]["weight"] for r in rows],
                                    "shortlist":[g[0]["run"]["weight"] for g in confirmed],
                                    "reason":"highest three-seed mean validation backbone accuracy" if winner else "no eligible three-seed configuration"}
            if m in CANDIDATES:
                for s in range(3):
                    self.add("cifar",m,n,1.,s,3,only=True)
        if len(completed_groups)==len(groups) and all(r["status"] in SCIENTIFIC for r in controls):
            eligible=[r for r in controls if r["status"] in FINAL]+selected
            self.test_lock={"selections":{k:v for k,v in self.selections.items() if k.startswith("cifar/")},
                            "fixed_controls":[r["key"] for r in controls],"official_runs":sorted(r["key"] for r in eligible)}
            for r in eligible:
                c=r["run"]
                self.add("cifar",c["method"],c["norm"],c["weight"],c["seed"],"official",official=True)
        else:
            self.reserve("cifar","selected","both","official",[0,1,2],33,"global CIFAR validation-selection lock")

    def imagenette(self):
        def add(m,w,seed=0,stage=4,only=False):
            return self.add("imagenette",m,"raw",w,seed,stage,only=only)
        controls=[add("align",0.),add("sigreg",.02),add("epi",.1),add("epi",.2)]
        candidates=[]
        for m in CANDIDATES:
            rows=[add(m,w) for w in PROTOCOL["imagenette"]["weights"]]
            if not all(r["status"] in SCIENTIFIC for r in rows):
                # Lambda disappears from -S/S0. Once all five trials resolve the
                # same auxiliary settings, every possible selection has this arm.
                calibrations=[read_json(Run(**r["run"]).folder/"calibration.json",{}) for r in rows]
                valid=[c for c in calibrations if c.get("score_attempts") and c["score_attempts"][-1]["valid"]]
                if len(valid)==len(rows) and len({(c["inner_lr"],c["S0"]) for c in valid})==1:
                    ablation=add(m,1.,stage="4-only",only=True)
                    ablation["dispatch_basis"]="identical fixed auxiliary settings and S0 for every possible selected lambda"
                else:
                    self.reserve("imagenette",m,"raw","4-only",[0],1,"selected or uniquely determined auxiliary configuration")
                continue
            ranked=sorted((r for r in rows if r["status"]=="completed"),key=lambda r:(-self.accuracy(r),r["run"]["weight"]))
            best=ranked[0] if ranked else None
            self.selections["imagenette/raw/"+m]={"weight":best["run"]["weight"] if best else None,
                                                  "reason":"validation-selected" if best else "no eligible weight"}
            if best:
                candidates.append(best)
            add(m,1.,stage="4-only",only=True)
        if not all(r["status"] in SCIENTIFIC for r in controls):
            self.reserve("imagenette","competitive and reference","raw","4-confirm",[1,2],10,"seed-0 reference validation results")
            return
        refs=[r for r in controls if r["status"]=="completed" and r["run"]["method"]!="align"]
        if refs:
            ref_score=max(self.accuracy(r) for r in refs)
            extra=[r for r in candidates if self.accuracy(r)>=ref_score-PROTOCOL["imagenette"]["competitive_gap_pp"]/100]
            awaiting=[m for m in CANDIDATES if f"imagenette/raw/{m}" not in self.selections]
            if awaiting:
                possible=2*len(awaiting)+(0 if extra else 2*len({r["run"]["method"] for r in refs}))
                self.reserve("imagenette",", ".join(awaiting),"raw","4-confirm",[1,2],possible,
                             "remaining frozen validation selections and the one-percentage-point competitiveness threshold")
            if extra:
                for name in ("epi","sigreg"):
                    group=[r for r in refs if r["run"]["method"]==name]
                    if group:
                        extra.append(max(group,key=self.accuracy))
                for r in extra:
                    for s in (1,2):
                        add(r["run"]["method"],r["run"]["weight"],s,"4-confirm")

    def build(self):
        self.cifar()
        self.imagenette()
        return self

    def document(self):
        return dict(jobs=list(self.jobs.values()),contingent=self.reservations,selections=self.selections,
                    pilots=list(self.pilots.values()))
