"""Verify each recorded training-source fingerprint against immutable Git objects."""
import csv
import hashlib
import io
import subprocess
import tarfile
from functools import lru_cache

from .common import OUT, PROTOCOL, ROOT, atomic, read_json, save_json


@lru_cache(None)
def digest(revision):
    selected=["configs/protocol.json","cifar/train.py","imagenette/train.py","imagenette/probe.py","epiplexity.py",
              "experiments/common.py","experiments/metrics.py","experiments/cifar.py","experiments/imagenette.py",
              "experiments/objectives.py"]
    archive=subprocess.check_output(["git","archive",revision,"configs","cifar/train.py","imagenette/train.py",
                                    "imagenette/probe.py","epiplexity.py","experiments","regularizers"],cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        common=files.extractfile("experiments/common.py").read()
        if b'"experiments/health.py"' in common:
            selected.append("experiments/health.py")
        selected.append("experiments/run.py")
        selected+=sorted(n for n in files.getnames() if n.startswith("regularizers/") and n.endswith(".py"))
        hashed=hashlib.sha256()
        for n in selected:
            hashed.update(n.encode()+b"\0"+files.extractfile(n).read())
    return hashed.hexdigest()


def main():
    configs=list((OUT/"runs").glob("*/config.json"))+list((OUT/"pilots").glob("*/config.json"))
    configs+=list((OUT/"failure-replays/runs").glob("*/config.json"))+list((OUT/"runs").glob("*/instrumentation-*.json"))
    rows=[]
    history=None
    for path in sorted(configs):
        cfg=read_json(path)
        recorded=cfg["code_revision"]
        wanted=cfg["code_sha256"]
        exact=recorded if digest(recorded)==wanted else None
        if exact is None:
            if history is None:
                history=subprocess.check_output(["git","rev-list","HEAD","^"+PROTOCOL["upstream"]],cwd=ROOT,text=True).splitlines()
            exact=next((rev for rev in history if digest(rev)==wanted),None)
        rows.append(dict(configuration=str(path.relative_to(OUT)),recorded_revision=recorded,training_sha256=wanted,
                         verified_source_revision=exact,recorded_revision_matches=exact==recorded))
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(ROOT/"evidence/code_provenance.csv",lambda f:f.write(buf.getvalue().encode()))
    unresolved=[r["configuration"] for r in rows if not r["verified_source_revision"]]
    save_json(ROOT/"evidence/code_audit.json",dict(configurations=len(rows),unresolved=unresolved,
              matched_recorded_revision=sum(r["recorded_revision_matches"] for r in rows),
              fingerprints=sorted({r["training_sha256"] for r in rows})))
    print("Verified training source for",len(rows)-len(unresolved),"of",len(rows),"configuration records")
    if unresolved: raise RuntimeError(unresolved)


if __name__=="__main__":
    main()
