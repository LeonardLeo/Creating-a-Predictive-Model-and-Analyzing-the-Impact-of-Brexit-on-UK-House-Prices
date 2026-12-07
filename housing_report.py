"""Build an offline report using the complete aggregate housing analysis."""
import argparse
import json
import math
from pathlib import Path


def reconcile(audit, model, extended):
    counts = model["partitions"]
    if sum(v["n"] for v in counts.values()) != audit["valid_rows"]:
        raise ValueError("Source and model counts disagree")
    for name in ("train", "validation", "test"):
        if extended[name+"_rows"] != counts[name]["n"]:
            raise ValueError("Extended partition counts disagree")
    if sum(r["size"] for r in audit["monthly"]) != audit["valid_rows"]:
        raise ValueError("Monthly counts disagree")
    if sum(r["n"] for r in extended["composition"]["annual_cohorts"]) != audit["valid_rows"]:
        raise ValueError("Annual transaction cohorts do not reconcile")
    rows = extended["comparisons"]
    chosen = min(rows,key=lambda r:r["validation"]["mae"])
    if chosen["model"] != extended["selected_by_validation_mae"]:
        raise ValueError("Model selection is inconsistent")
    cohorts=extended["error_analysis"]["cohorts"]
    if sum(r["n"] for r in cohorts)!=counts["test"]["n"]:
        raise ValueError("Test cohorts do not reconcile")
    if not math.isclose(sum(r["share_squared_error"] for r in cohorts),1,abs_tol=1e-8):
        raise ValueError("Squared error shares do not reconcile")
    if not math.isclose(sum(r["mae"]*r["n"] for r in cohorts)/counts["test"]["n"],chosen["test"]["mae"],rel_tol=1e-8):
        raise ValueError("Cohort MAE does not reconcile")
    for r in extended["composition"]["fixed_mix"]:
        if r["coverage"]<.9 and r["relative_to_reference"] is not None:
            raise ValueError("Ineligible fixed-mix estimate")


def render(audit, model, extended):
    reconcile(audit,model,extended)
    data=json.dumps({"audit":audit,"model":model,"extended":extended},ensure_ascii=True,allow_nan=False).replace("<","\\u003c")
    return Path(__file__).with_name("housing_report.html").read_text(encoding="utf-8").replace("__DATA__",data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    base=p.parse_args().results
    a,m,x=[json.loads((base/f).read_text()) for f in ("source-audit.json","chronological-model.json","extended-analysis.json")]
    (base/"housing-report.html").write_text(render(a,m,x),encoding="utf-8")


if __name__=="__main__":
    main()
