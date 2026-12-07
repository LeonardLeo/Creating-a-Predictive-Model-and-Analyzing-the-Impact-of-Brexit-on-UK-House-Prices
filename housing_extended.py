"""Transaction mix, chronological model comparison and error concentration."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import make_pipeline
from housing_audit import load_archive
from housing_model import prepare,split,model,metrics,CATEGORICAL,NUMERIC,regional_median

FEATURES=CATEGORICAL+NUMERIC
STANDARD_TYPES={"D","S","T","F"}


def standard_mask(frame):
    return (frame.PPD_Type=="A") & frame.PType.isin(STANDARD_TYPES)


def describe_prices(values):
    p=np.asarray(values,dtype=float)
    if not len(p):
        return {"n":0}
    q=np.quantile(p,[.01,.25,.5,.75,.95,.99])
    k=max(1,int(np.ceil(len(p)*.01)))
    return {"n":len(p),"mean":float(p.mean()),"p01":float(q[0]),"p25":float(q[1]),
            "median":float(q[2]),"p75":float(q[3]),"p95":float(q[4]),"p99":float(q[5]),
            "max":float(p.max()),"top_1pct_value_share":float(np.partition(p,len(p)-k)[-k:].sum()/p.sum())}


def composition(frame):
    x=frame.copy()
    x["year"]=x.date.dt.year
    x["cohort"]=np.where(standard_mask(x),"standard_residential","other_or_additional")
    categories=[]
    for (cat,typ),g in x.groupby(["PPD_Type","PType"],dropna=False):
        if len(g)>=20:
            categories.append({"category":str(cat),"type":str(typ),**describe_prices(g.price)})
    yearly=[]
    for (year,cohort),g in x.groupby(["year","cohort"]):
        yearly.append({"year":int(year),"cohort":cohort,**describe_prices(g.price)})
    # Fixed reference weights for cells with sufficient historical support.
    # Retain only years with at least 90% coverage of those weights.
    standard=x.loc[standard_mask(x)].copy()
    keys=["County","PType"]
    ref=standard.loc[standard.year.between(2010,2015)].groupby(keys).price.agg(["size","mean"])
    ref=ref.loc[ref["size"]>=20]
    weights=ref["size"]/ref["size"].sum()
    adjusted=[]
    for year,g in standard.groupby("year"):
        cells=g.groupby(keys).price.agg(["size","mean"])
        eligible=cells.loc[cells["size"]>=20,"mean"].reindex(weights.index)
        present=eligible.notna()
        coverage=float(weights[present].sum())
        # Compare the same cells in the current year and reference period.
        current=float((eligible[present]*weights[present]).sum()/coverage) if coverage else None
        reference=float((ref.loc[present,"mean"]*weights[present]).sum()/coverage) if coverage else None
        adjusted.append({"year":int(year),"n":len(g),"coverage":coverage,
                         "weighted_price":current if coverage>=.9 else None,
                         "relative_to_reference":current/reference if coverage>=.9 and reference else None})
    return {"categories":categories,"annual_cohorts":yearly,"fixed_mix":adjusted,
            "reference_years":[2010,2015],"reference_cells":len(ref),
            "interpretation":"Fixed county/property-type transaction weights control only these observed composition dimensions. The comparison is not a quality-adjusted index or causal Brexit estimate. 2023 is incomplete."}


def recent_baseline(train,query):
    cutoff=pd.Timestamp("2020-01-01")
    recent=train.loc[train.date>=cutoff]
    if not len(recent):
        recent=train
    # Fall back to full-training predictions when recent local support is sparse.
    pred=regional_median(train,query)
    for keys in (["County","PType"],["County","District","PType"],["outward","PType"]):
        stats=recent.groupby(keys).price.agg(["median","size"])
        med=stats.loc[stats["size"]>=20,"median"].reindex(pd.MultiIndex.from_frame(query[keys])).to_numpy()
        pred=np.where(np.isfinite(med),med,pred)
    return pred


def nonlinear_model():
    enc=ColumnTransformer([("category",OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1,max_categories=200),CATEGORICAL),
                           ("numeric","passthrough",NUMERIC)],sparse_threshold=0)
    return make_pipeline(enc,HistGradientBoostingRegressor(loss="absolute_error",
        categorical_features=[True]*len(CATEGORICAL)+[False]*len(NUMERIC),
        max_bins=255,max_iter=180,max_leaf_nodes=31,min_samples_leaf=30,
        l2_regularization=1,early_stopping=False,random_state=42))


def breakdown(test,pred):
    err=np.asarray(pred)-test.price.to_numpy()
    squared=err**2
    total=float(squared.sum())
    abs_total=float(np.abs(err).sum())
    k=max(1,int(np.ceil(len(err)*.01)))
    top=np.argpartition(np.abs(err),len(err)-k)[-k:]
    groups=[]
    for field in ("PPD_Type","PType","County"):
        for label,sub in test.groupby(field):
            idx=test.index.get_indexer(sub.index)
            if len(idx)<100:
                continue
            groups.append({"field":field,"group":str(label),**metrics(sub.price,np.asarray(pred)[idx]),
                           "share_squared_error":float(squared[idx].sum()/total) if total else 0.})
    cohort=[]
    for name,mask in [("standard_residential",standard_mask(test).to_numpy()),("other_or_additional",~standard_mask(test).to_numpy())]:
        if mask.any():
            cohort.append({"cohort":name,**metrics(test.price.to_numpy()[mask],np.asarray(pred)[mask]),
                           "share_squared_error":float(squared[mask].sum()/total) if total else 0.})
    return {"groups":groups,"cohorts":cohort,"largest_1pct_squared_error_share":float(squared[top].sum()/total) if total else 0.,
            "largest_1pct_absolute_error_share":float(np.abs(err[top]).sum()/abs_total) if abs_total else 0.,
            "top_error_count":k,"interpretation":"All observations remain in headline metrics. Error concentration is diagnostic, not permission to remove difficult cases."}


def evaluate_extended(frame,max_tree_rows=300000):
    x=prepare(frame);train,val,test=split(x)
    # Index labels remain unique across partitions. No test outcomes enter fitting or selection.
    result={"composition":composition(x),"train_rows":len(train),"validation_rows":len(val),"test_rows":len(test),"comparisons":[]}
    candidates={}
    for name,predict in [("global_median",lambda q:np.full(len(q),train.price.median())),
                         ("historical_regional_median",lambda q:regional_median(train,q)),
                         ("recent_local_median",lambda q:recent_baseline(train,q))]:
        candidates[name]=predict
    # Alpha 10 was selected by the prior validation experiment.
    ridge=model(10.)
    ridge.fit(train[FEATURES],np.log(train.price))
    candidates["log_ridge"]=lambda q:np.exp(np.clip(ridge.predict(q[FEATURES]),0,30))
    sampled=train.sample(n=min(max_tree_rows,len(train)),random_state=42)
    tree=nonlinear_model()
    tree.fit(sampled[FEATURES],np.log(sampled.price))
    candidates["log_histogram_boosting"]=lambda q:np.exp(np.clip(tree.predict(q[FEATURES]),0,30))
    result["tree_training_rows"]=len(sampled)
    predictions={}
    for name,predict in candidates.items():
        pv=predict(val);pt=predict(test)
        predictions[name]=pt
        result["comparisons"].append({"model":name,"validation":metrics(val.price,pv),"test":metrics(test.price,pt)})
    selected=min(result["comparisons"],key=lambda r:r["validation"]["mae"])["model"]
    result["selected_by_validation_mae"]=selected
    result["error_analysis"]=breakdown(test,predictions[selected])
    result["cohort_comparisons"]=[]
    for name,pt in predictions.items():
        for label,mask in [("standard_residential",standard_mask(test).to_numpy()),("other_or_additional",~standard_mask(test).to_numpy())]:
            if mask.any():
                result["cohort_comparisons"].append({"model":name,"cohort":label,**metrics(test.price.to_numpy()[mask],pt[mask])})
    result["limitations"]=["Model selection uses validation MAE; test results are descriptive comparisons, not a second selection round.",
      "Training is restricted to 2010–2020. Nonlinear training is capped at a reproducible random sample of 300,000 training transactions.",
      "Transaction categories and property attributes are assumed to be available for price estimation. Timing and archive origin are unverified.",
      "No causal effect of Brexit is estimated. No individual addresses or predictions are exported."]
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=Path("Datasets.zip"))
    p.add_argument("--output",type=Path,default=Path("results/extended-analysis.json"))
    args=p.parse_args()
    result=evaluate_extended(load_archive(args.archive))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="composition"},allow_nan=False))
    print(json.dumps({"composition":result["composition"]},allow_nan=False))

if __name__=="__main__":
    main()
