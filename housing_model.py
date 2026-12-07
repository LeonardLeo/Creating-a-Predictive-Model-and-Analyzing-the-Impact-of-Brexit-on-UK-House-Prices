"""Chronological price estimation from the supplied transaction archive."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from housing_audit import load_archive,parse_dates

CATEGORICAL=["County","District","PType","Old/New","Duration","PPD_Type","outward"]
NUMERIC=["year_offset","month_sin","month_cos"]

def prepare(frame):
    required={"TDate","Price","TID","PostCode",*CATEGORICAL[:-1]}
    if not required<=set(frame):
        raise ValueError("Required transaction fields missing")
    if frame.TID.isna().any() or frame.TID.duplicated().any():
        raise ValueError("Transaction identifiers must be unique and present")
    dates=parse_dates(frame.TDate)
    prices=pd.to_numeric(frame.Price,errors="coerce")
    mask=dates.notna()&prices.notna()&np.isfinite(prices)&(prices>0)
    x=frame.loc[mask,CATEGORICAL[:-1]].copy()
    x["outward"]=frame.loc[mask,"PostCode"].astype("string").str.strip().str.upper().str.extract(r"^([A-Z]{1,2}\d[A-Z\d]?)\s+\d[A-Z]{2}$",expand=False)
    for col in CATEGORICAL:
        x[col]=x[col].astype("string").fillna("(missing)").astype(str)
    date=dates[mask]
    x["year_offset"]=(date-pd.Timestamp("2010-01-01")).dt.days/365.25
    x["month_sin"]=np.sin(2*np.pi*(date.dt.month-1)/12)
    x["month_cos"]=np.cos(2*np.pi*(date.dt.month-1)/12)
    x["date"]=date
    x["price"]=prices[mask].astype(float)
    return x.reset_index(drop=True)

def split(frame):
    date=frame.date
    train=frame.loc[date<pd.Timestamp("2021-01-01")]
    val=frame.loc[(date>=pd.Timestamp("2021-01-01"))&(date<pd.Timestamp("2022-01-01"))]
    test=frame.loc[date>=pd.Timestamp("2022-01-01")]
    if min(map(len,(train,val,test)))<1:
        raise ValueError("Expected nonempty pre-2021, 2021 and 2022+ partitions")
    return train,val,test

def regional_median(train,test):
    """Fall back from district/property type to county/property type to global."""
    regional=train.groupby(["District","PType"]).price.agg(["median","size"])
    regional=regional.loc[regional["size"]>=20,"median"]
    county=train.groupby(["County","PType"]).price.agg(["median","size"])
    county=county.loc[county["size"]>=20,"median"]
    r=regional.reindex(pd.MultiIndex.from_frame(test[["District","PType"]])).to_numpy()
    c=county.reindex(pd.MultiIndex.from_frame(test[["County","PType"]])).to_numpy()
    return np.where(np.isfinite(r),r,np.where(np.isfinite(c),c,train.price.median()))

def model(alpha):
    pre=ColumnTransformer([("categorical",OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=20),CATEGORICAL),
                           ("numeric",StandardScaler(),NUMERIC)],sparse_threshold=1.0)
    return make_pipeline(pre,Ridge(alpha=alpha,solver="lsqr",tol=1e-5))

def metrics(y,p):
    return {"n":len(y),"mae":float(mean_absolute_error(y,p)),"rmse":float(np.sqrt(mean_squared_error(y,p))),
            "r2":float(r2_score(y,p)) if len(y)>1 and np.ptp(y)>0 else None,
            "median_absolute_error":float(np.median(np.abs(np.asarray(y)-p))),
            "mean_signed_error":float(np.mean(p-np.asarray(y)))}

def evaluate(frame):
    x=prepare(frame);train,val,test=split(x)
    result={"partitions":{k:{"n":len(v),"first":str(v.date.min().date()),"last":str(v.date.max().date())} for k,v in zip(("train","validation","test"),(train,val,test))},
            "source_rows":len(frame),"analysed_rows":len(x),"validation_candidates":[],"test_models":[]}
    prior=np.full(len(test),train.price.median())
    regional=regional_median(train,test)
    for name,p in [("global_median",prior),("district_property_median",regional)]:
        result["test_models"].append({"model":name,**metrics(test.price,p)})
    features=CATEGORICAL+NUMERIC
    target=np.log(train.price.to_numpy())
    best=None
    # Fit exclusively on training years; validation selects regularisation.
    for alpha in (1.,10.,100.):
        pipe=model(alpha)
        pipe.fit(train[features],target)
        p=np.exp(np.clip(pipe.predict(val[features]),0,30))
        m=metrics(val.price,p)
        result["validation_candidates"].append({"alpha":alpha,**m})
        if best is None or m["mae"]<best[0]:
            best=(m["mae"],alpha,pipe)
    p=np.exp(np.clip(best[2].predict(test[features]),0,30))
    result["selected_alpha"]=best[1]
    result["test_models"].append({"model":"log_ridge",**metrics(test.price,p)})
    result["test_years"]=[]
    for year in sorted(test.date.dt.year.unique()):
        mask=test.date.dt.year.to_numpy()==year
        result["test_years"].append({"year":int(year),**metrics(test.price.to_numpy()[mask],p[mask])})
    result["unseen_categories"]={col:float((~test[col].isin(train[col].unique())).mean()) for col in CATEGORICAL}
    result["limitations"]=["Transaction-date and property characteristics are assumed known at estimation time. This is a chronological price-estimation experiment, not a forecast of the housing market.",
      "The log-price model is evaluated after exponentiation without claiming conditional-mean unbiasedness.",
      "The 2023 partition ends in April. No causal effect of Brexit is inferred.",
      "No individual addresses, transaction identifiers or predictions are exported."]
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=Path("Datasets.zip"));p.add_argument("--output",type=Path,default=Path("results/chronological-model.json"))
    args=p.parse_args();r=evaluate(load_archive(args.archive))
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(r,allow_nan=False))
if __name__=="__main__":main()
