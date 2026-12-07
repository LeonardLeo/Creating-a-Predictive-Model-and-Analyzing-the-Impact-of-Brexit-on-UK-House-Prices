"""Audit the supplied housing transaction archive without extracting address-level records."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

EVENTS=(("Referendum","2016-06-23"),("Formal EU withdrawal","2020-01-31"),("Post-transition period","2021-01-01"))
BOUNDARIES=pd.to_datetime([d for _,d in EVENTS])


def load_archive(path):
    with ZipFile(path) as z:
        matches=[x for x in z.infolist() if x.filename.rsplit("/",1)[-1]=="UK_Housing_Data.csv"]
        if len(matches)!=1:
            raise ValueError("Expected exactly one UK_Housing_Data.csv member")
        if matches[0].file_size>1_500_000_000:
            raise ValueError("Source exceeds the configured uncompressed size limit")
        with z.open(matches[0]) as stream:
            return pd.read_csv(stream,low_memory=False)


def parse_dates(series):
    text=series.astype("string").str.strip()
    # Do not silently interpret ambiguous slash-separated dates.
    iso=text.str.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[ T].*)?",na=False)
    parsed=pd.to_datetime(text.where(iso),format="ISO8601",errors="coerce")
    return parsed


def period_labels(dates):
    result=pd.Series("Pre-referendum",index=dates.index,dtype="string")
    result.loc[dates>=BOUNDARIES[0]]="Referendum to withdrawal"
    result.loc[dates>=BOUNDARIES[1]]="Transition period"
    result.loc[dates>=BOUNDARIES[2]]="Post-transition"
    result.loc[dates.isna()]=pd.NA
    return result


def audit(frame):
    if not {"TDate","Price"}<=set(frame):
        raise ValueError("Expected TDate and Price")
    dates=parse_dates(frame.TDate)
    price=pd.to_numeric(frame.Price,errors="coerce")
    valid=dates.notna() & price.notna() & np.isfinite(price) & (price>0)
    work=pd.DataFrame({"date":dates[valid],"price":price[valid]})
    if work.empty:
        raise ValueError("No valid positive-price ISO-dated observations")
    work["month"]=work.date.dt.to_period("M")
    monthly=work.groupby("month").price.agg(["size","mean","median"]).reset_index()
    monthly["month"]=monthly.month.astype(str)
    work["period"]=period_labels(work.date)
    periods=work.groupby("period").price.agg(["size","mean","median"]).reset_index()
    expected=pd.period_range(work.month.min(),work.month.max(),freq="M")
    result={"source_rows":len(frame),"columns":[{"name":str(c),"dtype":str(frame[c].dtype),"missing":int(frame[c].isna().sum())} for c in frame],
            "invalid_or_unsupported_date":int(dates.isna().sum()),"invalid_price":int((~(price.notna() & np.isfinite(price) & (price>0))).sum()),
            "valid_rows":int(valid.sum()),"first_date":work.date.min().isoformat(),"last_date":work.date.max().isoformat(),
            "transaction_id_missing":int(frame.TID.isna().sum()) if "TID" in frame else None,
            "transaction_id_duplicate_rows":int(frame.TID.dropna().duplicated(keep=False).sum()) if "TID" in frame else None,
            "monthly":monthly.to_dict("records"),"periods":periods.to_dict("records"),
            "missing_months":[str(x) for x in expected.difference(work.month.unique())],
            "events":[{"label":label,"date":date} for label,date in EVENTS],
            "scope":"Nominal transaction prices in the supplied file. Geographic coverage, selection and source licence require verification. Monthly averages and medians reflect the properties transacted; not a constant-quality price index or causal Brexit estimate."}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=Path("Datasets.zip"))
    p.add_argument("--output",type=Path,default=Path("results/source-audit.json"))
    a=p.parse_args()
    frame=load_archive(a.archive)
    result=audit(frame)
    with a.archive.open("rb") as stream:
        result["archive_sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="monthly"},allow_nan=False))

if __name__=="__main__":main()
