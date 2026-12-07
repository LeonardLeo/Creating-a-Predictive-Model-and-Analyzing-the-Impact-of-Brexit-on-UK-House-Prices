import numpy as np
import pandas as pd
import pytest
from housing_model import prepare,split,regional_median,evaluate

def sample():
    n=180
    return pd.DataFrame({"TID":[str(i) for i in range(n)],"TDate":pd.date_range("2019-01-01","2023-04-01",periods=n).strftime("%Y-%m-%d"),
        "Price":100000+np.arange(n)*1000,"County":["A"]*n,"District":["B"]*n,"PType":["D"]*n,"Old/New":["N"]*n,"Duration":["F"]*n,
        "PPD_Type":["A"]*n,"PostCode":["AB1 2CD"]*n})

def test_temporal_split_and_outward_code():
    x=prepare(sample());a,b,c=split(x)
    assert a.date.max()<b.date.min()<=b.date.max()<c.date.min()
    assert set(x.outward)=={"AB1"}
    assert sum(map(len,(a,b,c)))==len(x)

def test_unseen_location_fallback():
    a,b,c=split(prepare(sample()))
    c=c.copy();c["County"]="unknown";c["District"]="unknown"
    assert np.all(regional_median(a,c)==a.price.median())

def test_duplicate_rejected():
    f=sample();f.loc[1,"TID"]=f.loc[0,"TID"]
    with pytest.raises(ValueError,match="unique"):prepare(f)

def test_end_to_end_no_row_predictions():
    r=evaluate(sample())
    assert len(r["validation_candidates"])==3
    assert len(r["test_models"])==3
    assert r["test_models"][-1]["n"]==r["partitions"]["test"]["n"]
    assert "predictions" not in r
