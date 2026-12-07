import numpy as np
import pandas as pd
from housing_extended import composition,standard_mask,recent_baseline,breakdown,evaluate_extended
from housing_model import prepare,split

def sample():
    n=840
    rng=np.random.default_rng(42)
    dates=pd.date_range("2010-01-01","2023-04-25",periods=n)
    return pd.DataFrame({"TID":[str(i) for i in range(n)],"TDate":dates.strftime("%Y-%m-%d"),
        "Price":100000+np.arange(n)*1000+rng.integers(0,2000,n),"County":["A"]*n,
        "District":["B"]*n,"PType":np.where(np.arange(n)%4==0,"O","D"),"Old/New":["N"]*n,
        "Duration":["F"]*n,"PPD_Type":np.where(np.arange(n)%4==0,"B","A"),"PostCode":["AB1 2CD"]*n})

def test_composition_no_silent_exclusions():
    x=prepare(sample())
    r=composition(x)
    assert sum(row["n"] for row in r["annual_cohorts"])==len(x)
    assert standard_mask(x).sum()==630
    assert r["reference_cells"]==1
    assert all(0<=row["coverage"]<=1.000001 for row in r["fixed_mix"])

def test_baseline_ignores_query_prices():
    train,val,test=split(prepare(sample()))
    a=recent_baseline(train,test)
    altered=test.copy();altered["price"]*=100
    assert np.array_equal(a,recent_baseline(train,altered))

def test_error_concentration_and_cohort_counts():
    _,_,test=split(prepare(sample()))
    p=test.price.to_numpy().copy();p[0]+=1e7
    r=breakdown(test,p)
    assert r["largest_1pct_squared_error_share"]==1
    assert sum(x["n"] for x in r["cohorts"])==len(test)

def test_extended_end_to_end():
    r=evaluate_extended(sample(),max_tree_rows=200)
    assert len(r["comparisons"])==5
    assert r["tree_training_rows"]==200
    assert all(x["test"]["n"]==r["test_rows"] for x in r["comparisons"])
    assert r["selected_by_validation_mae"]==min(r["comparisons"],key=lambda x:x["validation"]["mae"])["model"]
