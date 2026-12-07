import pandas as pd
import pytest
from zipfile import ZipFile
from housing_audit import load_archive,parse_dates,period_labels,audit

def test_event_boundaries_and_chronological_months():
    frame=pd.DataFrame({"TDate":["2016-06-22","2016-06-23","2020-01-30","2020-01-31","2021-01-01","2021-10-01","2021-02-01"],"Price":[100,200,300,400,500,600,700]})
    labels=period_labels(parse_dates(frame.TDate)).tolist()
    assert labels[:5]==["Pre-referendum","Referendum to withdrawal","Referendum to withdrawal","Transition period","Post-transition"]
    result=audit(frame)
    assert [x["month"] for x in result["monthly"]]==sorted(x["month"] for x in result["monthly"])
    assert sum(x["size"] for x in result["monthly"])==len(frame)

def test_invalid_dates_prices_and_duplicates():
    frame=pd.DataFrame({"TDate":["01/02/2020","2020-01-01","2020-02-01","2020-03-01"],"Price":[1,-2,3,float("inf")],"TID":["x","x","y",None]})
    r=audit(frame)
    assert r["valid_rows"]==1
    assert r["invalid_or_unsupported_date"]==1
    assert r["invalid_price"]==2
    assert r["transaction_id_duplicate_rows"]==2

def test_archive_member_is_unambiguous(tmp_path):
    p=tmp_path/"data.zip"
    with ZipFile(p,"w") as z:z.writestr("Datasets/UK_Housing_Data.csv","TDate,Price\n2020-01-01,100\n")
    assert len(load_archive(p))==1
    with ZipFile(p,"a") as z:z.writestr("other/UK_Housing_Data.csv","TDate,Price\n2020-01-01,100\n")
    with pytest.raises(ValueError,match="exactly one"):load_archive(p)
