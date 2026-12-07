import copy
import pytest
from housing_report import reconcile

def sample():
    a={"valid_rows":6,"monthly":[{"size":6}]}
    m={"partitions":{"train":{"n":2},"validation":{"n":2},"test":{"n":2}}}
    x={"train_rows":2,"validation_rows":2,"test_rows":2,
       "composition":{"annual_cohorts":[{"n":6}],"fixed_mix":[{"coverage":.8,"relative_to_reference":None}]},
       "comparisons":[{"model":"A","validation":{"mae":2},"test":{"mae":3}}],
       "selected_by_validation_mae":"A",
       "error_analysis":{"cohorts":[{"n":1,"mae":2,"share_squared_error":.2},{"n":1,"mae":4,"share_squared_error":.8}]}}
    return a,m,x

def test_reconciliation():
    reconcile(*sample())

@pytest.mark.parametrize("field",["counts","cohort","selection","coverage"])
def test_invalid_report(field):
    a,m,x=sample()
    if field=="counts":a["valid_rows"]=7
    if field=="cohort":x["error_analysis"]["cohorts"][0]["share_squared_error"]=.7
    if field=="selection":x["selected_by_validation_mae"]="B"
    if field=="coverage":x["composition"]["fixed_mix"][0]["relative_to_reference"]=1
    with pytest.raises(ValueError):reconcile(a,m,x)
