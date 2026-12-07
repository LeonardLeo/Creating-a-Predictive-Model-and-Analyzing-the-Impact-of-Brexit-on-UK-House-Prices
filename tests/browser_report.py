"""Validate all report sections and capture real outputs."""
import base64,json
from pathlib import Path
from playwright.sync_api import sync_playwright,expect

def emit(name,shot):
    data=base64.b64encode(shot).decode()
    for i in range(0,len(data),6000):print(f"HOUSING_SHOT_{name}_{i//6000} "+data[i:i+6000],flush=True)

def main():
    out=Path("results")
    x=json.loads((out/"extended-analysis.json").read_text())
    with sync_playwright() as p:
        b=p.chromium.launch()
        for width,height in [(1440,1000),(390,844),(320,740)]:
            page=b.new_page(viewport={"width":width,"height":height})
            errors=[];external=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("request",lambda r:external.append(r.url) if r.url.startswith(("http:","https:")) else None)
            page.goto((out/"housing-report.html").resolve().as_uri())
            for name,slug in [("Price history","history"),("Transaction mix","mix"),("Model errors","errors"),("Method","method")]:
                page.get_by_role("button",name=name,exact=True).click()
                if slug=="history":
                    page.get_by_label("Measure",exact=True).select_option("mean")
                    expect(page.get_by_role("img")).to_have_attribute("aria-label","Monthly mean series")
                    page.get_by_label("Measure",exact=True).select_option("median")
                    page.get_by_text("Monthly measurements",exact=True).click()
                    page.get_by_label("Calendar year").select_option("2016")
                    assert page.locator("details tbody tr").count()==12
                    page.get_by_text("Monthly measurements",exact=True).click()
                if slug=="mix":
                    page.get_by_label("Measure",exact=True).select_option("mean")
                    expect(page.get_by_role("img").first).to_have_attribute("aria-label","Annual cohort mean")
                    page.get_by_label("Measure",exact=True).select_option("median")
                    expect(page.get_by_text("2023 is withheld",exact=False)).to_be_visible()
                if slug=="errors":
                    page.get_by_label("Error measure").select_option("rmse")
                    expect(page.get_by_text("£936,918",exact=True)).to_be_visible()
                    page.get_by_label("Error measure").select_option("mae")
                    expect(page.get_by_text("96.6%",exact=True)).to_be_visible()
                    assert page.locator(".barrow").count()==5
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"),(width,slug)
                assert not errors and not external,(errors,external)
                if width!=320:
                    shot=page.screenshot(full_page=True,type="jpeg",quality=85)
                    key=f"{slug}_{width}"
                    (out/f"{key}.jpg").write_bytes(shot)
                    emit(key,shot)
            page.close()
        b.close()
    print("HOUSING_BROWSER_PASS: 12 view checks")

if __name__=="__main__":main()
