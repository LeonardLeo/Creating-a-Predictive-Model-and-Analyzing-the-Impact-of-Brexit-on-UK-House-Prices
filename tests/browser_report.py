"""Browser checks on the aggregate report produced by the source analysis."""
from pathlib import Path
from playwright.sync_api import sync_playwright

def main():
    out=Path("results")
    path=(out/"housing-report.html").resolve()
    with sync_playwright() as p:
        browser=p.chromium.launch()
        for width,height in [(1440,1000),(390,844),(320,740)]:
            page=browser.new_page(viewport={"width":width,"height":height})
            errors=[];external=[]
            page.on("pageerror",lambda error:errors.append(str(error)))
            page.on("request",lambda r:external.append(r.url) if r.url.startswith(("http:","https:")) else None)
            page.goto(path.as_uri())
            for name in ("Market history","Model evaluation","Data & method"):
                page.get_by_role("button",name=name,exact=True).click()
                if name=="Market history":
                    page.get_by_label("Measure",exact=True).select_option("mean")
                    assert "mean" in page.get_by_role("img").get_attribute("aria-label")
                    page.get_by_label("Measure",exact=True).select_option("median")
                    page.get_by_text("View monthly measurements").click()
                    page.get_by_label("Calendar year").select_option("2016")
                    assert page.locator("details tbody tr").count()==12
                    page.get_by_text("View monthly measurements").click()
                if name=="Model evaluation":
                    page.get_by_label("Error measure").select_option("rmse")
                    assert page.get_by_text("£936,918",exact=True).is_visible()
                    page.get_by_label("Error measure").select_option("mae")
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
                page.screenshot(path=str(out/f"{name.split()[0].lower()}-{width}.png"),full_page=True)
            assert not errors and not external,(errors,external)
            page.close()
        browser.close()
    print("Nine housing report view checks passed")

if __name__=="__main__":main()
