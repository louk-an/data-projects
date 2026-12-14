"""Case 8, step 1: working capital lines from SEC XBRL company facts.

Working script, not part of the website.
Source: https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json
Raw JSON is cached in data/supply-chain/raw/ (not in git). Delete a file to download it again.
Years: 2017-2025. SEC XBRL for IFRS filers starts with fiscal 2017, so 2017 is the first year that is comparable for all six.
Output: cases/08-supply-chain/working_capital.csv, one row per company and fiscal year.
"""
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "supply-chain" / "raw"
OUT = Path(__file__).resolve().parent
RAW.mkdir(parents=True, exist_ok=True)

# SEC asks automated clients for a User-Agent. A generic one is enough.
UA = "research-notebook contact@example.org"

# Tag lists are tried in order. The first tag that has a value for the year is used.
companies = {
    "Ericsson":  dict(cik=717826,  gaap="ifrs-full", cur="SEK",
                      inv=["Inventories"],
                      rec=["CurrentTradeReceivables"],
                      pay=["TradeAndOtherCurrentPayablesToTradeSuppliers"],
                      rev=["Revenue", "RevenueFromContractsWithCustomers"],
                      cos=["CostOfSales"]),
    "Nokia":     dict(cik=924613,  gaap="ifrs-full", cur="EUR",
                      inv=["Inventories"],
                      rec=["TradeAndOtherCurrentReceivables"],
                      pay=["TradeAndOtherCurrentPayables"],
                      rev=["RevenueFromContractsWithCustomers", "Revenue"],
                      cos=["CostOfSales"]),
    "Philips":   dict(cik=313216,  gaap="ifrs-full", cur="EUR",
                      inv=["Inventories"],
                      rec=["CurrentTradeReceivables"],
                      pay=["TradeAndOtherCurrentPayables"],
                      rev=["Revenue"],
                      cos=["CostOfSales"]),
    "ABB":       dict(cik=1091587, gaap="us-gaap",  cur="USD",
                      inv=["InventoryNet"],
                      rec=["ReceivablesNetCurrent"],
                      pay=["AccountsPayableTradeCurrent"],
                      rev=["Revenues"],
                      cos=["CostOfRevenue"]),
    "Autoliv":   dict(cik=1034670, gaap="us-gaap",  cur="USD",
                      inv=["InventoryNet"],
                      rec=["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"],
                      pay=["AccountsPayableCurrent"],
                      rev=["RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueGoodsNet"],
                      cos=["CostOfGoodsAndServicesSold", "CostOfGoodsSold"]),
    "STMicro":   dict(cik=932787,  gaap="us-gaap",  cur="USD",
                      inv=["InventoryNet"],
                      rec=["AccountsReceivableNetCurrent"],
                      pay=["AccountsPayableTradeCurrent"],
                      rev=["RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
                      cos=["CostOfGoodsAndServicesSold"]),
}


def load(cik):
    path = RAW / f"CIK{cik:010d}.json"
    if not path.exists():
        req = urllib.request.Request(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
            headers={"User-Agent": UA})
        path.write_bytes(urllib.request.urlopen(req).read())
        time.sleep(0.5)
    return json.loads(path.read_text(encoding="utf-8"))


def annual(facts, gaap, tag, cur, flow):
    """One value per fiscal year end, as first reported in that year's own annual report.
    Years only found as comparatives (the first year) are taken from the next report."""
    try:
        rows = pd.DataFrame(facts[gaap][tag]["units"][cur])
    except KeyError:
        return pd.Series(dtype=float)
    rows = rows[rows["form"].isin(["10-K", "20-F", "10-K/A", "20-F/A"])].copy()
    rows["end"] = pd.to_datetime(rows["end"])
    if flow:  # income statement: full-year periods only
        rows["start"] = pd.to_datetime(rows["start"])
        rows = rows[(rows["end"] - rows["start"]).dt.days.between(350, 380)]
    rows["year"] = rows["end"].dt.year
    rows["own"] = rows["fy"] == rows["year"]
    rows = rows.sort_values(["year", "own", "filed"], ascending=[True, False, True])
    return rows.groupby("year")["val"].first()


lines = []
for name, c in companies.items():
    facts = load(c["cik"])["facts"]
    out = {}
    for item in ["inv", "rec", "pay", "rev", "cos"]:
        s = pd.Series(dtype=float)
        for tag in c[item]:
            s = s.combine_first(annual(facts, c["gaap"], tag, c["cur"], item in ("rev", "cos")))
        out[item] = s
    df = pd.DataFrame(out)
    df["cos"] = df["cos"].abs()
    df["company"], df["currency"], df["standard"] = name, c["cur"], c["gaap"]
    lines.append(df.rename_axis("year").reset_index())

wc = pd.concat(lines).query("2017 <= year <= 2025").dropna(subset=["inv", "rev", "cos"])
wc["dio"] = wc["inv"] / wc["cos"] * 365
wc["dso"] = wc["rec"] / wc["rev"] * 365
wc["dpo"] = wc["pay"] / wc["cos"] * 365
wc["ccc"] = wc["dio"] + wc["dso"] - wc["dpo"]
wc.to_csv(OUT / "working_capital.csv", index=False, float_format="%.2f")

pd.set_option("display.width", 200)
print(wc[["company", "year", "currency", "inv", "rev", "cos", "dio", "dso", "dpo", "ccc"]]
      .round(1).to_string(index=False))
