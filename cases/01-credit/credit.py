"""Shared helpers for case 1 (underwriting policy lab).

The notebooks import this file, so the paths, the feature rules and the scorecard
are written once and used the same way in every step.
"""
import json
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
while not (ROOT / "_quarto.yml").exists():
    ROOT = ROOT.parent

# The raw Lending Club files go in data/credit/ (git-ignored). LC_DIR can point elsewhere for a test run.
LC = Path(os.environ.get("LC_DIR", ROOT / "data" / "credit"))
PQ = LC / "parquet"          # Parquet copies, made by 01-explore.qmd
OUT = LC / "out"             # model outputs shared between the notebooks
PQ.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

ACCEPTED_CSV = LC / "accepted_2007_to_2018Q4.csv.gz"
REJECTED_CSV = LC / "rejected_2007_to_2018Q4.csv.gz"


def connect():
    """DuckDB connection with views on the Parquet files that exist so far."""
    con = duckdb.connect()
    for name in ["accepted", "rejected", "model_base", "scored"]:
        f = PQ / f"{name}.parquet"
        if f.exists():
            con.sql(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM '{f.as_posix()}'")
    return con


# ---------------------------------------------------------------- outcome rule
# Final outcome of a 36-month loan, read from loan_status at the end of 2018.
BAD_STATUS = ["Charged Off", "Default", "Late (31-120 days)",
              "Does not meet the credit policy. Status:Charged Off"]
GOOD_STATUS = ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"]
# Everything else (Current, In Grace Period, Late (16-30 days)) has no final outcome and is left out.


def sql_list(xs):
    return ", ".join("'" + x.replace("'", "''") + "'" for x in xs)


def num(col):
    """Number from a column that may be text like '13.5%' or ' 36 months'."""
    return f"TRY_CAST(REGEXP_REPLACE(CAST({col} AS VARCHAR), '[^0-9.\\-]', '', 'g') AS DOUBLE)"


# Features known on the day of the application. Nothing that is recorded after the loan is issued.
FEATURES_SQL = f"""
    (fico_range_low + fico_range_high) / 2                          AS fico,
    {num('dti')}                                                    AS dti,
    {num('annual_inc')}                                             AS annual_inc,
    LN(GREATEST({num('annual_inc')}, 1000))                         AS log_income,
    loan_amnt / GREATEST({num('annual_inc')}, 1000)                 AS loan_to_income,
    loan_amnt,
    CASE WHEN emp_length IS NULL OR emp_length = 'n/a' THEN NULL
         WHEN emp_length LIKE '<%' THEN 0
         ELSE {num('emp_length')} END                               AS emp_years,
    home_ownership,
    purpose,
    verification_status,
    addr_state,
    {num('inq_last_6mths')}                                         AS inq_6m,
    {num('revol_util')}                                             AS revol_util,
    {num('delinq_2yrs')}                                            AS delinq_2y,
    {num('pub_rec')}                                                AS pub_rec,
    {num('open_acc')}                                               AS open_acc,
    {num('total_acc')}                                              AS total_acc,
    DATE_DIFF('month', STRPTIME(earliest_cr_line, '%b-%Y'), issue_date) / 12.0 AS history_years
"""

NUMERIC_FEATURES = ["fico", "dti", "log_income", "loan_to_income", "loan_amnt", "emp_years",
                    "inq_6m", "revol_util", "delinq_2y", "pub_rec", "open_acc", "total_acc",
                    "history_years"]
CATEGORICAL_FEATURES = ["home_ownership", "purpose", "verification_status", "addr_state"]


# ---------------------------------------------------------------- WoE scorecard
class Scorecard:
    """Weight-of-evidence scorecard with a logistic regression on top.

    Numeric fields are cut into quantile bins and neighbouring bins are merged until the
    bad rate moves in one direction. Categories with few loans are put together as 'Other'.
    WoE = ln(share of goods / share of bads), so a higher WoE means lower risk.
    """

    def __init__(self, n_bins=10, min_share=0.02, pdo=20, base_score=600, base_odds=50):
        self.n_bins, self.min_share = n_bins, min_share
        self.pdo, self.base_score, self.base_odds = pdo, base_score, base_odds
        self.bins, self.woe, self.iv = {}, {}, {}
        self.coef, self.intercept, self.features = {}, 0.0, []

    # -- binning
    def _bin(self, name, x):
        if name in self.cat_levels:
            lv = self.cat_levels[name]
            s = x.astype("string").fillna("Missing")
            return s.where(s.isin(lv) | (s == "Missing"), "Other (grouped)")
        edges = self.bins[name]
        b = pd.cut(x.astype(float), edges, right=True).astype("string")
        return b.fillna("Missing")

    @staticmethod
    def _woe_table(b, y):
        t = pd.DataFrame({"bin": b.values, "bad": y.values}).groupby("bin")["bad"].agg(["count", "sum"])
        t.columns = ["n", "bad"]
        t["good"] = t.n - t.bad
        g, d = t.good.sum(), t.bad.sum()
        t["woe"] = np.log(((t.good + 0.5) / g) / ((t.bad + 0.5) / d))
        t["iv"] = ((t.good + 0.5) / g - (t.bad + 0.5) / d) * t.woe
        t["bad_rate"] = t.bad / t.n
        return t

    def _monotone_edges(self, x, y):
        edges = np.unique(np.nanquantile(x, np.linspace(0, 1, self.n_bins + 1)))
        edges = np.r_[-np.inf, edges[1:-1], np.inf]
        while len(edges) > 2:
            b = pd.cut(x, edges, right=True)
            rate = y.groupby(b, observed=False).mean().values
            n = y.groupby(b, observed=False).size().values
            ok = n > 0
            if not ok.all():                      # empty bin: drop its upper edge
                i = int(np.argmin(ok))
                edges = np.delete(edges, min(i + 1, len(edges) - 2))
                continue
            d = np.sign(np.diff(rate))
            trend = np.sign(np.corrcoef(np.arange(len(rate)), rate)[0, 1]) or 1
            bad = np.where(d * trend < 0)[0]
            if len(bad) == 0:
                break
            edges = np.delete(edges, bad[0] + 1)  # merge the first pair that breaks the trend
        return edges

    def fit(self, df, y, numeric, categorical, min_iv=0.02):
        y = pd.Series(y.values, index=df.index).astype(int)
        self.cat_levels = {}
        for c in categorical:
            share = df[c].astype("string").value_counts(normalize=True)
            self.cat_levels[c] = list(share[share >= self.min_share].index)
        for c in numeric:
            x = df[c].astype(float)
            m = x.notna()
            self.bins[c] = list(self._monotone_edges(x[m], y[m]))
        for c in numeric + categorical:
            t = self._woe_table(self._bin(c, df[c]), y)
            self.woe[c] = t.woe.to_dict()
            self.iv[c] = float(t.iv.sum())
        self.features = [c for c in numeric + categorical if self.iv[c] >= min_iv]
        self._fit_logit(df, y)
        return self

    def _fit_logit(self, df, y):
        import statsmodels.api as sm
        while True:
            X = sm.add_constant(self.transform(df)[self.features])
            res = sm.Logit(y.values, X).fit(disp=0)
            p = res.params.drop("const")
            wrong = p[p > 0]                      # WoE is ln(good/bad): every sign should be negative
            if len(wrong) == 0:
                break
            self.features.remove(wrong.idxmax())
        self.result = res
        self.intercept = float(res.params["const"])
        self.coef = {k: float(v) for k, v in p.items()}

    def transform(self, df):
        out = pd.DataFrame(index=df.index)
        for c in self.woe:
            w = self.woe[c]
            out[c] = self._bin(c, df[c]).map(w).astype(float).fillna(0.0)   # unseen bin -> neutral
        return out

    def predict_pd(self, df):
        W = self.transform(df)
        z = self.intercept + sum(self.coef[c] * W[c] for c in self.features)
        return 1 / (1 + np.exp(-z))

    def score(self, pd_):
        factor = self.pdo / np.log(2)
        offset = self.base_score - factor * np.log(self.base_odds)
        return offset + factor * np.log((1 - pd_) / pd_)

    def table(self):
        rows = []
        for c in self.features:
            for b, w in self.woe[c].items():
                rows.append({"feature": c, "bin": b, "woe": w, "coef": self.coef[c]})
        t = pd.DataFrame(rows)
        lower = t.bin.str.extract(r"^\(([^,]+),")[0]          # numeric bins in their natural order
        t["_k"] = pd.to_numeric(lower.replace("-inf", "-1e300"), errors="coerce")
        t = t.sort_values(["feature", "_k", "bin"], key=None).drop(columns="_k")
        t["feature"] = pd.Categorical(t.feature, self.features, ordered=True)
        t = t.sort_values("feature", kind="stable").reset_index(drop=True)
        factor = self.pdo / np.log(2)
        t["points"] = -factor * t.coef * t.woe        # points added to the score; more points = lower risk
        return t

    def iv_table(self):
        s = pd.Series(self.iv, name="iv").sort_values(ascending=False).to_frame()
        s["in_model"] = s.index.isin(self.features)
        return s

    # -- save and load, so later notebooks use the same model
    def save(self, path):
        json.dump({k: getattr(self, k) for k in
                   ["n_bins", "min_share", "pdo", "base_score", "base_odds", "bins", "woe", "iv",
                    "coef", "intercept", "features", "cat_levels"]},
                  open(path, "w"), indent=1, default=float)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        s = cls()
        for k, v in d.items():
            setattr(s, k, v)
        s.bins = {k: [float(e) for e in v] for k, v in s.bins.items()}
        return s


# ---------------------------------------------------------------- model checks
def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p)


def ks(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def calibration(y, p, groups=10):
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["decile"] = pd.qcut(d.p.rank(method="first"), groups, labels=range(1, groups + 1))
    t = d.groupby("decile", observed=True).agg(loans=("y", "size"), predicted_pd=("p", "mean"),
                                               observed_rate=("y", "mean"))
    return t


# ---------------------------------------------------------------- loan maths
def schedule(amount, rate_yearly, term=36):
    """Balance at the start of each month (n x term) and the monthly instalment of an annuity loan."""
    r = np.asarray(rate_yearly, float)[:, None] / 12
    a = np.asarray(amount, float)[:, None]
    t = np.arange(term)[None, :]
    inst = a * r / (1 - (1 + r) ** -term)
    bal = a * (1 + r) ** t - inst * ((1 + r) ** t - 1) / r
    return np.clip(bal, 0, None), inst[:, 0]


def loan_economics(d, lgd, funding, w, prepay, service):
    """Profit parts per loan (USD) if it is repaid (good) and if it defaults (bad).

    d needs funded_amnt and int_rate. w[m] = probability that a default happens in month m (m = 0..36).
    A default in month m means m - 3 payments were made (90 days past due).
    prepay describes early repayment of the loans that do not default. Either a number that scales interest,
    funding and servicing, or (better) u[T] = probability that a repaid loan is paid off after T payments
    (T = 0..36, observed in step 2). Then interest and costs run only while the loan is alive.
    """
    bal, inst = schedule(d.funded_amnt, d.int_rate)
    r = np.asarray(d.int_rate, float)[:, None] / 12
    n = len(bal)
    cum_int = np.c_[np.zeros(n), np.cumsum(bal * r, axis=1)]     # interest after k payments, k = 0..36
    cum_bal = np.c_[np.zeros(n), np.cumsum(bal, axis=1)]         # sum of balances over the first k months
    bal_k = np.c_[bal, np.zeros(n)]                              # balance after k payments
    m = np.arange(37)
    k = np.clip(m - 3, 0, 36)
    if np.ndim(prepay) == 1:
        u = np.asarray(prepay, float)
        good = pd.DataFrame({
            "interest": cum_int @ u,
            "funding": funding / 12 * (cum_bal @ u),
            "service": service / 12 * (cum_bal @ u),
        })
    else:
        good = pd.DataFrame({
            "interest": (inst * 36 - np.asarray(d.funded_amnt, float)) * prepay,
            "funding": funding / 12 * bal.sum(axis=1) * prepay,
            "service": service / 12 * bal.sum(axis=1) * prepay,
        })
    bad = pd.DataFrame({
        "interest": cum_int[:, k] @ w,
        "funding": funding / 12 * (cum_bal[:, m] @ w),
        "service": service / 12 * (cum_bal[:, m] @ w),
        "ead": bal_k[:, k] @ w,
    })
    bad["loss"] = lgd * bad.ead
    good["margin"] = good.interest - good.funding - good.service
    bad["margin"] = bad.interest - bad.funding - bad.service - bad.loss
    return good, bad


def expected_profit(d, p, lgd, funding, w, prepay, opex_fixed, service):
    good, bad = loan_economics(d, lgd, funding, w, prepay, service)
    p = np.asarray(p, float)
    return (1 - p) * good.margin.values + p * bad.margin.values - opex_fixed


def timing_weights(path, month_col="default_month", count_col="defaults"):
    t = pd.read_csv(path)
    w = np.zeros(37)
    w[t[month_col].values] = t[count_col].values
    return w / w.sum()


def vasicek(pd_, rho, q):
    """Conditional PD in a bad state of the economy (the q quantile of the common factor)."""
    pd_ = np.clip(np.asarray(pd_, float), 1e-6, 1 - 1e-6)
    return norm.cdf((norm.ppf(pd_) + np.sqrt(rho) * norm.ppf(q)) / np.sqrt(1 - rho))


def basel_retail_rho(pd_):
    """Basel II asset correlation for 'other retail' exposures: 3% for risky, 16% for safe loans."""
    w = (1 - np.exp(-35 * np.asarray(pd_, float))) / (1 - np.exp(-35))
    return 0.03 * w + 0.16 * (1 - w)
