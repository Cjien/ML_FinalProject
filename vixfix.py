"""VIX consistency fix (2026-11-18).

Up to 2026-09 the competition's global_data.csv ^VIX on Taiwan date t equals the CBOE VIX close of the last US session
before t (93-96% of rows, the same as ^GSPC).  From 2026-10 onward the website's ^VIX is mostly an intraday value of
that session (only 25-46% of rows equal the close; e.g. 2026-11-06: website 16.83, actual close 28.18), and on
2026-11-18 it was missing (-1).  The models were trained on closes, so from FIX_FROM onward ^VIX is replaced by the
Yahoo close of the last US session strictly before the Taiwan date.  The closes are cached in data_vix/vix_close.csv.

    python3 -I vixfix.py          download / refresh the cache (run each morning before predicting, after ~05:00 Taipei)
"""
import os, datetime as dt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data_vix", "vix_close.csv")
FIX_FROM = "2026-10-01"


def refresh():
    import requests
    j = requests.get("https://query1.finance.yahoo.com/v8/finance/chart/%5EVIX?period1=1756684800&period2=4102444800&interval=1d",
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=30).json()["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    et = dt.timezone(dt.timedelta(hours=-5))
    now_et = dt.datetime.now(et)
    rows = []
    for t, c in zip(j["timestamp"], q["close"]):
        d = dt.datetime.fromtimestamp(t, et)
        if c is None:
            continue
        if d.date() == now_et.date() and now_et.hour < 17:       # session still in progress: not a close yet
            continue
        rows.append((d.strftime("%Y-%m-%d"), float(c)))
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    pd.DataFrame(rows, columns=["us_date", "vix_close"]).to_csv(CACHE, index=False)
    return len(rows)


def apply(g, verbose=False):
    """g: global data indexed by Taiwan date (sorted). Returns a copy with ^VIX replaced from FIX_FROM on."""
    if not os.path.exists(CACHE):
        if verbose:
            print("WARNING: data_vix/vix_close.csv missing -> website ^VIX used as is (run: python3 -I vixfix.py)")
        return g
    Y = pd.read_csv(CACHE)
    Y["u"] = pd.to_datetime(Y.us_date)
    g = g.copy()
    sel = g.index >= FIX_FROM
    if not sel.any():
        return g
    A = pd.merge_asof(pd.DataFrame({"t": pd.to_datetime(g.index[sel])}), Y[["u", "vix_close"]].sort_values("u"),
                      left_on="t", right_on="u", allow_exact_matches=False, direction="backward")
    old = g.loc[sel, "^VIX"].values
    new = A.vix_close.values
    g.loc[sel, "^VIX"] = new
    if verbose:
        T = pd.DataFrame({"website ^VIX": old, "close used": new, "US session": A.u.dt.strftime("%Y-%m-%d").values},
                         index=g.index[sel]).tail(5)
        print("VIX fix (last 5 rows):"); print(T.round(2).to_string())
        if pd.isna(new[-1]):
            print("WARNING: no VIX close for the newest date -> refresh the cache: python3 -I vixfix.py")
    return g


if __name__ == "__main__":
    print(f"cached {refresh()} daily VIX closes -> {CACHE}")
