#!/usr/bin/env python3
"""Peer / sector / macro data for the NTU ML final project (free, public, reproducible).

Run with -I because it parses downloaded files:
    python3 -I data_peer/fetch_peer.py                    # download (cached) + build + checks
    python3 -I data_peer/fetch_peer.py --steps build      # rebuild outputs from raw/ only
    python3 -I data_peer/fetch_peer.py --refresh          # re-download everything
    python3 -I data_peer/fetch_peer.py --extra-dates 2026-11-13   # add a live Taiwan date

Steps
  isin   TWSE ISIN pages (Big5 HTML): strMode=2 (上市) and strMode=4 (上櫃)  -> industry.csv
  yahoo  Yahoo chart API v8, daily bars 2003-12-01..today for the US tickers in TICKERS
  build  peer_bars.csv (tidy raw bars), peer_daily.csv (aligned to Taiwan dates),
         peer_coverage.csv, sanity_checks.txt

Alignment: for Taiwan date t, <tk>_src_date is the last bar of tk whose exchange-local
date D satisfies D < t (strict). US cash sessions end 16:00 New York time = 04:00/05:00
Taipei on D+1, and CME/ICE futures / ICE dollar index settle by 17:00 New York = 05:00/06:00
Taipei on D+1, so that bar is final before 09:00 Taipei on t.
<tk>_ret_since_prev_tw = adjclose[src_date(t)] / adjclose[src_date(prev TW date)] - 1, i.e.
the return accumulated over all bars that became known since the previous Taiwan trading
day's pre-open information set (0 if no new bar, see <tk>_n_new_bars).
"""
import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
PROJ = os.path.dirname(HERE)
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) research-data-fetch"}
TW = ZoneInfo("Asia/Taipei")
YSTART = dt.date(2003, 12, 1)       # a month of warm-up before 2004-01-02
OUT_START = pd.Timestamp("2004-01-01")
PROJ_START = pd.Timestamp("2020-01-02")
MAX_AGE_H = 6                       # re-download a Yahoo file older than this

GROUPS = {
    "semis_hw": "NVDA AMD AVGO MU INTC QCOM TXN AMAT LRCX KLAC ASML TSM UMC ASX SMH SOXX",
    "it_ai": "AAPL MSFT DELL HPQ HPE SMCI ORCL META GOOGL AMZN TSLA XLK",
    "financials": "XLF KBE KRE ^TNX",
    "materials_energy_ind": "XLE XLB XLI CL=F HG=F NUE X SLX LYB DOW",
    "shipping": "ZIM MATX DAC BDRY",
    "consumer_telecom_util": "XLY XLP XLU IYZ",
    "country_fx": "EWT EWY EWJ FXI DX-Y.NYB",
}
TICKERS = [(g, t) for g, s in GROUPS.items() for t in s.split()]
LEVEL_TICKERS = {"^TNX"}   # yield level (%): also give the change in level


def log(*a):
    print(*a, flush=True)


def http_get(url, tries=4, base_wait=10, **kw):
    last = None
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=60, **kw)
            if r.status_code in (200, 404):
                return r
            last = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            last = repr(e)
        wait = base_wait * (2 ** attempt)
        log(f"  {last} for {url}; retry in {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"failed after {tries} tries: {url} ({last})")


def save(fn, content):
    tmp = fn + ".part"
    with open(tmp, "wb") as f:
        f.write(content)
    os.replace(tmp, fn)


def fresh(fn, max_age_h):
    return os.path.exists(fn) and (time.time() - os.path.getmtime(fn)) < max_age_h * 3600


def fname(tk):
    return re.sub(r"[^A-Za-z0-9.=-]", "_", tk) + ".json"


# ------------------------------------------------------------------ ISIN (industry)
ISIN_MODES = {2: "TWSE", 4: "TPEx"}


def download_isin(refresh):
    out = os.path.join(RAW, "isin")
    os.makedirs(out, exist_ok=True)
    for m in ISIN_MODES:
        fn = os.path.join(out, f"isin_mode{m}.html")
        if fresh(fn, 24) and not refresh:
            continue
        r = http_get(f"https://isin.twse.com.tw/isin/C_public.jsp?strMode={m}")
        if r.status_code != 200 or len(r.content) < 100000:
            raise RuntimeError(f"ISIN strMode={m}: unexpected response")
        save(fn, r.content)
        log(f"  ISIN strMode={m}: {len(r.content)} bytes")
        time.sleep(2)


TD = re.compile(r"<td[^>]*>(.*?)</td>", re.S | re.I)


def parse_isin():
    rows = []
    for m, market in ISIN_MODES.items():
        fn = os.path.join(RAW, "isin", f"isin_mode{m}.html")
        txt = open(fn, "rb").read().decode("cp950", errors="replace")
        upd = re.search(r"最近更新日期:(\d{4}/\d{2}/\d{2})", txt)
        section = None
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", txt, re.S | re.I):
            cells = [re.sub(r"<[^>]+>", "", c).strip() for c in TD.findall(tr)]
            if len(cells) == 1:
                section = cells[0].strip()
                continue
            if len(cells) != 7 or section not in ("股票", "創新板"):
                continue
            code_name, isin, ldate, mkt, ind, cfi, note = cells
            parts = re.split(r"[　 ]+", code_name, maxsplit=1)
            if len(parts) != 2 or not cfi.startswith("ES"):
                continue   # common stock only (CFI ES....)
            rows.append({"id": parts[0], "name": parts[1].strip(), "market": market,
                         "board": "創新板" if section == "創新板" else mkt,
                         "industry": ind, "listing_date": ldate.replace("/", "-"),
                         "isin": isin, "cfi": cfi,
                         "isin_page_updated": upd.group(1).replace("/", "-") if upd else ""})
    df = pd.DataFrame(rows).drop_duplicates("id").sort_values(["market", "id"])
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ Yahoo
def download_yahoo(refresh):
    out = os.path.join(RAW, "yahoo")
    os.makedirs(out, exist_ok=True)
    p1 = int(dt.datetime(YSTART.year, YSTART.month, YSTART.day, tzinfo=dt.timezone.utc).timestamp())
    p2 = int(dt.datetime.combine(dt.date.today() + dt.timedelta(days=2), dt.time(),
                                 dt.timezone.utc).timestamp())
    for _, tk in TICKERS:
        fn = os.path.join(out, fname(tk))
        if fresh(fn, MAX_AGE_H) and not refresh:
            continue
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(tk)}"
        r = http_get(url, params={"period1": p1, "period2": p2, "interval": "1d",
                                  "events": "div|split", "includeAdjustedClose": "true"})
        save(fn, r.content)
        log(f"  Yahoo {tk}: HTTP {r.status_code}, {len(r.content)} bytes")
        time.sleep(1.5)


def load_yahoo(tk, now_utc):
    """-> (DataFrame of finished daily bars, meta, note) or (None, None, reason)."""
    fn = os.path.join(RAW, "yahoo", fname(tk))
    if not os.path.exists(fn):
        return None, None, "not downloaded"
    with open(fn, "rb") as f:
        try:
            j = json.load(f)
        except ValueError:
            return None, None, "invalid JSON"
    ch = j.get("chart") or {}
    res = ch.get("result")
    if not res or not res[0].get("timestamp"):
        err = ch.get("error") or {}
        return None, None, f"no data ({err.get('code', '')}: {err.get('description', '')})"
    r = res[0]
    meta = r["meta"]
    tz = ZoneInfo(meta.get("exchangeTimezoneName", "America/New_York"))
    ts = r["timestamp"]
    q = r["indicators"]["quote"][0]
    adj = (r["indicators"].get("adjclose") or [{}])[0].get("adjclose") or q["close"]
    df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"],
                       "close": q["close"], "adjclose": adj, "volume": q["volume"]},
                      dtype="float64")
    df["date"] = pd.to_datetime([dt.datetime.fromtimestamp(t, tz).date() for t in ts])
    note = []
    reg = (meta.get("currentTradingPeriod") or {}).get("regular")
    live = pd.Timestamp(dt.datetime.fromtimestamp(reg["start"], tz).date()) if reg else None
    # Yahoo may leave the close of the latest finished session empty for a while
    if len(df) and pd.isna(df["close"].iloc[-1]) and live is not None and "regularMarketTime" in meta:
        qd = pd.Timestamp(dt.datetime.fromtimestamp(meta["regularMarketTime"], tz).date())
        if df["date"].iloc[-1] < live and qd == df["date"].iloc[-1]:
            i = df.index[-1]
            df.loc[i, "close"] = meta["regularMarketPrice"]
            if pd.isna(df.loc[i, "adjclose"]):
                df.loc[i, "adjclose"] = meta["regularMarketPrice"]
            note.append(f"last bar {qd.date()} close filled from regularMarketPrice")
    df = df.dropna(subset=["close", "adjclose"])
    # drop a bar whose session is still running at download time (partial bar)
    if reg and live is not None:
        fetched = os.path.getmtime(fn)
        if reg["start"] <= fetched < reg["end"]:
            n0 = len(df)
            df = df[df["date"] < live]
            if len(df) < n0:
                note.append(f"dropped in-progress bar {live.date()}")
    df = df[df["date"].dt.dayofweek < 5]
    df = df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    return df, meta, "; ".join(note)


# ------------------------------------------------------------------ calendar
def tw_calendar(extra):
    frames = []
    for p in ("data_base", "data_update"):
        fn = os.path.join(PROJ, p, "data", "market", "2330.csv")
        frames.append(pd.read_csv(fn, usecols=["date", "etl:adj_open"]))
    pj = pd.concat(frames).drop_duplicates("date", keep="last")
    pj["date"] = pd.to_datetime(pj["date"])
    proj = set(pj["date"]) | set(pd.to_datetime(extra))
    last = max(proj)
    closed = {d for d in pj.loc[pj["etl:adj_open"] < 0, "date"] if d < last}
    h = pd.read_csv(os.path.join(PROJ, "data_hist", "market_daily.csv"),
                    usecols=["date", "twii_close"])
    h["date"] = pd.to_datetime(h["date"])
    hist = set(h.loc[h["twii_close"].notna() & (h["date"] >= OUT_START)
                     & (h["date"] < PROJ_START), "date"])
    cal = pd.DataFrame({"date": sorted(hist | proj)})
    cal["calendar_src"] = np.where(cal["date"] < PROJ_START, "twii_hist", "project")
    cal["tw_closed_day"] = cal["date"].isin(closed).astype(int)
    return cal


# ------------------------------------------------------------------ build
def build(extra, now_utc):
    cal = tw_calendar(extra)
    open_days = cal.loc[cal["tw_closed_day"] == 0, "date"].reset_index(drop=True)
    # previous Taiwan trading day (closed days are skipped as a base)
    prev = pd.Series(open_days.shift(1).values, index=open_days.values)
    cal["prev_tw_date"] = [prev.get(d, open_days[open_days < d].max() if (open_days < d).any()
                                    else pd.NaT) for d in cal["date"]]
    out = cal.copy()
    bars, cov = [], []
    cols = {}
    for grp, tk in TICKERS:
        df, meta, note = load_yahoo(tk, now_utc)
        if df is None or df.empty:
            cov.append({"ticker": tk, "group": grp, "status": "missing", "note": note})
            log(f"  {tk}: SKIPPED ({note})")
            continue
        b = df.copy()
        b.insert(0, "ticker", tk)
        bars.append(b)
        d = df["date"].values
        a = df["adjclose"].values
        c = df["close"].values
        # index of last bar strictly before t and strictly before prev_tw_date
        i_t = np.searchsorted(d, cal["date"].values, side="left") - 1
        pv = cal["prev_tw_date"].values
        i_p = np.where(pd.isna(pv), -1, np.searchsorted(d, pv, side="left") - 1)
        ok_t = i_t >= 0
        ok_p = (i_p >= 0) & ok_t
        src = np.where(ok_t, d[np.clip(i_t, 0, None)], np.datetime64("NaT"))
        at = np.where(ok_t, a[np.clip(i_t, 0, None)], np.nan)
        ap = np.where(ok_p, a[np.clip(i_p, 0, None)], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            ret = np.where((at > 0) & (ap > 0), at / ap - 1, np.nan)
        cols[f"{tk}_ret_since_prev_tw"] = ret
        if tk in LEVEL_TICKERS:
            cols[f"{tk}_chg_since_prev_tw"] = np.where(ok_p, c[np.clip(i_t, 0, None)]
                                                       - c[np.clip(i_p, 0, None)], np.nan)
        cols[f"{tk}_close_prev"] = np.where(ok_t, c[np.clip(i_t, 0, None)], np.nan)
        cols[f"{tk}_src_date"] = pd.to_datetime(src)
        cols[f"{tk}_stale_days"] = (cal["date"].values - pd.to_datetime(src).values) \
            / np.timedelta64(1, "D")
        cols[f"{tk}_n_new_bars"] = np.where(ok_p, i_t - i_p, np.nan)
        first = df["date"].min()
        nonpos = int((df["adjclose"] <= 0).sum())
        cov.append({"ticker": tk, "group": grp, "status": "ok",
                    "exchange": meta.get("exchangeName", ""),
                    "instrument": meta.get("instrumentType", ""),
                    "timezone": meta.get("exchangeTimezoneName", ""),
                    "first_bar": first.date(), "last_bar": df["date"].max().date(),
                    "n_bars": len(df), "nonpos_adjclose_bars": nonpos,
                    "tw_rows_with_ret": int(np.isfinite(ret).sum()),
                    "first_tw_date_with_ret": cal["date"][np.isfinite(ret)].min().date()
                    if np.isfinite(ret).any() else "",
                    "note": note})
    out = pd.concat([out, pd.DataFrame(cols, index=out.index)], axis=1)
    for c in out.columns:
        if c.endswith("_src_date") or c in ("date", "prev_tw_date"):
            out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
    out.to_csv(os.path.join(HERE, "peer_daily.csv"), index=False, float_format="%.8g")
    pd.concat(bars).assign(date=lambda x: x["date"].dt.strftime("%Y-%m-%d")).to_csv(
        os.path.join(HERE, "peer_bars.csv"), index=False, float_format="%.8g")
    covdf = pd.DataFrame(cov)
    covdf.to_csv(os.path.join(HERE, "peer_coverage.csv"), index=False)
    log(f"  peer_daily.csv: {len(out)} rows x {out.shape[1]} cols, "
        f"{out['date'].iloc[0]}..{out['date'].iloc[-1]}")
    return out, covdf


# ------------------------------------------------------------------ checks
def project_gaps():
    info = json.load(open(os.path.join(PROJ, "data_base", "data", "info.json")))
    g = {}
    for sid in info["Top100@Y"]:
        fr = []
        for p in ("data_base", "data_update"):
            fn = os.path.join(PROJ, p, "data", "market", f"{sid}.csv")
            if os.path.exists(fn):
                fr.append(pd.read_csv(fn, usecols=["date", "etl:adj_open", "etl:adj_close"]))
        df = pd.concat(fr).drop_duplicates("date", keep="last")
        df["date"] = pd.to_datetime(df["date"])
        df = df[(df["etl:adj_open"] > 0) & (df["etl:adj_close"] > 0)].sort_values("date")
        df = df.set_index("date")
        g[sid] = df["etl:adj_open"] / df["etl:adj_close"].shift(1) - 1
    return pd.DataFrame(g), info["Top50@Y"]


def checks(out, ind):
    lines = []
    P = lines.append
    gaps, top50 = project_gaps()
    o = out.copy()
    o["date"] = pd.to_datetime(o["date"])
    o = o.set_index("date")
    peers = ["NVDA", "SMCI", "DELL", "HPE", "AMD", "AVGO", "TSM", "SMH",
             "XLF", "KBE", "KRE", "XLK", "EWT", "^TNX", "XLE", "ZIM"]
    peers = [p for p in peers if f"{p}_ret_since_prev_tw" in o]
    groups = {"AI-server (2382 3231 6669 2376 2356)": ["2382", "3231", "6669", "2376", "2356"],
              "financial (2881 2882 2891)": ["2881", "2882", "2891"],
              "semis (2330 2303 2454 3711)": ["2330", "2303", "2454", "3711"],
              "shipping (2603 2609 2615)": ["2603", "2609", "2615"]}
    names = dict(zip(ind["id"], ind["name"] + "/" + ind["industry"]))
    P("Sanity checks: Pearson correlation of peer returns (<tk>_ret_since_prev_tw) with the")
    P("Taiwan opening gap = adj_open_t / adj_close_{t-1} - 1 (project data, 2020-01-02..last),")
    P("averaged over the stocks in each group (per-stock correlation, then mean).")
    P("")
    for k, ids in groups.items():
        ids2 = [i for i in ids if i in gaps]
        P(f"  {k}: present {ids2} -> " + ", ".join(names.get(i, "?") for i in ids2))
    P("")
    rows = []
    for pk in peers:
        r = {"peer": pk}
        x = o[f"{pk}_ret_since_prev_tw"]
        for k, ids in groups.items():
            cs = []
            for i in ids:
                if i in gaps:
                    j = pd.concat([x, gaps[i]], axis=1, join="inner").dropna()
                    j = j[j.iloc[:, 0].index.isin(o.index[o["tw_closed_day"] == 0])]
                    if len(j) > 50:
                        cs.append(j.iloc[:, 0].corr(j.iloc[:, 1]))
            r[k.split(" (")[0]] = np.mean(cs) if cs else np.nan
        rows.append(r)
    t = pd.DataFrame(rows).set_index("peer")
    P(t.round(3).to_string())
    P("")
    # partial: residual after removing the Top50 mean gap
    mg = gaps[[s for s in top50 if s in gaps]].mean(axis=1).rename("top50_gap")
    P("Same, but each stock's gap minus the Top50 mean gap (sector-relative part):")
    rows = []
    for pk in peers:
        r = {"peer": pk}
        x = o[f"{pk}_ret_since_prev_tw"]
        for k, ids in groups.items():
            cs = []
            for i in ids:
                if i in gaps:
                    j = pd.concat([x, gaps[i] - mg], axis=1, join="inner").dropna()
                    if len(j) > 50:
                        cs.append(j.iloc[:, 0].corr(j.iloc[:, 1]))
            r[k.split(" (")[0]] = np.mean(cs) if cs else np.nan
        rows.append(r)
    P(pd.DataFrame(rows).set_index("peer").round(3).to_string())
    P("")
    # EWT vs Top50 mean gap with alternative alignments
    P("EWT / NVDA / SMH vs Top50 mean opening gap, under three alignments")
    P("  strict  = bars with date < t (this file; known before 09:00 on t)")
    P("  same    = bars with date <= t (LEAK / wrong: US session of t happens after TW close)")
    P("  lag1    = shifted one more Taiwan day (stale by one day)")
    bars = pd.read_csv(os.path.join(HERE, "peer_bars.csv"), parse_dates=["date"])
    cal = o.index[o["tw_closed_day"] == 0]
    for tk in ["EWT", "NVDA", "SMH", "SMCI", "XLF"]:
        b = bars[bars.ticker == tk].set_index("date")["adjclose"].sort_index()
        d = b.index.values

        def ret_for(side):
            i = np.searchsorted(d, cal.values, side=side) - 1
            v = pd.Series(np.where(i >= 0, b.values[np.clip(i, 0, None)], np.nan), index=cal)
            return v / v.shift(1) - 1
        s = ret_for("left")
        alt = {"strict": s, "same": ret_for("right"), "lag1": s.shift(1)}
        res = []
        for k, v in alt.items():
            j = pd.concat([v, mg], axis=1, join="inner").dropna()
            res.append(f"{k} {j.iloc[:, 0].corr(j.iloc[:, 1]):+.3f} (n={len(j)})")
        P(f"  {tk:5s}: " + ", ".join(res))
    P("")
    # by-year EWT corr
    j = pd.concat([o["EWT_ret_since_prev_tw"], mg], axis=1, join="inner").dropna()
    P("EWT strict vs Top50 mean gap by year: " + ", ".join(
        f"{y}: {g.iloc[:, 0].corr(g.iloc[:, 1]):+.2f}" for y, g in j.groupby(j.index.year)))
    # pre-2020 check with ^TWII gap from data_hist
    h = pd.read_csv(os.path.join(PROJ, "data_hist", "market_daily.csv"),
                    usecols=["date", "twii_open", "twii_close"], parse_dates=["date"])
    h = h.dropna().set_index("date")
    tg = (h["twii_open"] / h["twii_close"].shift(1) - 1).rename("twii_gap")
    j = pd.concat([o["EWT_ret_since_prev_tw"], tg], axis=1, join="inner").dropna()
    j = j[j.index < PROJ_START]
    P(f"EWT strict vs ^TWII opening gap 2004-2019 (data_hist): corr {j.iloc[:, 0].corr(j.iloc[:, 1]):+.3f} (n={len(j)})")
    P("")
    # sector-spread check: US sector spread vs Taiwan sector gap spread
    P("Sector-spread check (2020+): corr(US spread, TW gap spread); TW spread = mean gap of")
    P("group A minus mean gap of group B (project data). Expected positive if alignment is right.")
    gm = {k.split(" (")[0]: gaps[[i for i in ids if i in gaps]].mean(axis=1) for k, ids in groups.items()}
    pairs = [("SMCI", "XLF", "AI-server", "financial"), ("NVDA", "XLF", "AI-server", "financial"),
             ("XLF", "SMH", "financial", "semis"), ("KBE", "SMH", "financial", "semis"),
             ("ZIM", "SMH", "shipping", "semis"), ("TSM", "DELL", "semis", "AI-server")]
    for a1, b1, a2, b2 in pairs:
        if f"{a1}_ret_since_prev_tw" not in o or f"{b1}_ret_since_prev_tw" not in o:
            continue
        us = o[f"{a1}_ret_since_prev_tw"] - o[f"{b1}_ret_since_prev_tw"]
        tw = gm[a2] - gm[b2]
        j = pd.concat([us, tw], axis=1, join="inner").dropna()
        for lab, jj in (("strict", j),):
            P(f"  {a1}-{b1} vs {a2}-{b2}: {jj.iloc[:, 0].corr(jj.iloc[:, 1]):+.3f} (n={len(jj)})"
              + "; by year " + ", ".join(f"{y}:{g.iloc[:, 0].corr(g.iloc[:, 1]):+.2f}"
                                         for y, g in jj.groupby(jj.index.year)))
    P("")
    # staleness summary
    st = [c for c in o.columns if c.endswith("_stale_days")]
    s = o.loc[o["tw_closed_day"] == 0, st]
    P("Staleness (calendar days, Taiwan open days): median of per-ticker medians "
      f"{s.median().median():.0f}; share of rows with stale_days==1 (US bar = TW previous "
      f"calendar day), median over tickers: {(s == 1).mean().median():.3f}")
    P(f"Max stale_days per ticker (top 5): {s.max().sort_values(ascending=False).head(5).to_dict()}")
    txt = "\n".join(lines)
    open(os.path.join(HERE, "sanity_checks.txt"), "w", encoding="utf-8").write(txt + "\n")
    log(txt)


def industry_check(ind):
    info = json.load(open(os.path.join(PROJ, "data_base", "data", "info.json")))
    t100, t50 = info["Top100@Y"], set(info["Top50@Y"])
    m = ind.set_index("id")
    rows = []
    for s in t100:
        if s in m.index:
            r = m.loc[s]
            rows.append({"id": s, "top50": int(s in t50), "name": r["name"], "market": r["market"],
                         "industry": r["industry"], "listing_date": r["listing_date"]})
        else:
            rows.append({"id": s, "top50": int(s in t50), "name": "", "market": "MISSING",
                         "industry": "", "listing_date": ""})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "top100_industry.csv"), index=False)
    miss = df[df.market == "MISSING"]["id"].tolist()
    log(f"  Top100 present in industry.csv: {100 - len(miss)}/100; missing {miss}")
    log(df.groupby("industry").size().sort_values(ascending=False).to_string())
    return df


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["isin", "yahoo", "build"],
                    choices=["isin", "yahoo", "build"])
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--extra-dates", nargs="*", default=[])
    a = ap.parse_args()
    now_utc = dt.datetime.now(dt.timezone.utc)
    log(f"run at {now_utc.astimezone(TW):%Y-%m-%d %H:%M} Taipei; python {sys.version.split()[0]}, "
        f"pandas {pd.__version__}, numpy {np.__version__}, requests {requests.__version__}")
    if "isin" in a.steps:
        download_isin(a.refresh)
    if "yahoo" in a.steps:
        download_yahoo(a.refresh)
    if "build" in a.steps:
        ind = parse_isin()
        ind[["id", "name", "market", "industry", "listing_date", "board", "isin", "cfi",
             "isin_page_updated"]].to_csv(os.path.join(HERE, "industry.csv"), index=False)
        log(f"  industry.csv: {len(ind)} common stocks ({ind.market.value_counts().to_dict()})")
        industry_check(ind)
        out, cov = build(a.extra_dates, now_utc)
        checks(out, ind)


if __name__ == "__main__":
    main()
