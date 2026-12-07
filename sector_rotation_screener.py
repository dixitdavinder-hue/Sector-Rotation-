"""
Indian Sector Rotation Screener
================================
Ranks NSE sectoral indices against Nifty 50 and flags which sectors are
OUTPERFORMING now and which are SET UP TO OUTPERFORM next.

Method (all relative to Nifty 50, weekly data):
  1. RS line            = Sector / Nifty
  2. RS-Ratio  (trend)  = 100 + z-score of RS vs its moving average  (>100 = beating Nifty)
  3. RS-Momentum        = 100 + z-score of RS-Ratio's rate of change (>100 = gaining)
  4. RRG quadrant:
        Leading   (Ratio>100, Mom>100)  -> outperforming and still gaining
        Weakening (Ratio>100, Mom<100)  -> outperforming but losing steam
        Lagging   (Ratio<100, Mom<100)  -> underperforming
        Improving (Ratio<100, Mom>100)  -> underperforming but turning up  <- early rotation candidates
  5. Extra confirmation: relative returns (1M/3M/6M), Mansfield RS, sector above its 50-day SMA,
     and the direction of the RRG tail over the last few weeks.
  6. Leading stocks: inside sectors that are outperforming / turning up, every stock is scored on
     RS vs its sector and vs Nifty, 20/50/200 EMA trend, RSI(14), MACD(12,26,9), ADX(14),
     Supertrend(10,3), volume surge, distance from 52-week high, with a suggested stop loss.
  7. Swing (2-20 days) and Positional (1-6 months) scores: weekly trend, rising 200 EMA, base /
     consolidation breakouts, pullbacks to 20 EMA, stock Mansfield RS, fresh MACD crosses,
     with entry, stop loss and 2R / 3R targets for each.

Usage:
    python -m pip install yfinance pandas numpy matplotlib
    python sector_rotation_screener.py                 # default settings
    python sector_rotation_screener.py --top 8         # 8 stocks per sector
    python sector_rotation_screener.py --all-sectors   # scan stocks of every sector
    python sector_rotation_screener.py --no-stocks     # sectors only (faster)

Outputs (in ./sector_rotation_output/):
    sector_rotation_report.html   – open in a browser: RRG chart + sector table + leading stocks
    sector_rotation.csv           – sector table
    stock_screener.csv            – every scanned stock with all technical values
    rrg_chart.png                 – Relative Rotation Graph

This is a technical screening tool, not investment advice.
"""

import argparse
import base64
import io
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

BENCHMARK = ("NIFTY 50", "^NSEI")

# Yahoo Finance tickers for NSE sector indices. Any ticker that returns no data is skipped.
SECTORS = {
    "Bank":            "^NSEBANK",
    "IT":              "^CNXIT",
    "Auto":            "^CNXAUTO",
    "Pharma":          "^CNXPHARMA",
    "FMCG":            "^CNXFMCG",
    "Metal":           "^CNXMETAL",
    "Realty":          "^CNXREALTY",
    "Energy":          "^CNXENERGY",
    "Infra":           "^CNXINFRA",
    "PSU Bank":        "^CNXPSUBANK",
    "Media":           "^CNXMEDIA",
    "PSE":             "^CNXPSE",
    "MNC":             "^CNXMNC",
    "Consumption":     "^CNXCONSUM",
    "Commodities":     "^CNXCMDT",
    "Fin Services":    "NIFTY_FIN_SERVICE.NS",
    "Pvt Bank":        "NIFTY_PVT_BANK.NS",
    "Healthcare":      "NIFTY_HEALTHCARE.NS",
    "Oil & Gas":       "NIFTY_OIL_AND_GAS.NS",
    "Consumer Durables": "NIFTY_CONSR_DURBL.NS",
    "Midcap 100":      "NIFTY_MIDCAP_100.NS",
    "Smallcap 100":    "^CNXSC",
}

# Major stocks of each sector index (NSE symbols). Index constituents change over time —
# edit these lists as you like. Symbols with no data on Yahoo are skipped automatically.
SECTOR_STOCKS = {
    "Bank": ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK",
             "BANKBARODA", "PNB", "CANBK", "FEDERALBNK", "AUBANK", "IDFCFIRSTB"],
    "Pvt Bank": ["HDFCBANK", "ICICIBANK", "KOTAKBANK", "AXISBANK", "INDUSINDBK",
                 "FEDERALBNK", "IDFCFIRSTB", "BANDHANBNK", "RBLBANK", "CUB"],
    "PSU Bank": ["SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "INDIANB",
                 "BANKINDIA", "MAHABANK", "IOB", "CENTRALBK"],
    "IT": ["TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM", "PERSISTENT",
           "COFORGE", "MPHASIS", "OFSS"],
    "Auto": ["M&M", "MARUTI", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO", "TVSMOTOR",
             "ASHOKLEY", "BOSCHLTD", "MOTHERSON", "BHARATFORG", "TIINDIA", "EXIDEIND"],
    "Pharma": ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "LUPIN", "AUROPHARMA",
               "ZYDUSLIFE", "TORNTPHARM", "ALKEM", "GLENMARK", "BIOCON", "MANKIND"],
    "Healthcare": ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "APOLLOHOSP",
                   "MAXHEALTH", "FORTIS", "LUPIN", "ZYDUSLIFE", "TORNTPHARM"],
    "FMCG": ["HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "TATACONSUM", "DABUR",
             "GODREJCP", "MARICO", "COLPAL", "VBL", "UBL", "EMAMILTD"],
    "Metal": ["TATASTEEL", "JSWSTEEL", "HINDALCO", "VEDL", "JINDALSTEL", "SAIL",
              "NMDC", "NATIONALUM", "HINDZINC", "APLAPOLLO", "COALINDIA", "JSL"],
    "Realty": ["DLF", "GODREJPROP", "LODHA", "OBEROIRLTY", "PRESTIGE", "PHOENIXLTD",
               "BRIGADE", "SOBHA", "ANANTRAJ"],
    "Energy": ["RELIANCE", "NTPC", "POWERGRID", "ONGC", "COALINDIA", "TATAPOWER",
               "ADANIGREEN", "IOC", "BPCL", "GAIL", "ADANIPOWER", "JSWENERGY"],
    "Oil & Gas": ["RELIANCE", "ONGC", "IOC", "BPCL", "GAIL", "HINDPETRO", "OIL",
                  "PETRONET", "IGL", "MGL"],
    "Infra": ["RELIANCE", "LT", "BHARTIARTL", "ULTRACEMCO", "NTPC", "POWERGRID",
              "ADANIPORTS", "GRASIM", "DLF", "SIEMENS", "INDIGO", "AMBUJACEM"],
    "PSE": ["NTPC", "POWERGRID", "ONGC", "COALINDIA", "BEL", "HAL", "IOC", "BPCL",
            "GAIL", "RECLTD", "PFC", "BHEL"],
    "Media": ["ZEEL", "SUNTV", "PVRINOX", "NETWORK18", "NAZARA", "SAREGAMA",
              "TIPSMUSIC", "DISHTV"],
    "MNC": ["MARUTI", "HINDUNILVR", "NESTLEIND", "BRITANNIA", "SIEMENS", "ABB",
            "CUMMINSIND", "BOSCHLTD", "COLPAL", "VBL", "ESCORTS", "GILLETTE"],
    "Consumption": ["HINDUNILVR", "ITC", "BHARTIARTL", "TITAN", "ASIANPAINT", "M&M",
                    "MARUTI", "TRENT", "DMART", "ETERNAL", "NESTLEIND", "INDHOTEL"],
    "Commodities": ["RELIANCE", "ULTRACEMCO", "TATASTEEL", "JSWSTEEL", "HINDALCO",
                    "ONGC", "GRASIM", "SHREECEM", "AMBUJACEM", "PIDILITIND", "UPL"],
    "Fin Services": ["HDFCBANK", "ICICIBANK", "BAJFINANCE", "BAJAJFINSV", "SBILIFE",
                     "HDFCLIFE", "SHRIRAMFIN", "CHOLAFIN", "KOTAKBANK", "AXISBANK",
                     "SBIN", "JIOFIN"],
    "Consumer Durables": ["TITAN", "HAVELLS", "DIXON", "VOLTAS", "BLUESTARCO",
                          "CROMPTON", "KAJARIACER", "AMBER", "KALYANKJIL", "WHIRLPOOL"],
}

# Sector signals whose stocks get scanned (unless --all-sectors is used)
SCAN_SIGNALS = ("OUTPERFORMING", "LIKELY", "Watch", "Re-accelerating")


# ----------------------------------------------------------------------------- data
def drop_live_bar(df):
    """Yahoo gives a half-day bar while NSE is open. Drop today's row before 15:45 IST
    so a run during market hours never treats an intraday price as the close."""
    import datetime as dt
    now = dt.datetime.utcnow() + dt.timedelta(hours=5, minutes=30)
    if len(df) and now.weekday() < 5 and (now.hour, now.minute) < (15, 45):
        last = pd.Timestamp(df.index[-1])
        last = last.tz_localize(None) if last.tzinfo else last
        if last.normalize() == pd.Timestamp(now.date()):
            return df.iloc[:-1]
    return df


def fetch_prices(period="2y"):
    import yfinance as yf

    tickers = [BENCHMARK[1]] + list(SECTORS.values())
    print(f"Downloading {len(tickers)} indices from Yahoo Finance ...")
    raw = yf.download(tickers, period=period, interval="1d",
                      auto_adjust=True, progress=False, group_by="column")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]

    name_of = {BENCHMARK[1]: BENCHMARK[0], **{v: k for k, v in SECTORS.items()}}
    close = close.rename(columns=name_of)
    close = close.dropna(axis=1, how="all").ffill()
    close = drop_live_bar(close)

    missing = [k for k in SECTORS if k not in close.columns]
    if missing:
        print(f"  Skipped (no data from Yahoo): {', '.join(missing)}")
    if BENCHMARK[0] not in close.columns:
        sys.exit("Could not download Nifty 50 (^NSEI). Check your internet connection.")
    return close


# ----------------------------------------------------------------------------- maths
def zscore(s, window):
    return (s - s.rolling(window).mean()) / s.rolling(window).std(ddof=0)


def rrg_series(sector, bench, window=10, mom_lag=1):
    """Weekly RS-Ratio and RS-Momentum (JdK-style approximation)."""
    rs = (100 * sector / bench).ewm(span=3, adjust=False).mean()
    rs_ratio = (100 + zscore(rs, window)).ewm(span=3, adjust=False).mean()
    roc = rs_ratio.diff(mom_lag)
    rs_mom = (100 + zscore(roc, window)).ewm(span=3, adjust=False).mean()
    return rs_ratio, rs_mom


def quadrant(ratio, mom):
    if ratio >= 100 and mom >= 100:
        return "Leading"
    if ratio >= 100:
        return "Weakening"
    if mom >= 100:
        return "Improving"
    return "Lagging"


def rel_return(sec, bench, days):
    if len(sec) <= days:
        return np.nan
    return ((sec.iloc[-1] / sec.iloc[-1 - days]) - (bench.iloc[-1] / bench.iloc[-1 - days])) * 100


def analyse(daily, window=10, tail=6):
    bench_d = daily[BENCHMARK[0]]
    weekly = daily.resample("W-FRI").last().dropna(how="all")
    bench_w = weekly[BENCHMARK[0]]

    rows, tails = [], {}
    for name in [c for c in daily.columns if c != BENCHMARK[0]]:
        sec_d, sec_w = daily[name].dropna(), weekly[name].dropna()
        b_w = bench_w.loc[sec_w.index]
        if len(sec_w) < window * 3:
            continue

        ratio, mom = rrg_series(sec_w, b_w, window)
        pts = pd.DataFrame({"ratio": ratio, "mom": mom}).dropna()
        if len(pts) < tail + 1:
            continue
        tails[name] = pts.tail(tail)

        r_now, m_now = pts["ratio"].iloc[-1], pts["mom"].iloc[-1]
        q_now = quadrant(r_now, m_now)
        q_prev = quadrant(pts["ratio"].iloc[-2], pts["mom"].iloc[-2])
        q_4w = quadrant(pts["ratio"].iloc[-5], pts["mom"].iloc[-5]) if len(pts) >= 5 else q_prev

        # direction of tail over last 3 weeks (degrees; 0-90 = heading towards Leading)
        dx = r_now - pts["ratio"].iloc[-4]
        dy = m_now - pts["mom"].iloc[-4]
        heading = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
        speed = float(np.hypot(dx, dy))

        b_d = bench_d.loc[sec_d.index]
        rs_d = sec_d / b_d
        mansfield = (rs_d.iloc[-1] / rs_d.rolling(250, min_periods=150).mean().iloc[-1] - 1) * 100
        rs_vs_20 = (rs_d.iloc[-1] / rs_d.rolling(20).mean().iloc[-1] - 1) * 100
        above_50dma = sec_d.iloc[-1] > sec_d.rolling(50).mean().iloc[-1]

        r1m, r3m, r6m = (rel_return(sec_d, b_d, d) for d in (21, 63, 126))

        # ---------- signal logic
        heading_up_right = 0 <= heading <= 90
        if q_now == "Leading" and (heading <= 120 or heading >= 330):
            signal = "OUTPERFORMING - strong"
        elif q_now == "Leading":
            signal = "OUTPERFORMING - momentum cooling"
        elif q_now == "Improving" and heading_up_right and rs_vs_20 > 0:
            signal = "LIKELY TO OUTPERFORM - early"
        elif q_now == "Improving":
            signal = "Watch - turning up"
        elif q_now == "Weakening" and heading_up_right:
            signal = "Re-accelerating - watch"
        elif q_now == "Weakening":
            signal = "Losing leadership - book/trim"
        else:
            signal = "UNDERPERFORMING - avoid"

        # composite score 0-100 (relative strength + momentum + confirmation)
        score = (
            30 * np.clip((r_now - 97) / 6, 0, 1)
            + 30 * np.clip((m_now - 97) / 6, 0, 1)
            + 10 * (1 if heading_up_right else 0)
            + 10 * np.clip((r1m + 5) / 10, 0, 1)
            + 10 * np.clip((r3m + 10) / 20, 0, 1)
            + 10 * (1 if above_50dma else 0)
        )

        rows.append({
            "Sector": name,
            "Quadrant": q_now,
            "Prev wk": q_prev,
            "4 wks ago": q_4w,
            "Signal": signal,
            "Score": round(score, 1),
            "RS-Ratio": round(r_now, 2),
            "RS-Mom": round(m_now, 2),
            "Heading°": round(heading),
            "Tail speed": round(speed, 2),
            "Rel 1M %": round(r1m, 2),
            "Rel 3M %": round(r3m, 2),
            "Rel 6M %": round(r6m, 2),
            "Mansfield RS": round(mansfield, 2),
            ">50DMA": "Yes" if above_50dma else "No",
            "Fresh rotation": "Yes" if q_now != q_4w else "",
        })

    table = pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)
    table.index += 1
    return table, tails, daily.index[-1]  # last actual trading day


# ----------------------------------------------------------------------------- stocks
def fetch_stocks(symbols, period="2y"):
    import yfinance as yf

    symbols = sorted(set(symbols))
    tickers = [s + ".NS" for s in symbols]
    print(f"Downloading {len(tickers)} stocks ...")
    raw = yf.download(tickers, period=period, interval="1d", auto_adjust=True,
                      progress=False, group_by="ticker", threads=True)
    out = {}
    for sym, t in zip(symbols, tickers):
        try:
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        df = df.dropna(subset=["Close"])
        df = drop_live_bar(df)
        if len(df) >= 210:
            out[sym] = df
    skipped = [s for s in symbols if s not in out]
    if skipped:
        print(f"  Skipped (no/short data): {', '.join(skipped)}")
    return out


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def atr(h, l, c, n=14):
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(h, l, c, n=14):
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=c.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=c.index)
    a = atr(h, l, c, n)
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * mdm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi, mdi


def supertrend(h, l, c, n=10, m=3):
    a = atr(h, l, c, n).values
    hl2 = ((h + l) / 2).values
    ub, lb, cv = hl2 + m * a, hl2 - m * a, c.values
    fu, fl = ub.copy(), lb.copy()
    direction = np.ones(len(cv))
    for i in range(1, len(cv)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or cv[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or cv[i - 1] < fl[i - 1]) else fl[i - 1]
        if cv[i] > fu[i - 1]:
            direction[i] = 1
        elif cv[i] < fl[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]
    line = np.where(direction == 1, fl, fu)
    return direction[-1], line[-1]


def pct(a, b):
    return (a / b - 1) * 100


def base_info(h, l, c, days):
    """Range of the last `days` sessions (excluding today) and whether today broke out of it."""
    prior_h = h.iloc[-days - 1:-1].max()
    prior_l = l.iloc[-days - 1:-1].min()
    depth = (prior_h - prior_l) / prior_h * 100
    return depth, prior_h, prior_l, c.iloc[-1] > prior_h


def swing_positional(df, c, h, l, v, sp, bp, close, e20, e50, e200, r, hist, atr_now,
                     adx_now, di_bull, st_dir, vol_ratio, from_high, rs_sec_1m, rs_nifty_3m,
                     sector_quadrant):
    """Swing (2-20 days) and positional (1-6 months) scores, setups and trade plans."""
    ema20_s, ema200_s = ema(c, 20), ema(c, 200)
    rsi_s = rsi(c)
    vol20 = v.iloc[-21:-1].mean()
    vol_today = v.iloc[-1] / vol20 if vol20 > 0 else np.nan
    up_day = c.iloc[-1] > c.iloc[-2]

    rs_nifty_1m = pct(close, c.iloc[-22]) - pct(bp.iloc[-1], bp.iloc[-22])
    rs_nifty_6m = pct(close, c.iloc[-127]) - pct(bp.iloc[-1], bp.iloc[-127]) if len(c) > 127 else np.nan
    rs_n = c / bp
    mansfield = (rs_n.iloc[-1] / rs_n.rolling(250, min_periods=150).mean().iloc[-1] - 1) * 100

    # weekly trend
    wk = c.resample("W-FRI").last().dropna()
    w10, w30 = wk.rolling(10).mean(), wk.rolling(30).mean()
    weekly_up = bool(wk.iloc[-1] > w30.iloc[-1] and w10.iloc[-1] > w30.iloc[-1]
                     and w30.iloc[-1] > w30.iloc[-5])
    ema200_rising = ema200_s.iloc[-1] > ema200_s.iloc[-21]

    # momentum timing
    macd_fresh = hist.iloc[-1] > 0 and (hist.iloc[-6:-1] <= 0).any()
    macd_up = hist.iloc[-1] > 0 and hist.iloc[-1] >= hist.iloc[-2]
    rsi_rising = r > rsi_s.iloc[-6]

    # bases
    s_depth, s_hi, s_lo, s_break = base_info(h, l, c, 15)     # ~3-week base for swing
    p_depth, p_hi, p_lo, p_break = base_info(h, l, c, 40)     # ~8-week base for positional
    vol_confirm = vol_today >= 1.5 and up_day
    swing_tight = s_depth <= 10
    pos_base = p_depth <= 18

    pullback = (close > e20 > e50 and l.iloc[-3:].min() <= ema20_s.iloc[-1] * 1.015
                and close > ema20_s.iloc[-1])
    extended = pct(close, e20) > 8 or r > 75

    # ---------------- swing
    if s_break and swing_tight and vol_confirm:
        s_setup = "Base breakout"
    elif pullback and 40 <= r <= 60:
        s_setup = "Pullback to 20 EMA"
    elif extended:
        s_setup = "Extended - wait"
    elif swing_tight and close > e50 and pct(close, s_hi) > -4:
        s_setup = "Tight base - watch"
    elif close < e50:
        s_setup = "No setup - below 50 EMA"
    else:
        s_setup = "No clear setup"

    s_score = (
        (15 if close > e20 > e50 else 8 if close > e50 else 0)
        + (15 if 50 <= r <= 65 and rsi_rising else 8 if 45 <= r <= 70 else 0)
        + (20 if s_setup in ("Base breakout", "Pullback to 20 EMA") else
           10 if s_setup == "Tight base - watch" else 0)
        + (10 if vol_confirm else 5 if vol_ratio > 1.2 else 0)
        + (10 if macd_fresh or macd_up else 0)
        + (10 if rs_sec_1m > 0 else 0)
        + (10 if rs_nifty_1m > 0 else 0)
        + (10 if st_dir == 1 else 0)
    )

    s_entry = close
    s_stop = max(l.iloc[-5:].min(), close - 2 * atr_now)
    if close - s_stop < atr_now:                      # too tight: give at least 1 ATR
        s_stop = close - atr_now
    s_risk = close - s_stop
    s_t1, s_t2 = close + 2 * s_risk, close + 3 * s_risk

    # ---------------- positional
    if p_break and pos_base and vol_ratio > 1.1:
        p_setup = "Base breakout"
    elif weekly_up and from_high > -5:
        p_setup = "Near 52W high"
    elif weekly_up and pos_base:
        p_setup = "Building base"
    elif weekly_up:
        p_setup = "Weekly uptrend"
    elif close > e200 and ema200_rising:
        p_setup = "Early trend"
    else:
        p_setup = "Avoid - no trend"

    p_score = (
        (15 if close > e200 and ema200_rising else 0)
        + (5 if e50 > e200 else 0)
        + (15 if weekly_up else 0)
        + (10 if from_high > -5 else 6 if from_high > -15 else 0)
        + (10 if mansfield > 0 else 0)
        + (5 if rs_nifty_3m > 0 else 0)
        + (5 if (rs_nifty_6m or -1) > 0 else 0)
        + (10 if sector_quadrant in ("Leading", "Improving") else 0)
        + (10 if adx_now > 25 and di_bull else 0)
        + (10 if p_setup == "Base breakout" else 5 if pos_base else 0)
        + (5 if vol_ratio > 1.2 else 0)
    )

    p_stop = max(l.iloc[-20:].min(), close * 0.88)
    if close - p_stop < close * 0.03:
        p_stop = close * 0.95
    p_risk = close - p_stop
    p_t1, p_t2 = close + 2 * p_risk, close + 3 * p_risk

    return {
        "Swing score": int(s_score),
        "Swing setup": s_setup,
        "Swing stop": round(s_stop, 2),
        "Swing T1": round(s_t1, 2),
        "Swing T2": round(s_t2, 2),
        "Swing risk %": round(s_risk / s_entry * 100, 2),
        "Positional score": int(p_score),
        "Positional setup": p_setup,
        "Positional stop": round(p_stop, 2),
        "Positional T1": round(p_t1, 2),
        "Positional T2": round(p_t2, 2),
        "Positional risk %": round(p_risk / close * 100, 2),
        "Weekly uptrend": "Yes" if weekly_up else "No",
        "200 EMA rising": "Yes" if ema200_rising else "No",
        "Mansfield RS": round(mansfield, 2),
        "RS vs Nifty 1M": round(rs_nifty_1m, 2),
        "RS vs Nifty 6M": round(rs_nifty_6m, 2) if not np.isnan(rs_nifty_6m) else None,
        "3W base depth %": round(s_depth, 1),
        "8W base depth %": round(p_depth, 1),
        "Vol today x": round(vol_today, 2),
        "MACD fresh cross": "Yes" if macd_fresh else "No",
    }


def analyse_stock(df, sec_px, bench_px, sector_quadrant=""):
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    sp = sec_px.reindex(c.index).ffill()
    bp = bench_px.reindex(c.index).ffill()
    close = c.iloc[-1]

    e20, e50, e200 = ema(c, 20).iloc[-1], ema(c, 50).iloc[-1], ema(c, 200).iloc[-1]
    if close > e20 > e50 > e200:
        trend, t_pts = "Strong uptrend", 20
    elif close > e50 > e200:
        trend, t_pts = "Uptrend", 14
    elif close > e200:
        trend, t_pts = "Above 200 EMA", 7
    else:
        trend, t_pts = "Downtrend", 0

    r = rsi(c).iloc[-1]
    macd = ema(c, 12) - ema(c, 26)
    hist = macd - ema(macd, 9)
    if hist.iloc[-1] > 0 and hist.iloc[-1] >= hist.iloc[-2]:
        macd_state, m_pts = "Bullish", 10
    elif hist.iloc[-1] > 0:
        macd_state, m_pts = "Bullish, fading", 5
    elif hist.iloc[-1] > hist.iloc[-2]:
        macd_state, m_pts = "Bearish, improving", 3
    else:
        macd_state, m_pts = "Bearish", 0

    adx_v, pdi, mdi = adx(h, l, c)
    adx_now = adx_v.iloc[-1]
    adx_bull = adx_now > 20 and pdi.iloc[-1] > mdi.iloc[-1]
    st_dir, st_line = supertrend(h, l, c)
    atr_now = atr(h, l, c).iloc[-1]

    vol_ratio = v.tail(5).mean() / v.tail(50).mean() if v.tail(50).mean() > 0 else np.nan
    high52 = h.tail(252).max()
    from_high = pct(close, high52)

    rs_sec_1m = pct(close, c.iloc[-22]) - pct(sp.iloc[-1], sp.iloc[-22])
    rs_sec_3m = pct(close, c.iloc[-64]) - pct(sp.iloc[-1], sp.iloc[-64])
    rs_nifty_3m = pct(close, c.iloc[-64]) - pct(bp.iloc[-1], bp.iloc[-64])
    rs_line = c / sp
    rs_rising = rs_line.iloc[-1] > rs_line.rolling(20).mean().iloc[-1]

    # setup tag
    if from_high > -3 and vol_ratio > 1.3 and close > e20:
        setup = "Breakout / near 52W high"
    elif r > 75:
        setup = "Overbought - wait for dip"
    elif t_pts >= 14 and 40 <= r <= 55 and abs(pct(close, e20)) < 3:
        setup = "Pullback to 20 EMA"
    elif t_pts == 20 and r >= 55 and m_pts >= 5:
        setup = "Momentum"
    elif trend == "Downtrend":
        setup = "Weak - avoid"
    else:
        setup = "Neutral"

    rsi_pts = 10 if 50 <= r <= 70 else 5 if (40 <= r < 50 or 70 < r <= 80) else 0
    score = (
        20 * np.clip((rs_sec_3m + 10) / 20, 0, 1)
        + 10 * np.clip((rs_nifty_3m + 10) / 20, 0, 1)
        + (10 if rs_rising else 0)
        + t_pts + rsi_pts + m_pts
        + (10 if adx_bull else 0)
        + (5 if st_dir == 1 else 0)
        + (5 if vol_ratio > 1.2 else 0)
    )

    stop = st_line if st_dir == 1 else close - 2 * atr_now

    swing = swing_positional(df, c, h, l, v, sp, bp, close, e20, e50, e200, r, hist, atr_now,
                             adx_now, pdi.iloc[-1] > mdi.iloc[-1], st_dir, vol_ratio, from_high,
                             rs_sec_1m, rs_nifty_3m, sector_quadrant)
    return {
        "Score": round(float(score), 1),
        "Setup": setup,
        "Close": round(close, 2),
        "1W %": round(pct(close, c.iloc[-6]), 2),
        "RS vs Sector 1M": round(rs_sec_1m, 2),
        "RS vs Sector 3M": round(rs_sec_3m, 2),
        "RS vs Nifty 3M": round(rs_nifty_3m, 2),
        "RS rising": "Yes" if rs_rising else "No",
        "Trend": trend,
        "RSI": round(r, 1),
        "MACD": macd_state,
        "ADX": round(adx_now, 1),
        "+DI>-DI": "Yes" if pdi.iloc[-1] > mdi.iloc[-1] else "No",
        "Supertrend": "Buy" if st_dir == 1 else "Sell",
        "Vol ratio": round(vol_ratio, 2),
        "From 52W high %": round(from_high, 2),
        "Stop loss": round(stop, 2),
        "Risk %": round((close - stop) / close * 100, 2),
        **swing,
    }


def analyse_stocks(daily, sector_table, stock_data, top_n=5, all_sectors=False):
    bench = daily[BENCHMARK[0]]
    target = sector_table if all_sectors else \
        sector_table[sector_table["Signal"].str.startswith(SCAN_SIGNALS)]
    rows = []
    for _, srow in target.iterrows():
        sec = srow["Sector"]
        if sec not in SECTOR_STOCKS or sec not in daily.columns:
            continue
        for sym in SECTOR_STOCKS[sec]:
            df = stock_data.get(sym)
            if df is None:
                continue
            try:
                m = analyse_stock(df, daily[sec], bench, srow["Quadrant"])
            except Exception as e:  # bad/short data for one stock shouldn't stop the run
                print(f"  {sym}: skipped ({e})")
                continue
            rows.append({"Sector": sec, "Sector signal": srow["Signal"], "Stock": sym, **m})
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    full = pd.DataFrame(rows)
    full["Sector rank"] = full.groupby("Sector")["Score"].rank(ascending=False, method="first").astype(int)
    order = {s: i for i, s in enumerate(sector_table["Sector"])}
    full = full.sort_values(["Sector", "Score"], key=lambda col: col.map(order) if col.name == "Sector" else -col)
    top = full[full["Sector rank"] <= top_n].reset_index(drop=True)
    return full.reset_index(drop=True), top


# ----------------------------------------------------------------------------- chart
QCOL = {"Leading": "#1a9850", "Weakening": "#d9a400", "Lagging": "#d73027", "Improving": "#2c7bb6"}


def rrg_chart(tails, table, as_of):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 9))
    allx = pd.concat([t["ratio"] for t in tails.values()])
    ally = pd.concat([t["mom"] for t in tails.values()])
    pad = 0.6
    xlo, xhi = min(allx.min(), 99) - pad, max(allx.max(), 101) + pad
    ylo, yhi = min(ally.min(), 99) - pad, max(ally.max(), 101) + pad

    ax.fill_between([100, xhi], 100, yhi, color=QCOL["Leading"], alpha=.08)
    ax.fill_between([100, xhi], ylo, 100, color=QCOL["Weakening"], alpha=.08)
    ax.fill_between([xlo, 100], ylo, 100, color=QCOL["Lagging"], alpha=.08)
    ax.fill_between([xlo, 100], 100, yhi, color=QCOL["Improving"], alpha=.08)
    ax.axhline(100, color="grey", lw=.8)
    ax.axvline(100, color="grey", lw=.8)
    for txt, x, y, ha, va in [("LEADING", xhi, yhi, "right", "top"), ("WEAKENING", xhi, ylo, "right", "bottom"),
                              ("LAGGING", xlo, ylo, "left", "bottom"), ("IMPROVING", xlo, yhi, "left", "top")]:
        q = txt.capitalize()
        ax.text(x, y, f" {txt} ", ha=ha, va=va, fontsize=13, weight="bold", color=QCOL[q], alpha=.6)

    qmap = table.set_index("Sector")["Quadrant"].to_dict()
    for name, t in tails.items():
        c = QCOL[qmap.get(name, "Lagging")]
        ax.plot(t["ratio"], t["mom"], "-", color=c, lw=1.4, alpha=.75)
        ax.scatter(t["ratio"].iloc[:-1], t["mom"].iloc[:-1], s=12, color=c, alpha=.5)
        ax.scatter(t["ratio"].iloc[-1], t["mom"].iloc[-1], s=70, color=c, edgecolor="black", zorder=5)
        ax.annotate(name, (t["ratio"].iloc[-1], t["mom"].iloc[-1]), xytext=(5, 4),
                    textcoords="offset points", fontsize=9, weight="bold")

    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel("RS-Ratio  (relative strength vs Nifty 50)  →")
    ax.set_ylabel("RS-Momentum  →")
    ax.set_title(f"Relative Rotation Graph – NSE sectors vs Nifty 50 (weekly, as of {as_of:%d %b %Y})",
                 fontsize=12, weight="bold")
    ax.grid(alpha=.2)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- app report
APP_NAME = "QuantDix"


def make_icons(out_dir):
    """App icon (four RRG quadrants with a rotation arrow) + web-app manifest."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc

    for size in (192, 512):
        fig = plt.figure(figsize=(1, 1), dpi=size)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="square,pad=0", color="#12161f"))
        g, s = 0.04, 0.30
        for (x, y), q in zip([(0.5 + g / 2, 0.5 + g / 2), (0.5 + g / 2, 0.5 - g / 2 - s),
                              (0.5 - g / 2 - s, 0.5 - g / 2 - s), (0.5 - g / 2 - s, 0.5 + g / 2)],
                             ["Leading", "Weakening", "Lagging", "Improving"]):
            ax.add_patch(FancyBboxPatch((x, y), s, s, boxstyle="round,pad=0,rounding_size=0.07",
                                        color=QCOL[q]))
        ax.add_patch(Arc((0.5, 0.5), 0.5, 0.5, theta1=200, theta2=110, color="white", lw=size / 40))
        ax.add_patch(FancyArrowPatch((0.36, 0.745), (0.47, 0.75), color="white",
                                     arrowstyle=f"-|>,head_length={size/600:.2f},head_width={size/900:.2f}",
                                     lw=0))
        fig.savefig(os.path.join(out_dir, f"icon-{size}.png"), dpi=size)
        plt.close(fig)

    manifest = {
        "name": "QuantDix – Sector Rotation & Signals",
        "short_name": APP_NAME,
        "start_url": ".",
        "display": "standalone",
        "background_color": "#0f1115",
        "theme_color": "#12161f",
        "icons": [{"src": "icon-192.png", "sizes": "192x192", "type": "image/png"},
                  {"src": "icon-512.png", "sizes": "512x512", "type": "image/png",
                   "purpose": "any maskable"}],
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


APP_TEMPLATE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>QuantDix</title>
<meta name="theme-color" content="#12161f">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="QuantDix">
<link rel="manifest" href="manifest.json">
<link rel="icon" href="icon-192.png">
<link rel="apple-touch-icon" href="icon-192.png">
<style>
:root{
  --bg:#f3f4f7;--card:#ffffff;--card2:#f7f8fa;--text:#141821;--muted:#6b7280;--line:#e6e8ec;
  --brand:#12161f;--accent:#2c7bb6;
  --lead:#1a9850;--weak:#d9a400;--lag:#d73027;--imp:#2c7bb6;
  --pos:#15803d;--neg:#c0392b;--shadow:0 1px 2px rgba(16,24,40,.06),0 1px 3px rgba(16,24,40,.08);
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --bg:#0f1115;--card:#181b22;--card2:#1f232c;--text:#e8eaf0;--muted:#9aa1ad;--line:#2a2f3a;
  --brand:#0b0d12;--accent:#5aa9e6;--pos:#4ade80;--neg:#f87171;--shadow:none;
  --lead:#2fbf6e;--weak:#e8b923;--lag:#ef5a4c;--imp:#4a9be0;}}
:root[data-theme="dark"]{
  --bg:#0f1115;--card:#181b22;--card2:#1f232c;--text:#e8eaf0;--muted:#9aa1ad;--line:#2a2f3a;
  --brand:#0b0d12;--accent:#5aa9e6;--pos:#4ade80;--neg:#f87171;--shadow:none;
  --lead:#2fbf6e;--weak:#e8b923;--lag:#ef5a4c;--imp:#4a9be0;}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{margin:0;background:var(--bg);color:var(--text);
  font:15px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif}
.appbar{position:sticky;top:0;z-index:10;background:var(--brand);color:#fff;
  padding:calc(12px + env(safe-area-inset-top)) 16px 12px}
.appbar .in{max-width:820px;margin:0 auto;display:flex;align-items:center;gap:12px}
.appbar img{width:34px;height:34px;border-radius:9px}
.appbar h1{font-size:18px;margin:0;font-weight:700;letter-spacing:.2px}
.appbar .d{font-size:12px;opacity:.7}
.appbar .sp{flex:1}
.iconbtn{background:rgba(255,255,255,.1);border:0;color:#fff;width:36px;height:36px;border-radius:10px;
  display:grid;place-items:center;cursor:pointer}
main{max-width:820px;margin:0 auto;padding:14px 16px calc(96px + env(safe-area-inset-bottom))}
.view{display:none}.view.on{display:block;animation:f .2s ease}
@keyframes f{from{opacity:0;transform:translateY(4px)}to{opacity:1}}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:22px 4px 10px;font-weight:700}
.card{background:var(--card);border-radius:16px;box-shadow:var(--shadow);border:1px solid var(--line);
  padding:14px;margin-bottom:10px}
.tap{cursor:pointer;transition:transform .1s}.tap:active{transform:scale(.985)}
.row{display:flex;align-items:center;gap:10px}.grow{flex:1;min-width:0}
.t{font-weight:700;font-size:16px}.s{color:var(--muted);font-size:12.5px}
.pill{font-size:11.5px;font-weight:700;padding:3px 9px;border-radius:999px;white-space:nowrap;color:#fff}
.q-Leading{background:var(--lead)}.q-Weakening{background:var(--weak);color:#1b1b1b}
.q-Lagging{background:var(--lag)}.q-Improving{background:var(--imp)}
.tag{font-size:11.5px;font-weight:600;padding:3px 8px;border-radius:8px;background:var(--card2);
  border:1px solid var(--line);white-space:nowrap;display:inline-block}
.tag.g{color:var(--pos);border-color:color-mix(in srgb,var(--pos) 40%,transparent)}
.tag.r{color:var(--neg);border-color:color-mix(in srgb,var(--neg) 40%,transparent)}
.tag.b{color:var(--accent);border-color:color-mix(in srgb,var(--accent) 40%,transparent)}
.tag.y{color:var(--weak);border-color:color-mix(in srgb,var(--weak) 45%,transparent)}
.tags{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.bar{height:6px;background:var(--card2);border-radius:9px;overflow:hidden;margin-top:10px}
.bar i{display:block;height:100%;border-radius:9px;background:var(--accent)}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:12px}
.grid.g3{grid-template-columns:repeat(3,1fr)}
.m{background:var(--card2);border-radius:10px;padding:8px 9px;min-width:0}
.m b{display:block;font-size:14.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.m span{font-size:11px;color:var(--muted);display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pos{color:var(--pos)}.neg{color:var(--neg)}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.tile{border-radius:14px;padding:12px 10px;color:#fff;cursor:pointer}
.tile b{font-size:24px;display:block;line-height:1.1}.tile span{font-size:12px;opacity:.95}
.tile.q-Weakening{color:#1b1b1b}
.mini{display:flex;align-items:center;gap:10px;padding:11px 2px;border-bottom:1px solid var(--line);cursor:pointer}
.mini:last-child{border-bottom:0}
.score{width:44px;height:44px;border-radius:50%;display:grid;place-items:center;font-weight:800;font-size:14px;
  flex:none;background:conic-gradient(var(--c) calc(var(--v)*1%),var(--card2) 0)}
.score>span{width:36px;height:36px;border-radius:50%;background:var(--card);display:grid;place-items:center}
.hero{background:linear-gradient(135deg,#12161f,#23324a);color:#fff;border:0}
.hero .s{color:#c7cede}
.filters{display:flex;gap:8px;overflow-x:auto;padding:2px 0 10px;scrollbar-width:none}
.filters::-webkit-scrollbar{display:none}
.chip{border:1px solid var(--line);background:var(--card);color:var(--text);padding:7px 12px;border-radius:999px;
  font-size:13px;font-weight:600;white-space:nowrap;cursor:pointer}
.chip.on{background:var(--text);color:var(--bg);border-color:var(--text)}
.search{display:flex;gap:8px;margin-bottom:10px}
.search input,.search select{flex:1;min-width:0;padding:11px 12px;border-radius:12px;border:1px solid var(--line);
  background:var(--card);color:var(--text);font-size:15px}
.search select{flex:0 0 40%}
.empty{text-align:center;color:var(--muted);padding:30px 10px}
.chartwrap{background:#fff;border-radius:12px;padding:4px;overflow:hidden}
.chartwrap img{width:100%;display:block}
.legend .row{padding:8px 0;border-bottom:1px solid var(--line);align-items:flex-start}
.legend .row:last-child{border:0}
.note{font-size:12px;color:var(--muted);margin:18px 4px;line-height:1.5}
nav{position:fixed;left:0;right:0;bottom:0;background:var(--card);border-top:1px solid var(--line);
  padding:6px 8px calc(6px + env(safe-area-inset-bottom));z-index:10}
nav .in{max-width:820px;margin:0 auto;display:grid;grid-template-columns:repeat(6,1fr)}
nav button{background:none;border:0;color:var(--muted);font-size:11.5px;font-weight:600;padding:6px 0;
  display:flex;flex-direction:column;align-items:center;gap:3px;cursor:pointer}
nav button svg{width:23px;height:23px}
nav button.on{color:var(--accent)}
.sl{font-size:12px;color:var(--muted);margin-top:10px}
.seg{display:grid;grid-template-columns:repeat(3,1fr);background:var(--card2);border:1px solid var(--line);
  border-radius:12px;padding:3px;margin-bottom:10px}
.seg button{border:0;background:none;color:var(--muted);font-weight:700;font-size:14px;padding:9px 0;border-radius:9px;cursor:pointer}
.seg button.on{background:var(--card);color:var(--text);box-shadow:var(--shadow)}
.hrow{display:flex;justify-content:space-between;align-items:baseline}
.gauge{margin:10px 0}.gauge .lab{display:flex;justify-content:space-between;font-size:13px;margin-bottom:4px}
.gbar{position:relative;height:10px;background:var(--card2);border-radius:9px;overflow:visible}
.gbar i{display:block;height:100%;border-radius:9px}
.gbar b{position:absolute;left:50%;top:-3px;width:2px;height:16px;background:var(--muted)}
.rschips{display:flex;flex-wrap:wrap;gap:6px}
.rschips a{background:color-mix(in srgb,var(--pos) 16%,var(--card));color:var(--text);text-decoration:none;font-size:12.5px;font-weight:600;padding:4px 8px;border-radius:6px}
.rschips a b{color:var(--muted);font-weight:600;margin-left:2px}
.rsind{display:flex;gap:10px;align-items:center;padding:7px 0;border-bottom:1px solid var(--line);cursor:pointer;font-size:13px}
.hlt{width:100%;border-collapse:collapse;font-size:13px}
.hlt th{font-size:10.5px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);font-weight:700;text-align:left;padding:4px}
.hlt td{padding:6px 4px;white-space:nowrap}.hlt .n{text-align:right}
i.hb{display:inline-block;height:14px;border-radius:2px;vertical-align:-2px}
.srow{display:flex;align-items:center;gap:8px;margin:3px 0}
.srow .sl{width:92px;flex:none;font-size:11.5px;color:var(--muted);line-height:1.2}
.srow .sq{flex:1;display:flex;gap:1px;height:20px}
.srow .sq i{flex:1;min-width:0;border-radius:1px}
.mkstrip{display:flex;height:22px;border-radius:6px;overflow:hidden}
.mkstrip i{flex:1;min-width:1px}
i.mk{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.mktab{overflow-x:auto;margin-top:6px}
.mktab table{width:100%;border-collapse:collapse;font-size:12.5px;white-space:nowrap}
.mktab th{font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);font-weight:700;text-align:left;padding:6px 4px;border-bottom:1px solid var(--line)}
.mktab td{padding:7px 4px;border-bottom:1px solid var(--line)}
.mktab .n{text-align:right;font-variant-numeric:tabular-nums}
.on-pill{font-weight:800;padding:4px 10px;border-radius:999px;font-size:12px;white-space:nowrap}
.on-pill.g{background:color-mix(in srgb,var(--pos) 18%,transparent);color:var(--pos)}
.on-pill.r{background:color-mix(in srgb,var(--neg) 18%,transparent);color:var(--neg)}
.pgrid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:10px}
.pgrid div{background:color-mix(in srgb,var(--line) 35%,transparent);border-radius:10px;padding:8px}
.pgrid span{display:block;font-size:11.5px;color:var(--muted)}.pgrid b{font-size:14px}
.pbar{height:6px;border-radius:4px;background:var(--line);margin-top:10px;position:relative;overflow:hidden}
.pbar i{position:absolute;top:0;bottom:0;border-radius:4px}
.big{font-size:26px;font-weight:800;letter-spacing:-.5px}
.inp{display:flex;gap:8px}.inp label{flex:1;font-size:12px;color:var(--muted)}
.inp input,.exit textarea{width:100%;padding:9px 10px;border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--text);font-size:15px;margin-top:4px;font-family:inherit}
.exit textarea{min-height:64px;resize:vertical}
.dim{opacity:.55}
details.rules summary{cursor:pointer;font-weight:700}
details.rules li{margin:4px 0;font-size:13.5px}
.hrow a{color:var(--accent);text-transform:none;letter-spacing:0;font-size:13px;cursor:pointer}
@media (max-width:480px){.grid{gap:6px}.m{padding:7px 6px}.m b{font-size:13.5px}.m span{font-size:10.5px}
  .tile b{font-size:20px}.tile{padding:10px 8px}.tile span{font-size:11px}}
@media (min-width:900px){body{font-size:15.5px}}
</style></head>
<body>
<header class="appbar"><div class="in">
  <img src="icon-192.png" alt="" onerror="this.style.display='none'">
  <div><h1>QuantDix</h1><div class="d" id="asof"></div></div>
  <div class="sp"></div>
  <button class="iconbtn" id="theme" aria-label="Toggle dark mode">
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
  </button>
</div></header>

<main>
  <section class="view on" id="v-home"></section>
  <section class="view" id="v-sectors"></section>
  <section class="view" id="v-stocks"></section>
  <section class="view" id="v-signals"></section>
  <section class="view" id="v-chart"></section>
  <section class="view" id="v-positions"></section>
</main>

<nav><div class="in">
  <button data-v="home" class="on"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 10.5 12 3l9 7.5V21H3z"/><path d="M9 21v-6h6v6"/></svg>Home</button>
  <button data-v="sectors"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="8" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/><rect x="13" y="13" width="8" height="8" rx="2"/></svg>Sectors</button>
  <button data-v="stocks"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/></svg>Stocks</button>
  <button data-v="signals"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M13 2 4 14h7l-1 8 9-12h-7z"/></svg>Signals</button>
  <button data-v="chart"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 3v18M3 12h18"/></svg>Chart</button>
  <button data-v="positions"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="7" width="18" height="13" rx="2"/><path d="M8 7V5a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><path d="M3 13h18"/></svg>Positions</button>
</div></nav>

<script>
const D = __DATA__;
const $ = s => document.querySelector(s);
const QC = {Leading:"var(--lead)",Weakening:"var(--weak)",Lagging:"var(--lag)",Improving:"var(--imp)"};
const fmt = (v,d=2) => v==null||isNaN(v) ? "–" : Number(v).toLocaleString("en-IN",{maximumFractionDigits:d,minimumFractionDigits:d});
const sgn = (v,d=2) => v==null||isNaN(v) ? "–" : (v>0?"+":"")+fmt(v,d);
const pc = v => v==null ? "" : v>0 ? "pos" : v<0 ? "neg" : "";
const esc = s => String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

function sigTag(sig){
  const k = sig.startsWith("OUTPERFORMING")?"g":sig.startsWith("LIKELY")?"b":sig.startsWith("UNDER")?"r":
            sig.startsWith("Losing")?"y":"b";
  const txt = sig.replace("OUTPERFORMING","Outperforming").replace("LIKELY TO OUTPERFORM","Likely to outperform")
                 .replace("UNDERPERFORMING","Underperforming");
  return `<span class="tag ${k}">${esc(txt)}</span>`;
}
function setupTag(s){
  const k = /Breakout|breakout|Momentum|Pullback|Near 52W|Weekly uptrend/.test(s)?"g":/Weak|Avoid|below 50/.test(s)?"r":
            /Overbought|Extended/.test(s)?"y":/Tight base|Building base|Early trend/.test(s)?"b":"";
  return `<span class="tag ${k}">${esc(s)}</span>`;
}
function ring(v,c="var(--accent)"){return `<div class="score" style="--v:${v};--c:${c}"><span>${Math.round(v)}</span></div>`}

/* ---------- MARKET REGIME + EXPOSURE ---------- */
function regime(){
  const S=D.strat; if(!S||!S.breadth) return null;
  const last=(S.mkt||[]).at(-1)||{}, H=S.mhead||{}, B=S.breadth;
  const ck=[
    ["20 DMA ke upar ≥ 50% stocks", B.p20>=50, `${fmt(B.p20,0)}%`],
    ["50 DMA ke upar ≥ 50% stocks", last.p50!=null?last.p50>=50:B.p50>=50, `${last.p50!=null?last.p50:fmt(B.p50,0)}%`],
    ["200 DMA ke upar ≥ 50% stocks", B.p200>=50, `${fmt(B.p200,0)}%`],
    ["Nifty apne 50 DMA ke upar", H.n50!=null?H.n50>0:null, H.n50!=null?`${sgn(H.n50,1)}%`:"–"],
    ["1M naye high > naye low", last.h1!=null?last.h1>last.l1:null, last.h1!=null?`${last.h1} / ${last.l1}`:"–"]];
  const valid=ck.filter(c=>c[1]!=null), sc=valid.filter(c=>c[1]).length, n=valid.length;
  const f=n?sc/n:0;
  const exp=f>=1?100:f>=0.75?75:f>=0.5?50:f>=0.25?25:0;
  const txt=exp===100?"Poora invested raho":exp===75?"Zyadatar invested":exp===50?"Aadha invested, sirf achhe setup":exp===25?"Kam exposure, naye trade chhote":"Cash mein raho, naye trade nahi";
  return {ck,sc,n,exp,txt};
}
function regimeCard(){
  const R=regime(); if(!R) return "";
  const col=R.exp>=75?"var(--lead)":R.exp>=50?"var(--weak)":"var(--lag)";
  return `<div class="card" style="border-left:5px solid ${col}">
    <div class="row"><div class="grow"><div class="s">Market regime · kitna paisa lagayein</div>
      <div class="t" style="font-size:20px;margin-top:2px">${R.txt}</div></div>
      <div style="text-align:right"><div class="big" style="color:${col}">${R.exp}%</div><div class="s">${R.sc}/${R.n} ✓</div></div></div>
    <div style="margin-top:8px">${R.ck.map(c=>`<div class="row s" style="padding:3px 0"><span style="width:20px">${c[1]==null?"–":c[1]?"✅":"❌"}</span><span class="grow">${c[0]}</span><b>${c[2]}</b></div>`).join("")}</div>
    <div class="s" style="margin-top:6px">Exposure = jitni shartein poori, utna capital trading mein (5/5 = 100%, 4 = 75%, 3 = 50%, 2 = 25%, 0–1 = cash). Ye niyam ka hisaab hai, iska alag backtest nahi hua. Positions tab mein abhi ka risk dekhein.</div>
  </div>`;
}

/* ---------- MARKET STRENGTH ---------- */
const MKL=["Broad strength","Healthy, improving","Mixed","Soft","Broad weakness"];
const MKC=["var(--lead)","#8fd3a8","var(--weak)","#f2a08a","var(--lag)"];
let MKR=125, MKN=10;
function hlBlock(M){
  const t=M.at(-1), y=M.length>1?M.at(-2):null;
  const R=[["1M","h1","l1"],["6M","h6","l6"],["52W","h52","l52"]].filter(r=>t[r[1]]!=null);
  const mx=Math.max(1,...R.map(r=>Math.max(t[r[1]],t[r[2]])));
  const sg=v=>v>0?"+"+v:String(v);
  return `<div class="t" style="font-size:13px;letter-spacing:.06em;text-transform:uppercase;margin:16px 0 4px">Fresh highs vs fresh lows</div>
    <div class="s" style="margin-bottom:8px">Kitne stocks ne pichhle 1M / 6M / 52W ka sabse ooncha (high) ya sabse neecha (low) bhaav aaj toda. Din ke high/low par.</div>
    <table class="hlt"><thead><tr><th></th><th class="n">New lows</th><th class="n">Net</th><th>New highs</th><th class="n">Kal net</th></tr></thead><tbody>
    ${R.map(([l,h,lw])=>{const H=t[h],L=t[lw],N=H-L,yn=y&&y[h]!=null?y[h]-y[lw]:null;
      return `<tr><td><b>${l}</b></td>
        <td class="n"><span class="s">${L}</span> <i class="hb" style="width:${Math.max(2,L/mx*70)}px;background:var(--lag)"></i></td>
        <td class="n"><b style="font-size:15px;color:${N>=0?'var(--lead)':'var(--lag)'}">${sg(N)}</b></td>
        <td><i class="hb" style="width:${Math.max(2,H/mx*110)}px;background:var(--lead)"></i> <span class="s">${H}</span></td>
        <td class="n s">${yn==null?"–":sg(yn)}</td></tr>`}).join("")}</tbody></table>`;
}
function stripRow(label,R,f,scale){
  return `<div class="srow"><div class="sl">${label}</div><div class="sq">${R.map(x=>{const v=f(x); if(v==null) return `<i style="background:var(--card2)"></i>`;
      const k=Math.sqrt(Math.min(1,Math.abs(v)/scale)), a=Math.round(25+k*75);
      return `<i title="${x.d} · ${v>0?'+':''}${Math.round(v)}" style="background:color-mix(in srgb,${v>=0?'#1f8a78':'#c2553a'} ${a}%,var(--card))"></i>`}).join("")}</div></div>`;
}
function stripsBlock(M){
  const R=M.slice(-MKR), sc=k=>Math.max(1,...R.map(x=>Math.abs(k(x)||0)));
  const n1=x=>x.h1-x.l1, n6=x=>x.h6-x.l6, th=x=>x.th, a50=x=>x.p50-50;
  return `<div class="row" style="margin:16px 0 4px"><div class="grow t" style="font-size:13px;letter-spacing:.06em;text-transform:uppercase">Pichhle ${R.length} din</div>
      ${[[125,"6M"],[250,"1Y"],[500,"2Y"]].map(([r,l])=>`<button class="chip ${MKR===r?'on':''}" style="padding:4px 10px" onclick="mktSet(${r})">${l}</button>`).join("")}</div>
    <div class="s" style="margin-bottom:8px">Har din ek khaana: baayein purana, daayein aaj. Hara = taakat, laal = kamzori, gehra = zyada. Monthly thrust = 20 din mein 25%+ chadhe stocks minus 25%+ gire stocks.</div>
    ${stripRow("Net 1M highs",R,n1,sc(n1))}${stripRow("Net 6M highs",R,n6,sc(n6))}${stripRow("Monthly thrust",R,th,sc(th))}${stripRow("50 DMA ke upar",R,a50,50)}
    <div class="row s" style="margin-top:2px"><span class="grow">${R[0].d.split("-").reverse().join("/")}</span><span>aaj</span></div>`;
}
function mktSet(r,n){ if(r) MKR=r; if(n) MKN=n; const e=document.getElementById("mkt"); if(e) e.innerHTML=mktCard(); }
function mktCard(){
  const S=D.strat; if(!S||!S.mkt||!S.mkt.length) return "";
  const M=S.mkt, last=M.at(-1), H=S.mhead||{}, R=M.slice(-MKR);
  const dd=d=>d.slice(8,10)+"/"+d.slice(5,7)+"/"+d.slice(2,4);
  const cnt=MKL.map((_,i)=>R.filter(x=>x.r===i).length);
  const nifty=H.n50==null?"":` Nifty apne 50 DMA se ${fmt(Math.abs(H.n50),1)}% ${H.n50>=0?"upar":"neeche"} hai aur 1-saal ke high se ${fmt(Math.abs(H.nHi),1)}% ${H.nHi>=0?"upar":"neeche"}.`;
  const o5=M.length>5?M.at(-6):null;
  const move=o5==null?"":` 5 din pehle: 50 DMA ${o5.p50}%${o5.p20!=null?`, 20 DMA ${o5.p20}%`:""}.`;
  const rows=[...M].reverse().slice(0,MKN).map(x=>`<tr><td>${dd(x.d).slice(0,5)}</td>
      <td><i class="mk" style="background:${MKC[x.r]}"></i>${MKL[x.r]}</td><td class="n">${x.p20??"–"}% / ${x.p50}%</td>
      <td class="n">${x.h1} / ${x.l1}</td><td class="n">${x.h6} / ${x.l6}</td></tr>`).join("");
  return `<div class="card">
    <div class="row"><div class="grow"><div class="t">Market strength</div><div class="s">${S.wideN>S.n?`Nifty Total Market (${S.wideN} stocks)`:`Nifty 500`} · ${esc(S.asOf)}</div></div>
      <span class="on-pill" style="background:color-mix(in srgb,${MKC[last.r]} 30%,transparent)">${MKL[last.r]}</span></div>
    <div style="font-size:15px;line-height:1.5;margin:10px 0 12px"><b>${last.p50}%</b> stocks apne 50 DMA ke upar hain${last.p20!=null?` aur <b>${last.p20}%</b> 20 DMA ke upar`:""}.${move}
      <b>${last.h1}</b> stocks 1-mahine ke high par, <b>${last.l1}</b> low par. 6-mahine: <b>${last.h6}</b> high, <b>${last.l6}</b> low.${nifty}</div>
    ${hlBlock(M)}
    ${stripsBlock(M)}
    <div class="s" style="margin:14px 0 6px">Market read har din</div>
    <div class="mkstrip">${R.map(x=>`<i title="${dd(x.d)} · ${MKL[x.r]} · 20 DMA ${x.p20}% · 50 DMA ${x.p50}%" style="background:${MKC[x.r]}"></i>`).join("")}</div>
    <div class="row s" style="margin-top:4px"><span class="grow">${dd(R[0].d)}</span><span>${dd(R.at(-1).d)}</span></div>
    <div class="s" style="margin:8px 0 4px;line-height:1.8">${MKL.map((l,i)=>`<span style="white-space:nowrap;margin-right:10px"><i class="mk" style="background:${MKC[i]}"></i>${l} <b>${cnt[i]}</b></span>`).join("")}</div>
    <div class="mktab"><table><thead><tr><th>Date</th><th>Read</th><th class="n">20 / 50 DMA</th><th class="n">1M H/L</th><th class="n">6M H/L</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
    ${MKN<M.length?`<button class="chip" style="margin-top:10px" onclick="mktSet(0,${MKN+20})">20 aur din dikhao</button>`:''}
    <div class="s" style="margin-top:8px">Read: 50 DMA ≥ 50% aur 1M high, low se 2 guna = Broad strength · 50 DMA 5 din mein 3+ point upar = Healthy, improving · 1M low &gt; high = Soft · 50 DMA &lt; 30% aur low, high se 2 guna = Broad weakness · baaki Mixed. High/low din ke high/low par.</div>
  </div>`;
}

/* ---------- STRONG THEMES (industry groups) ---------- */
let THN=10, THMODE=(()=>{try{return localStorage.getItem("thmode")||"fine"}catch(e){return "fine"}})();
function thSet(n,m){ if(n!=null) THN=n; if(m){THMODE=m; THN=10; try{localStorage.setItem("thmode",m)}catch(e){}}
  const e=document.getElementById("thm"); if(e) e.innerHTML=themeCard(); }
function themeCard(){
  const S=D.strat||{}, hasF=!!(S.themesFine&&S.themesFine.length), fine=hasF&&THMODE==="fine";
  const R=fine?S.themesFine:S.themes; if(!R||!R.length) return "";
  const N=R.length, VC={Improving:"var(--pos)",Leading:"var(--lead)",Steady:"var(--muted)",Weakening:"var(--weak)",Lagging:"var(--neg)"};
  const VH={Improving:"Sudhar",Leading:"Aage",Steady:"Sthir",Weakening:"Kamzor",Lagging:"Peeche"};
  const pts=v=>`<span style="color:${v>0?'var(--pos)':v<0?'var(--neg)':'var(--muted)'}">${v>0?'+':''}${v}</span>`;
  const imp=R.filter(r=>r.v==="Improving").sort((a,b)=>a.rk-b.rk).slice(0,2);
  const say=r=>`<b>${esc(r.g)}</b> ${N} groups mein <b>#${r.rk}</b> par hai (5 session pehle #${r.rk0}). ${r.ab}% stocks 50 DMA ke upar (${r.abd>=0?'+':''}${r.abd} pts), ${r.nr}% 52W high ke 5% andar (${r.nrd>=0?'+':''}${r.nrd} pts), median RS ${r.rs}. Steam: ${r.steam==="Holding"?"tika hua":"dheela pad raha"}.`;
  return `<div class="card">
    <div class="row"><div class="grow"><div class="t">Strong themes</div><div class="s">${fine?"Chhote":"Bade"} industry groups ki rank · 5 session pehle se aaj · ${esc(D.strat.asOf)}</div></div></div>
    ${hasF?`<div style="display:flex;gap:8px;margin-top:10px"><button class="chip${fine?' on':''}" onclick="thSet(null,'fine')">Chhote groups (${S.themesFine.length})</button><button class="chip${fine?'':' on'}" onclick="thSet(null,'broad')">Bade groups (${S.themes.length})</button></div>`
      :`<div class="s" style="margin-top:8px">Chhote groups (Aerospace &amp; Defense jaise) ki list ban rahi hai, 1–2 run mein aa jaayegi.</div>`}
    ${imp.length?`<div style="font-size:14.5px;line-height:1.55;margin:10px 0">${imp.map(say).join("<br><br>")}</div>`:`<div class="s" style="margin:10px 0">Aaj koi group tezi se sudhar nahi raha.</div>`}
    <div class="mktab"><table><thead><tr><th>Group</th><th>Verdict</th><th class="n">Rank 5d→aaj</th><th class="n">50 DMA</th><th class="n">52W high</th><th class="n">RS</th><th class="n">Steam</th></tr></thead><tbody>
    ${R.slice(0,THN).map(r=>`<tr><td style="white-space:normal;min-width:96px;max-width:120px;font-size:12px"><b>${esc(r.g)}</b> <span class="s">${r.n}</span>${r.top?`<div class="s" style="font-size:10.5px;margin-top:2px">${r.top.slice(0,3).map(esc).join(" · ")}</div>`:''}</td>
      <td style="color:${VC[r.v]}">${VH[r.v]}</td>
      <td class="n" style="color:${r.rk<r.rk0?'var(--pos)':r.rk>r.rk0?'var(--neg)':'var(--muted)'}">${r.rk0} → ${r.rk}</td>
      <td class="n">${r.ab}% ${pts(r.abd)}</td><td class="n">${r.nr}% ${pts(r.nrd)}</td><td class="n">${r.rs}</td>
      <td class="n" style="color:${r.steam==="Holding"?'var(--pos)':'var(--weak)'}">${r.steam==="Holding"?"Tika":"Dheela"}</td></tr>`).join("")}
    </tbody></table></div>
    ${THN<N?`<button class="chip" style="margin-top:10px" onclick="thSet(${N})">Sabhi ${N} groups dikhao</button>`:`<button class="chip" style="margin-top:10px" onclick="thSet(10)">Kam dikhao</button>`}
    <div class="s" style="margin-top:8px;line-height:1.5">Rank = 40% median RS + 30% 50 DMA ke upar % + 30% 52W high ke 5% andar %. Sudhar = rank ${Math.max(3,Math.floor(N/10))}+ upar ya 50 DMA % 10+ pts upar · Kamzor = ulta · Aage = top 5 · Peeche = neeche ke 5. Steam: group ka equal-weight index apne 10 EMA ke upar = tika hua. Group ke neeche sabse zyada RS wale 3 stocks.${fine&&S.fineSrc?` Chhote groups: ${esc(S.fineSrc)} ki classification.`:''}</div>
  </div>`;
}

/* ---------- RS RATING ---------- */
let RSMIN=(()=>{try{return Number(localStorage.getItem("rsmin"))||90}catch(e){return 90}})(), RSIND="All";
function rsSet(m,ind){ if(m!=null){RSMIN=Math.max(1,Math.min(99,Number(m)||90)); try{localStorage.setItem("rsmin",RSMIN)}catch(e){}}
  if(ind!=null) RSIND=ind; const e=document.getElementById("rsr"); if(e) e.innerHTML=rsCard(); }
function rsList(){ return (D.strat&&D.strat.rsr||[]).filter(x=>x.r>=RSMIN&&(RSIND==="All"||x.ind===RSIND)); }
function rsCopy(){ const t=rsList().map(x=>"NSE:"+x.s).join(",");
  (navigator.clipboard?navigator.clipboard.writeText(t):Promise.reject()).then(()=>alertMsg("TradingView list copy ho gayi ("+rsList().length+")"),()=>prompt("Copy karo:",t)); }
function rsCsv(){ const rows=[["symbol","rs_rating","industry"],...rsList().map(x=>[x.s,x.r,x.ind])].map(r=>r.map(v=>`"${String(v).replace(/"/g,'""')}"`).join(",")).join("\n");
  const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([rows],{type:"text/csv"})); a.download=`rs_rating_${RSMIN}plus.csv`; a.click(); }
function alertMsg(t){ const e=document.getElementById("rsmsg"); if(e){e.textContent=t; setTimeout(()=>{e.textContent=""},2500);} }
function rsCard(){
  const A=D.strat&&D.strat.rsr; if(!A||!A.length) return "";
  const inds=[...new Set(A.map(x=>x.ind))].sort(), L=rsList();
  const tot={}, hit={}; A.forEach(x=>{tot[x.ind]=(tot[x.ind]||0)+1; if(x.r>=RSMIN) hit[x.ind]=(hit[x.ind]||0)+1;});
  const by=Object.keys(hit).map(k=>({k,h:hit[k],t:tot[k],p:hit[k]/tot[k]*100})).sort((a,b)=>b.p-a.p||b.h-a.h);
  return `<div class="card">
    <div class="row"><div class="grow"><div class="t">RS rating</div><div class="s">1–99 · ${D.strat.wideN>D.strat.n?"Nifty Total Market":"Nifty 500"} ke ${A.length} stocks mein · ${esc(D.strat.asOf)}</div></div></div>
    <div class="s" style="margin:6px 0 10px;line-height:1.5">99 = pichhle 1 saal mein lagbhag har stock se behtar, aakhri 3 mahine double gine. Hamara apna hisaab hai, MarketSmith jaisa hai par wahi nahi.</div>
    <div class="row" style="gap:10px;align-items:flex-end">
      <label class="s" style="display:flex;flex-direction:column;gap:4px">Kam se kam<input type="number" min="1" max="99" value="${RSMIN}" inputmode="numeric" style="width:70px;padding:8px;border:1px solid var(--line);border-radius:10px;background:var(--card2);color:var(--text);font-size:15px" onchange="const v=this.value;setTimeout(()=>rsSet(v))"></label>
      <label class="s grow" style="display:flex;flex-direction:column;gap:4px">Industry<select style="padding:9px;border:1px solid var(--line);border-radius:10px;background:var(--card2);color:var(--text);font-size:14px;max-width:100%" onchange="const v=this.value;setTimeout(()=>rsSet(null,v))">
        <option value="All">Sabhi industries</option>${inds.map(i=>`<option ${i===RSIND?'selected':''}>${esc(i)}</option>`).join("")}</select></label>
    </div>
    <div style="font-size:17px;margin:12px 0 8px"><b style="color:var(--pos);font-size:20px">${L.length}</b> ${RSIND==="All"?`/ ${A.length} stocks`:`stocks (${esc(RSIND)})`} ka RS rating ${RSMIN} ya zyada.</div>
    <div class="rschips">${L.map(x=>`<a href="https://www.tradingview.com/chart/?symbol=NSE:${encodeURIComponent(x.s)}" target="_blank" rel="noopener">${esc(x.s)} <b>${x.r}</b></a>`).join("")||'<span class="s">Koi stock nahi.</span>'}</div>
    <div class="row" style="gap:8px;margin-top:10px;flex-wrap:wrap">
      <button class="chip" onclick="rsCopy()">Copy for TradingView</button><button class="chip" onclick="rsCsv()">⬇ CSV</button>
      ${RSIND!=="All"?`<button class="chip" onclick="rsSet(null,'All')">Sabhi industries</button>`:""}<span id="rsmsg" class="s"></span></div>
    ${by.length?`<div class="s" style="margin:14px 0 6px">Industry jisme ${RSMIN}+ wale stocks ka hissa sabse zyada (tap karke filter):</div>
    ${by.slice(0,12).map(o=>`<div class="rsind" onclick="rsSet(null,'${esc(o.k).replace(/'/g,"\\'")}')"><div class="grow"><b>${esc(o.k)}</b> <span class="s">· ${o.t} stocks</span>
      <div class="gbar" style="margin-top:4px"><i style="width:${o.p}%;background:var(--pos);opacity:.75"></i></div></div><span class="s" style="white-space:nowrap">${o.h}/${o.t} · ${Math.round(o.p)}%</span></div>`).join("")}`:""}
  </div>`;
}

/* ---------- HOME ---------- */
function home(){
  const S=D.sectors, cnt=q=>S.filter(s=>s.Quadrant===q).length;
  const by=p=>S.filter(s=>s.Signal.startsWith(p));
  const out=by("OUTPERFORMING"), early=by("LIKELY"), watch=S.filter(s=>/^(Watch|Re-acc)/.test(s.Signal));
  const uniq=a=>{const seen=new Set();return a.filter(s=>!seen.has(s.Stock)&&seen.add(s.Stock))};
  const swingTop=uniq([...D.stocks].filter(s=>/Base breakout|Pullback/.test(s["Swing setup"]))
      .sort((a,b)=>b["Swing score"]-a["Swing score"])).slice(0,3);
  const posTop=uniq([...D.stocks].filter(s=>!/Avoid/.test(s["Positional setup"]))
      .sort((a,b)=>b["Positional score"]-a["Positional score"])).slice(0,3);
  const list=(arr,empty)=>arr.length?arr.map(s=>`
    <div class="mini" onclick="openSector('${esc(s.Sector)}')">
      <span class="pill q-${s.Quadrant}">${s.Quadrant}</span>
      <div class="grow"><b>${esc(s.Sector)}</b><div class="s">Rel 1M <span class="${pc(s["Rel 1M %"])}">${sgn(s["Rel 1M %"])}%</span> · 3M <span class="${pc(s["Rel 3M %"])}">${sgn(s["Rel 3M %"])}%</span></div></div>
      ${ring(s.Score,QC[s.Quadrant])}
    </div>`).join(""):`<div class="s" style="padding:6px 2px">${empty}</div>`;
  $("#v-home").innerHTML=`
    <div class="card hero">
      <div class="s">Nifty 50 benchmark · weekly rotation</div>
      <div style="font-size:20px;font-weight:800;margin:4px 0 2px">${out.length} sector${out.length==1?"":"s"} beating Nifty</div>
      <div class="s">${early.length} turning up early · ${watch.length} on watch</div>
    </div>
    ${regimeCard()}
    ${D.strat?`<div class="card tap" onclick="show('signals')"><div class="row"><div class="grow"><div class="t">Aaj ke signals</div>
      <div class="s">Breadth: 200 DMA ${fmt(D.strat.breadth.p200,0)}% · 20 DMA ${fmt(D.strat.breadth.p20,0)}% · ${D.strat.pivot.length} pivot · ${D.strat.pos.length} positional</div></div>
      <span class="on-pill ${D.strat.pivotOn?'g':'r'}">Pivot ${D.strat.pivotOn?'ON':'OFF'}</span>
      <span class="on-pill ${D.strat.posOn?'g':'r'}">Pos ${D.strat.posOn?'ON':'OFF'}</span></div></div>`:''}
    <div id="mkt">${mktCard()}</div>
    <div id="thm">${themeCard()}</div>
    <div id="rsr">${rsCard()}</div>
    <div class="tiles">
      ${["Leading","Improving","Weakening","Lagging"].map(q=>`<div class="tile q-${q}" onclick="goSectors('${q}')"><b>${cnt(q)}</b><span>${q}</span></div>`).join("")}
    </div>
    <h2>Outperforming Nifty now</h2><div class="card">${list(out,"No sector is in the Leading zone this week.")}</div>
    <h2>Likely to outperform next</h2><div class="card">${list(early.concat(watch),"No sector is turning up right now.")}</div>
    <h2 class="hrow">Top swing setups <a onclick="openMode('swing')">See all ›</a></h2>
    ${swingTop.length?swingTop.map(s=>stockCard(s,"swing",withRanks(D.stocks,"Swing score").get(s))).join(""):`<div class="card s">No breakout or pullback swing setups this week.</div>`}
    <h2 class="hrow">Top positional picks <a onclick="openMode('positional')">See all ›</a></h2>
    ${posTop.length?posTop.map(s=>stockCard(s,"positional",withRanks(D.stocks,"Positional score").get(s))).join(""):`<div class="card s">No stocks in a positional uptrend this week.</div>`}
    <p class="note">Generated ${esc(D.generated)}. Technical screen only — not investment advice. Always check the chart before trading.</p>`;
}

/* ---------- SECTORS ---------- */
let secQ="All";
function goSectors(q){secQ=q;show("sectors")}
function sectors(){
  const qs=["All","Leading","Improving","Weakening","Lagging"];
  const arr=D.sectors.filter(s=>secQ==="All"||s.Quadrant===secQ);
  $("#v-sectors").innerHTML=`
    <div class="filters">${qs.map(q=>`<button class="chip ${q===secQ?'on':''}" onclick="secQ='${q}';sectors()">${q}</button>`).join("")}</div>
    ${arr.length?arr.map(s=>`
    <div class="card tap" onclick="openSector('${esc(s.Sector)}')">
      <div class="row">
        <div class="grow"><div class="t">${esc(s.Sector)}</div><div class="s">${esc(s.Signal)}</div></div>
        <span class="pill q-${s.Quadrant}">${s.Quadrant}</span>
      </div>
      <div class="bar"><i style="width:${s.Score}%;background:${QC[s.Quadrant]}"></i></div>
      <div class="grid">
        <div class="m"><span>Score</span><b>${fmt(s.Score,0)}</b></div>
        <div class="m"><span>RS-Ratio</span><b>${fmt(s["RS-Ratio"])}</b></div>
        <div class="m"><span>RS-Mom</span><b>${fmt(s["RS-Mom"])}</b></div>
        <div class="m"><span>Rel 1M</span><b class="${pc(s["Rel 1M %"])}">${sgn(s["Rel 1M %"])}%</b></div>
        <div class="m"><span>Rel 3M</span><b class="${pc(s["Rel 3M %"])}">${sgn(s["Rel 3M %"])}%</b></div>
        <div class="m"><span>Rel 6M</span><b class="${pc(s["Rel 6M %"])}">${sgn(s["Rel 6M %"])}%</b></div>
        <div class="m"><span>Mansfield</span><b class="${pc(s["Mansfield RS"])}">${sgn(s["Mansfield RS"])}</b></div>
        <div class="m"><span>&gt;50 DMA</span><b>${s[">50DMA"]}</b></div>
      </div>
      <div class="tags">
        <span class="tag">Last wk: ${s["Prev wk"]}</span><span class="tag">4 wks ago: ${s["4 wks ago"]}</span>
        ${s["Fresh rotation"]?'<span class="tag b">Fresh rotation</span>':''}
        ${D.stocks.some(x=>x.Sector===s.Sector)?'<span class="tag g">View stocks ›</span>':''}
      </div>
    </div>`).join(""):`<div class="empty">No sectors in ${secQ}.</div>`}`;
}

/* ---------- STOCKS ---------- */
const MODES={
  overall:{label:"Overall",score:"Score",setup:"Setup",
    chips:["All","Breakout","Momentum","Pullback","Overbought","Neutral","Weak"]},
  swing:{label:"Swing",score:"Swing score",setup:"Swing setup",
    chips:["All","Base breakout","Pullback","Tight base","Extended","No"]},
  positional:{label:"Positional",score:"Positional score",setup:"Positional setup",
    chips:["All","Base breakout","Near 52W high","Building base","Weekly uptrend","Early trend","Avoid"]},
};
let stQ="", stSec="All", stSet="All", stTop=true, stMode="overall";
function openSector(name){stSec=name;stSet="All";stQ="";show("stocks")}
function openMode(m){stMode=m;stSec="All";stSet="All";stQ="";show("stocks")}
function withRanks(arr,key){
  const by={};arr.forEach(s=>(by[s.Sector]=by[s.Sector]||[]).push(s));
  const r=new Map();Object.values(by).forEach(g=>g.sort((a,b)=>b[key]-a[key]).forEach((s,i)=>r.set(s,i+1)));
  return r;
}
const rs=v=>"₹"+fmt(v,v>=1000?0:2);
const M=(label,val,cls="")=>`<div class="m"><span>${label}</span><b class="${cls}">${val}</b></div>`;
function stockCard(s,mode="overall",rank){
  const md=MODES[mode], sc=s[md.score], setup=s[md.setup];
  rank=rank||s["Sector rank"];
  const head=`<div class="row">
      ${ring(sc)}
      <div class="grow"><div class="t">${esc(s.Stock)}</div><div class="s">${esc(s.Sector)} · #${rank} in sector</div></div>
      <div style="text-align:right"><div class="t">₹${fmt(s.Close)}</div><div class="s ${pc(s["1W %"])}">${sgn(s["1W %"])}% 1W</div></div>
    </div>`;
  let tags, grid;
  if(mode==="swing"){
    tags=`${setupTag(setup)}
      <span class="tag ${s.Trend==='Downtrend'?'r':/uptrend/i.test(s.Trend)?'g':''}">${esc(s.Trend)}</span>
      ${s["MACD fresh cross"]==='Yes'?'<span class="tag g">Fresh MACD cross</span>':`<span class="tag ${/^Bullish/.test(s.MACD)?'g':'r'}">MACD ${esc(s.MACD)}</span>`}
      <span class="tag ${s.Supertrend==='Buy'?'g':'r'}">Supertrend ${s.Supertrend}</span>`;
    grid=M("vs Sector 1M",sgn(s["RS vs Sector 1M"])+"%",pc(s["RS vs Sector 1M"]))
      +M("vs Nifty 1M",sgn(s["RS vs Nifty 1M"])+"%",pc(s["RS vs Nifty 1M"]))
      +M("RSI",fmt(s.RSI,1))
      +M("Vol today",fmt(s["Vol today x"])+"x",s["Vol today x"]>=1.5?"pos":"")
      +M("Stop",rs(s["Swing stop"]),"neg")
      +M("Target 1 (2R)",rs(s["Swing T1"]),"pos")
      +M("Target 2 (3R)",rs(s["Swing T2"]),"pos")
      +M("Risk",fmt(s["Swing risk %"],1)+"%");
  }else if(mode==="positional"){
    tags=`${setupTag(setup)}
      <span class="tag ${s["Weekly uptrend"]==='Yes'?'g':'r'}">Weekly uptrend: ${s["Weekly uptrend"]}</span>
      <span class="tag ${s["200 EMA rising"]==='Yes'?'g':'r'}">200 EMA rising: ${s["200 EMA rising"]}</span>
      <span class="tag ${/^(OUT|LIKELY)/.test(s["Sector signal"])?'g':'b'}">Sector: ${esc(s["Sector signal"].split(" - ")[0].toLowerCase())}</span>`;
    grid=M("Mansfield RS",sgn(s["Mansfield RS"]),pc(s["Mansfield RS"]))
      +M("vs Nifty 6M",sgn(s["RS vs Nifty 6M"])+"%",pc(s["RS vs Nifty 6M"]))
      +M("52W high",fmt(s["From 52W high %"],1)+"%")
      +M("ADX",fmt(s.ADX,1),s.ADX>25?"pos":"")
      +M("Stop",rs(s["Positional stop"]),"neg")
      +M("Target 1 (2R)",rs(s["Positional T1"]),"pos")
      +M("Target 2 (3R)",rs(s["Positional T2"]),"pos")
      +M("Risk",fmt(s["Positional risk %"],1)+"%");
  }else{
    tags=`${setupTag(setup)}
      <span class="tag ${s.Trend==='Downtrend'?'r':/uptrend/i.test(s.Trend)?'g':''}">${esc(s.Trend)}</span>
      <span class="tag ${/^Bullish/.test(s.MACD)?'g':'r'}">MACD ${esc(s.MACD)}</span>
      <span class="tag ${s.Supertrend==='Buy'?'g':'r'}">Supertrend ${s.Supertrend}</span>
      ${s["RS rising"]==='Yes'?'<span class="tag g">RS rising</span>':''}`;
    grid=M("vs Sector",sgn(s["RS vs Sector 3M"])+"%",pc(s["RS vs Sector 3M"]))
      +M("vs Nifty",sgn(s["RS vs Nifty 3M"])+"%",pc(s["RS vs Nifty 3M"]))
      +M("RSI",fmt(s.RSI,1))+M("ADX",fmt(s.ADX,1))
      +M("Volume",fmt(s["Vol ratio"])+"x",s["Vol ratio"]>1.2?"pos":"")
      +M("52W high",fmt(s["From 52W high %"],1)+"%")
      +M("Stop loss",rs(s["Stop loss"]))+M("Risk",fmt(s["Risk %"],1)+"%");
  }
  return `<div class="card">${head}<div class="tags">${tags}</div><div class="grid">${grid}</div></div>`;
}
const MODE_NOTE={
  overall:'"vs Sector / vs Nifty" = 3-month relative return',
  swing:"2–20 day trades · stop = recent swing low / ATR · targets at 2R and 3R",
  positional:"1–6 month trades · stop = 4-week low (max 12%) · targets at 2R and 3R",
};
function stocks(){
  const md=MODES[stMode];
  const secs=["All",...new Set(D.stocks.map(s=>s.Sector))];
  const ranks=withRanks(D.stocks,md.score);
  let arr=D.stocks.filter(s=>(stSec==="All"||s.Sector===stSec)&&(stSet==="All"||s[md.setup].includes(stSet))
      &&(!stQ||s.Stock.toLowerCase().includes(stQ.toLowerCase()))&&(!stTop||ranks.get(s)<=D.top));
  arr.sort((a,b)=>b[md.score]-a[md.score]);
  if(stSec==="All"){const seen=new Set();arr=arr.filter(s=>!seen.has(s.Stock)&&seen.add(s.Stock));}
  $("#v-stocks").innerHTML=`
    <div class="seg">${Object.entries(MODES).map(([k,m])=>`<button class="${k===stMode?'on':''}" data-mode="${k}">${m.label}</button>`).join("")}</div>
    <div class="search">
      <input id="q" placeholder="Search stock…" value="${esc(stQ)}" autocomplete="off">
      <select id="sec">${secs.map(s=>`<option ${s===stSec?'selected':''}>${esc(s)}</option>`).join("")}</select>
    </div>
    <div class="filters">
      <button class="chip ${stTop?'on':''}" id="top">Top ${D.top} / sector</button>
      ${md.chips.map(x=>`<button class="chip ${x===stSet?'on':''}" data-set="${esc(x)}">${x==="No"?"No setup":esc(x)}</button>`).join("")}
    </div>
    <div class="s" style="margin:0 4px 8px">${arr.length} stock${arr.length==1?"":"s"} · ${MODE_NOTE[stMode]}</div>
    ${arr.length?arr.map(s=>stockCard(s,stMode,ranks.get(s))).join(""):`<div class="empty">${D.stocks.length?"No stocks match these filters.":"No sectors are rotating up, so no stocks were scanned this week."}</div>`}`;
  const q=$("#q"); q.oninput=e=>{stQ=e.target.value;stocks();const n=$("#q");n.focus();n.setSelectionRange(n.value.length,n.value.length)};
  $("#sec").onchange=e=>{stSec=e.target.value;stocks()};
  $("#top").onclick=()=>{stTop=!stTop;stocks()};
  document.querySelectorAll("[data-set]").forEach(b=>b.onclick=()=>{stSet=b.dataset.set;stocks()});
  document.querySelectorAll("[data-mode]").forEach(b=>b.onclick=()=>{stMode=b.dataset.mode;stSet="All";stocks()});
}

/* ---------- CHART ---------- */
function chart(){
  $("#v-chart").innerHTML=`
    <div class="card"><div class="chartwrap"><img src="data:image/png;base64,${D.chart}" alt="Relative Rotation Graph"></div>
    <div class="s" style="margin-top:8px">Each dot is a sector; the tail shows its last few weeks. Pinch to zoom on a phone.</div></div>
    <h2>How to read it</h2>
    <div class="card legend">
      <div class="row"><span class="pill q-Improving">Improving</span><div class="s grow">Still behind Nifty but gaining. Earliest sign a sector may start outperforming.</div></div>
      <div class="row"><span class="pill q-Leading">Leading</span><div class="s grow">Beating Nifty and still gaining strength.</div></div>
      <div class="row"><span class="pill q-Weakening">Weakening</span><div class="s grow">Still ahead of Nifty but losing momentum.</div></div>
      <div class="row"><span class="pill q-Lagging">Lagging</span><div class="s grow">Behind Nifty and losing strength.</div></div>
    </div>
    <p class="note">Sectors usually rotate clockwise: Improving → Leading → Weakening → Lagging. RS-Ratio (x-axis) measures strength vs Nifty 50; RS-Momentum (y-axis) measures whether that strength is rising.</p>`;
}

/* ---------- SIGNALS ---------- */
const LS={get:(k,d)=>{try{const v=localStorage.getItem(k);return v===null?d:v}catch(e){return d}},
          set:(k,v)=>{try{localStorage.setItem(k,v)}catch(e){}}};
let CAP=Number(LS.get("cap","1000000")), RISK=Number(LS.get("risk","1")), HOLD=LS.get("hold","");
const inr=v=>"₹"+Math.round(v).toLocaleString("en-IN");
function sizing(close,stop){
  const r=close-stop; if(r<=0) return {q:0,v:0};
  const q=Math.floor(Math.min(CAP*RISK/100/r, CAP*0.15/close)); return {q, v:q*close};
}
function gauge(label,val,on){
  const col=val>=50?"var(--pos)":"var(--neg)";
  return `<div class="gauge"><div class="lab"><span>${label}</span><b style="color:${col}">${fmt(val,1)}%</b></div>
    <div class="gbar"><i style="width:${Math.min(100,val)}%;background:${col};opacity:.75"></i><b title="50%"></b></div></div>`;
}
function breadthChart(h){
  if(!h||!h.length) return "";
  const W=760,H=170,l=34,r=8,t=10,b=22,n=h.length,x=i=>l+i/(n-1)*(W-l-r),y=v=>t+(100-v)/100*(H-t-b);
  const path=k=>h.map((p,i)=>`${i?"L":"M"}${x(i).toFixed(1)},${y(p[k]).toFixed(1)}`).join("");
  const ticks=h.map((p,i)=>({p,i})).filter(o=>o.i>0&&o.p.d.slice(5,7)!==h.at(o.i-1).d.slice(5,7)&&["01","04","07","10"].includes(o.p.d.slice(5,7)));
  const MO=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;display:block" role="img" aria-label="Breadth over the last year">
    ${[0,50,100].map(g=>`<line x1="${l}" x2="${W-r}" y1="${y(g)}" y2="${y(g)}" stroke="var(--line)" ${g===50?'stroke-dasharray="4 3"':''}/><text x="${l-6}" y="${y(g)+4}" text-anchor="end" font-size="11" fill="var(--muted)">${g}%</text>`).join("")}
    <path d="${path("p20")}" fill="none" stroke="var(--weak)" stroke-width="1.4" opacity=".8"/>
    <path d="${path("p200")}" fill="none" stroke="var(--accent)" stroke-width="2.2"/>
    ${ticks.map(o=>`<text x="${x(o.i)}" y="${H-6}" text-anchor="middle" font-size="11" fill="var(--muted)">${MO.at(Number(o.p.d.slice(5,7))-1)} ${o.p.d.slice(2,4)}</text>`).join("")}
  </svg><div class="s" style="margin-top:4px"><b style="color:var(--accent)">━</b> % above 200 DMA &nbsp; <b style="color:var(--weak)">━</b> % above 20 DMA &nbsp; dashed = 50%</div>`;
}
function sigCard(x,kind,on){
  const z=sizing(x.close,x.stop);
  if(kind==="pivot"&&x.tt===false) on=false;
  if(kind==="vcp"||kind==="wp") return sigCard2(x,kind);
  const top=kind==="pivot"?`<span class="tag g">Pivot high ${fmt(x.ph)} toda</span>${x.tt===false?'<span class="tag r">Trend Template ✗ (trade nahi)</span>':'<span class="tag g">Trend Template ✓</span>'}`:`<span class="tag g">${esc(x.setup)}</span><span class="tag b">Score ${x.score}</span>`;
  return `<div class="card ${on?'':'dim'}">
    <div class="row"><div class="grow"><div class="t">${esc(x.s)}</div><div class="s">${esc(x.ind)} · 3M RS ${sgn(x.rs,1)}%</div></div>
      <div style="text-align:right"><div class="t">₹${fmt(x.close)}</div><div class="s">aaj ka close</div></div></div>
    <div class="tags">${top}<span class="tag">50 EMA ₹${fmt(x.e50)}</span></div>
    <div class="grid">
      <div class="m"><span>Entry</span><b>Kal open</b></div>
      <div class="m"><span>Stop loss</span><b class="neg">₹${fmt(x.stop)}</b></div>
      <div class="m"><span>Risk</span><b>${fmt(x.risk,1)}%</b></div>
      <div class="m"><span>Qty (${fmt(RISK,1)}% risk)</span><b>${z.q} · ${inr(z.v)}</b></div>
    </div></div>`;
}
function sigCard2(x,kind){
  const vcp=kind==="vcp", px=vcp?x.level:x.close, z=sizing(px,x.stop);
  const tags=vcp?`<span class="tag g">VCP: ${x.cons.map(c=>c+"%").join(" → ")}</span><span class="tag">Base ${x.base} din</span><span class="tag">Pivot ₹${fmt(x.pivot)}</span>`
                :`<span class="tag g">Wedge Pop</span><span class="tag">10 EMA ₹${fmt(x.e10)}</span><span class="tag">20 EMA ₹${fmt(x.e20)}</span>`;
  return `<div class="card">
    <div class="row"><div class="grow"><div class="t">${esc(x.s)}</div><div class="s">${esc(x.ind)} · 3M RS ${sgn(x.rs,1)}%</div></div>
      <div style="text-align:right"><div class="t">₹${fmt(x.close)}</div><div class="s">aaj ka close</div></div></div>
    <div class="tags">${tags}</div>
    <div class="grid">
      <div class="m"><span>Entry</span><b>${vcp?'Kal ₹'+fmt(x.level)+' ke upar (buy-stop)':'Kal open'}</b></div>
      <div class="m"><span>Stop loss</span><b class="neg">₹${fmt(x.stop)}</b></div>
      <div class="m"><span>Risk</span><b>${fmt(x.risk,1)}%</b></div>
      <div class="m"><span>Qty (${fmt(RISK,1)}% risk)</span><b>${z.q} · ${inr(z.v)}</b></div>
    </div>${vcp?'<div class="s" style="margin-top:8px">Kal price ₹'+fmt(x.level)+' paar kare tabhi kharido. Na kare to order cancel. Stop = entry − 2×ATR (max 10%).</div>':''}</div>`;
}
function exitList(){
  const X=D.strat.exits, syms=HOLD.toUpperCase().split(/[\s,]+/).filter(Boolean);
  if(!syms.length) return `<div class="s">Apne stocks ke NSE symbol likhiye (jaise TCS, INFY). Ye sirf aapke phone/browser mein save rehte hain.</div>`;
  return syms.map(s=>{const v=X[s]; if(!v) return `<div class="mini"><b class="grow">${esc(s)}</b><span class="s">data nahi mila</span></div>`;
    const ex=v[0]<v[1];
    return `<div class="mini"><div class="grow"><b>${esc(s)}</b><div class="s">Close ₹${fmt(v[0])} · 50 EMA ₹${fmt(v[1])}</div></div>
      <span class="on-pill ${ex?'r':'g'}">${ex?'Exit: kal open par becho':'Hold'}</span></div>`}).join("");
}
function signals(){
  const S=D.strat;
  if(!S){ $("#v-signals").innerHTML=`<div class="empty">Aaj ke signals nahi bane (data download nahi hua). Agle update mein aayenge.</div>`; return; }
  const B=S.breadth;
  $("#v-signals").innerHTML=`
    <div class="card">
      <div class="row"><div class="grow"><div class="t">Market breadth</div><div class="s">Nifty 500 (${S.n} stocks) · ${esc(S.asOf)}</div></div></div>
      ${gauge("% stocks above 20 DMA",B.p20)}${gauge("% stocks above 50 DMA",B.p50)}${gauge("% stocks above 200 DMA",B.p200)}
      <div class="tags" style="margin-top:12px">
        <span class="on-pill ${S.pivotOn?'g':'r'}">Pivot breakout: ${S.pivotOn?'ON':'OFF'}</span>
        <span class="on-pill ${S.posOn?'g':'r'}">Positional: ${S.posOn?'ON':'OFF'}</span>
      </div>
      <div class="s" style="margin-top:8px">Pivot ke liye 200 DMA ≥ 50%, Positional ke liye 20 DMA ≥ 50% chahiye. OFF ho to naye trade nahi; purane apne exit se chalte hain.</div>
    </div>
    <div class="card">${breadthChart(S.hist)}</div>
    <h2>Position size</h2>
    <div class="card inp">
      <label>Capital (₹)<input id="cap" type="number" inputmode="numeric" value="${CAP}"></label>
      <label>Risk per trade (%)<input id="risk" type="number" step="0.25" inputmode="decimal" value="${RISK}"></label>
    </div>
    <h2>Pivot breakout signals (${S.pivot.length})</h2>
    ${S.pivotOn?'':'<div class="card s">Filter OFF hai: ye signals sirf jaankari ke liye hain, rules ke hisaab se naya trade nahi.</div>'}
    ${S.pivot.length?S.pivot.map(x=>sigCard(x,"pivot",S.pivotOn)).join(""):'<div class="card s">Aaj koi pivot breakout nahi.</div>'}
    <h2>Positional signals (${S.pos.length})</h2>
    ${S.posOn?'':'<div class="card s">Filter OFF hai: ye signals sirf jaankari ke liye hain, rules ke hisaab se naya trade nahi.</div>'}
    ${S.pos.length?S.pos.map(x=>sigCard(x,"pos",S.posOn)).join(""):'<div class="card s">Aaj koi positional signal nahi.</div>'}
    <h2>Minervini VCP: kal ke buy-stop (${(S.vcp||[]).length})</h2>
    <div class="card s">Pivot breakout book mein sabse pehle. Breadth filter nahi lagta (Minervini ka trend screen khud filter hai).</div>
    ${(S.vcp||[]).length?S.vcp.map(x=>sigCard(x,"vcp",true)).join(""):'<div class="card s">Aaj koi VCP setup nahi (ye kam bante hain, saal mein ~40).</div>'}
    <h2>Wedge Pop (${(S.wp||[]).length})</h2>
    <div class="card s">Alag book (₹5L). Breadth filter nahi. Exit: close 10 aur 20 EMA dono ke neeche, ya 20 EMA se 20% upar (profit).</div>
    ${(S.wp||[]).length?S.wp.map(x=>sigCard(x,"wp",true)).join(""):'<div class="card s">Aaj koi Wedge Pop nahi.</div>'}
    <h2>Watchlist: pivot high se 3% neeche (${S.watch.length})</h2>
    <div class="card">${S.watch.length?S.watch.map(w=>`<div class="mini"><div class="grow"><b>${esc(w.s)}</b><div class="s">${esc(w.ind)}</div></div>
      <div style="text-align:right"><div>₹${fmt(w.close)} → ₹${fmt(w.ph)}</div><div class="s">${fmt(w.dist,1)}% door · RS ${sgn(w.rs,1)}%</div></div></div>`).join(""):'<div class="s">Koi stock breakout ke kareeb nahi.</div>'}</div>
    <h2>Exit check (mere holdings)</h2>
    <div class="card exit"><textarea id="hold" placeholder="TCS, INFY, CUPID">${esc(HOLD)}</textarea><div id="exitlist" style="margin-top:8px">${exitList()}</div></div>
    <h2>Rules</h2>
    <div class="card"><details class="rules"><summary>Pivot breakout + Trend Template</summary><ol>
      <li>Market: Nifty 500 ke ≥ 50% stocks 200 DMA ke upar.</li>
      <li>Stock Trend Template poora kare: close &gt; 50/150/200 SMA, 50 &gt; 150 &gt; 200, 200 SMA 1 mahine se upar, 52W high ke 25% ke andar, 52W low se 30%+ upar.</li>
      <li>5-bar pivots: aakhri pivot high pichle se upar, aakhri pivot low pichle se upar.</li>
      <li>Close aakhri pivot high ke upar (har pivot par ek baar) → kal open par kharido.</li>
      <li>Stop: aakhri pivot low −0.5% (entry se 3–12%).</li>
      <li>Exit: close 50 EMA ke neeche → agle din open; ya stop.</li></ol></details>
    <details class="rules" style="margin-top:8px"><summary>Positional (11 saal: 17.4% saalana, max DD −21.8%)</summary><ol>
      <li>Market: Nifty 500 ke ≥ 50% stocks 20 DMA ke upar.</li>
      <li>Industry Leading/Improving; positional score ≥ 75; setup Base breakout / Near 52W high / Weekly uptrend.</li>
      <li>Kal open par kharido. Stop: 20-din low (max 12%; 3% se kam ho to 5%).</li>
      <li>Exit: close 50 EMA ke neeche → agle din open; ya stop.</li></ol></details>
    <details class="rules" style="margin-top:8px"><summary>Minervini VCP (Pivot book mein priority)</summary><ol>
      <li>Weekly screen: 52W high ke 25% andar, price ≥ ₹30, 200 SMA 3 mahine se upar, 50 SMA &gt; 200 SMA, price &gt; 200 SMA, 52W low se 100%+ upar, 6 mahine mein naya 52W high.</li>
      <li>Base 15–60 din; 2+ contractions, har agla pichle se chhota; aakhri ≤ 15%; aakhri contraction mein volume 50-din average se kam.</li>
      <li>Entry: aakhri swing high (pivot) tootne par buy-stop. Stop: entry − 2×ATR(20), max 10%.</li>
      <li>Exit: close 50 SMA ke neeche → agle din open; ya stop.</li></ol></details>
    <details class="rules" style="margin-top:8px"><summary>Wedge Pop (alag book)</summary><ol>
      <li>Pichle 5 mein se 3+ din close 10 aur 20 EMA dono ke neeche; 10 aur 20 EMA 1.5% ke andar; 20 EMA &gt; 50 EMA.</li>
      <li>Aaj close dono EMA ke upar, volume 20-din average ka 1.3x+ → kal open par kharido. Stop: 5-din low −0.5%.</li>
      <li>Exit: close 10 aur 20 EMA dono ke neeche, ya close 20 EMA se 20%+ upar (exhaustion) → agle din open.</li></ol></details>
    <p class="note">3 books ka backtest (2016–2026): Pivot+VCP, Positional, Wedge Pop ⅓ har ek → 23.2% CAGR, max DD −20.0%, sabse bura saal −4.7%. Sab trades: 1% risk, ek stock max 15% capital, max 10 stocks, ek industry max 3. Backtest 2016–2026, sirf aaj ke Nifty 500 stocks par (survivorship bias) — asli returns kam ho sakte hain. Investment advice nahi.</p></div>`;
  const upd=()=>{CAP=Number($("#cap").value)||0;RISK=Number($("#risk").value)||0;LS.set("cap",CAP);LS.set("risk",RISK)};
  $("#cap").onchange=()=>{upd();signals()}; $("#risk").onchange=()=>{upd();signals()};
  $("#hold").oninput=e=>{HOLD=e.target.value;LS.set("hold",HOLD);$("#exitlist").innerHTML=exitList()};
}

/* ---------- POSITIONS ---------- */
let POS=null, posBook=0;
let MYCAP=(()=>{try{const v=JSON.parse(localStorage.getItem("myCap")||"null");if(v&&v.cap>0)return v}catch(e){}return {cap:500000,risk:1}})();
function saveCap(){try{localStorage.setItem("myCap",JSON.stringify(MYCAP))}catch(e){}}
function myQty(price,stop){
  if(!(price>0)||!(stop>0)||price<=stop) return null;
  const q=Math.floor(Math.min(MYCAP.cap*MYCAP.risk/100/(price-stop), MYCAP.cap*0.15/price));
  return {q:Math.max(q,0), amt:Math.max(q,0)*price, risk:Math.max(q,0)*(price-stop)};
}
function myLine(price,stop,label){
  const m=myQty(price,stop);
  if(!m) return "";
  return m.q>0?`<div class="s" style="margin-top:6px;color:var(--accent)">${label}: <b>${m.q} qty</b> · ₹${fmt(m.amt,0)} lagega · risk ₹${fmt(m.risk,0)}</div>`
             :`<div class="s" style="margin-top:6px;color:var(--neg)">${label}: capital kam hai, 1 share bhi rule mein nahi aata</div>`;
}
function heatCard(P){
  const rows=P.books.map(b=>{const risk=b.open.reduce((a,p)=>a+p.qty*Math.max(0,p.now-p.stop),0);
      const val=b.open.reduce((a,p)=>a+p.qty*p.now,0); return {b,risk,val,pct:b.equity?risk/b.equity*100:0,inv:b.equity?val/b.equity*100:0}});
  const tr=rows.reduce((a,r)=>a+r.risk,0), te=P.total.equity||1, tv=rows.reduce((a,r)=>a+r.val,0);
  const ind={}; P.books.forEach(b=>b.open.forEach(p=>{const k=p.ind||"Other"; ind[k]=(ind[k]||0)+p.qty*p.now;}));
  const top=Object.entries(ind).sort((a,b)=>b[1]-a[1]).slice(0,6);
  const near=P.books.flatMap(b=>b.open.filter(p=>p.now>p.stop&&(p.now-p.stop)/p.now<0.03).map(p=>`${p.s} (${b.label})`));
  const dup={}; P.books.forEach(b=>b.open.forEach(p=>{dup[p.s]=(dup[p.s]||0)+1})); const dups=Object.keys(dup).filter(k=>dup[k]>1);
  const hp=tr/te*100, warn=[];
  if(hp>10) warn.push(`Kul open risk ${fmt(hp,1)}% hai: plan 10% tak ka hai (10 trade × 1%). Naye trade chhote rakhein, ya kuch profit lock karein.`);
  top.forEach(([k,v])=>{if(v/te*100>25) warn.push(`${esc(k)} mein ${fmt(v/te*100,0)}% paisa: ek hi industry mein bahut zyada.`)});
  if(dups.length) warn.push(`Ek se zyada book mein: ${dups.map(esc).join(", ")}. Asli risk double hai.`);
  if(near.length) warn.push(`Stop ke 3% andar: ${near.map(esc).join(", ")}`);
  return `<div class="card"><div class="row"><div class="grow"><div class="t">Portfolio heat (risk)</div>
      <div class="s">Agar saare stop aaj lag jaayein to kitna jaayega</div></div>
      <div style="text-align:right"><div class="big ${hp>10?'neg':''}">${fmt(hp,1)}%</div><div class="s">₹${fmt(tr,0)}</div></div></div>
    <div class="pgrid">${rows.map(r=>`<div><span>${esc(r.b.label)}</span><b>${fmt(r.pct,1)}% risk</b><span>${fmt(r.inv,0)}% laga hai</span></div>`).join("")}
      <div><span>Kul laga hua</span><b>${fmt(tv/te*100,0)}%</b><span>cash ${fmt(100-tv/te*100,0)}%</span></div></div>
    <div class="s" style="margin:10px 0 4px">Industry ke hisaab se paisa (kul equity ka %)</div>
    ${top.map(([k,v])=>{const p=v/te*100; return `<div class="row s" style="gap:8px;padding:3px 0"><span class="grow">${esc(k)}</span>
      <div class="gbar" style="width:45%"><i style="width:${Math.min(100,p*2)}%;background:${p>25?'var(--lag)':'var(--accent)'}"></i></div><b style="width:42px;text-align:right">${fmt(p,0)}%</b></div>`}).join("")}
    ${warn.length?`<div style="margin-top:10px">${warn.map(w=>`<div class="s" style="color:var(--neg);padding:2px 0">⚠️ ${w}</div>`).join("")}</div>`:`<div class="s" style="margin-top:10px;color:var(--pos)">✅ Risk theek hai: 10% se kam, aur koi industry 25% se zyada nahi.</div>`}
  </div>`;
}
let SZ={entry:"",stop:""};
function sizerCard(){
  const e=+SZ.entry, st=+SZ.stop, ok=e>0&&st>0&&st<e;
  const m=ok?myQty(e,st):null;
  const inp=(id,lab,v)=>`<div><span>${lab}</span><input id="${id}" type="number" inputmode="decimal" step="0.05" value="${v}" placeholder="0" style="width:100%;background:transparent;border:0;color:var(--text);font:inherit;font-weight:700;font-size:15px;outline:none"></div>`;
  return `<div class="card"><div class="t">Position sizer (kisi bhi trade ke liye)</div>
    <div class="s">Entry aur stop daalo, upar wale capital aur risk % se qty niklegi.</div>
    <div class="pgrid" style="grid-template-columns:1fr 1fr">${inp("szE","Entry ₹",SZ.entry)}${inp("szS","Stop ₹",SZ.stop)}</div>
    <div id="szOut" style="margin-top:8px">${!ok?`<div class="s">${e>0&&st>=e?'Stop entry se neeche hona chahiye.':'Entry aur stop bharo.'}</div>`:
      m&&m.q>0?`<div class="pgrid"><div><span>Qty</span><b>${m.q}</b></div><div><span>Paisa lagega</span><b>₹${fmt(m.amt,0)}</b></div>
        <div><span>Risk</span><b class="neg">₹${fmt(m.risk,0)}</b></div><div><span>Stop door</span><b>${fmt((e-st)/e*100,1)}%</b></div>
        <div><span>Target 2R</span><b>₹${fmt(e+2*(e-st))}</b></div><div><span>Target 3R</span><b>₹${fmt(e+3*(e-st))}</b></div></div>
        ${m.amt>=MYCAP.cap*0.149?`<div class="s" style="margin-top:6px;color:var(--accent)">Qty 15% capital ki limit se kam ki gayi hai.</div>`:''}`
      :`<div class="s" style="color:var(--neg)">Capital kam hai, 1 share bhi rule mein nahi aata.</div>`}</div></div>`;
}
function capCard(){
  return `<div class="card"><div class="t">Aapka capital (qty calculator)</div>
    <div class="s">Har strategy ke liye kitna capital lagaate ho? Har order ke neeche aapke hisaab se qty dikhegi.</div>
    <div class="pgrid" style="grid-template-columns:2fr 1fr">
      <div><span>Capital ₹ (har strategy)</span><input id="capIn" type="number" inputmode="numeric" min="10000" step="10000" value="${MYCAP.cap}" style="width:100%;background:transparent;border:0;color:var(--text);font:inherit;font-weight:700;font-size:15px;outline:none"></div>
      <div><span>Risk / trade %</span><input id="riskIn" type="number" inputmode="decimal" min="0.25" max="3" step="0.25" value="${MYCAP.risk}" style="width:100%;background:transparent;border:0;color:var(--text);font:inherit;font-weight:700;font-size:15px;outline:none"></div></div>
    <div class="s" style="margin-top:8px">Rule: qty = (capital × risk%) ÷ (price − stop), par ek stock mein max 15% capital. Price din mein badal sakta hai, isliye order se pehle live price par ek baar check karein.</div></div>`;
}
const inrPL=v=>v==null?'–':(v>=0?'+':'−')+'₹'+fmt(Math.abs(v),0);
function spark(c){
  if(!c||c.length<2) return "";
  const v=c.map(x=>x[1]), lo=Math.min(...v), hi=Math.max(...v), w=300, h=60, r=(hi-lo)||1;
  const pts=v.map((y,i)=>`${(i/(v.length-1)*w).toFixed(1)},${(h-4-(y-lo)/r*(h-8)).toFixed(1)}`).join(" ");
  const up=v[v.length-1]>=v[0];
  return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:60px;margin-top:8px"><polyline fill="none" stroke="var(--${up?'pos':'neg'})" stroke-width="2.5" points="${pts}"/></svg>`;
}
function posCard(p){
  const ex=p.exit, lo=Math.min(p.stop,p.entry,p.now), hi=Math.max(p.entry,p.now)*1.05, r=hi-lo||1;
  const x=v=>((v-lo)/r*100).toFixed(1);
  const dStop=(p.now/p.stop-1)*100;
  return `<div class="card">
    <div class="row"><div class="grow"><div class="t">${esc(p.s)}</div><div class="s">${esc(p.ind||"")} · entry ${esc(p.date)}</div></div>
      <span class="on-pill ${ex?'r':'g'}">${ex?'EXIT kal open':'HOLD'}</span></div>
    <div class="row" style="margin-top:8px;align-items:flex-end"><div class="grow"><span class="big ${pc(p.ret)}">${sgn(p.ret,1)}%</span>
      <span class="s ${pc(p.pnl)}"> ${inrPL(p.pnl)}</span></div><div style="text-align:right"><div class="s">Abhi</div><b>₹${fmt(p.now)}</b></div></div>
    <div class="pbar"><i style="left:0;width:${x(p.stop)}%;background:var(--neg);opacity:.5"></i>
      <i style="left:${Math.min(x(p.entry),x(p.now))}%;width:${Math.abs(x(p.now)-x(p.entry))}%;background:var(--${p.now>=p.entry?'pos':'neg'})"></i></div>
    <div class="pgrid"><div><span>Qty</span><b>${p.qty}</b></div><div><span>Entry</span><b>₹${fmt(p.entry)}</b></div>
      <div><span>Value</span><b>₹${fmt(p.qty*p.now,0)}</b></div>
      <div><span>Stop loss</span><b>₹${fmt(p.stop)}</b></div><div><span>Stop se door</span><b>${fmt(dStop,1)}%</b></div>
      <div><span>Exit line (${esc(p.exl||"50 EMA")})</span><b>₹${fmt(p.ema)}</b></div></div>
    ${ex?`<div class="s" style="margin-top:8px;color:var(--neg)">Exit signal: ${esc(ex)} → kal open par sell (aapki poori qty)</div>`:''}
    ${myLine(p.entry,p.stop,"Aapke capital par ye position")}
  </div>`;
}
function posRender(){
  const P=POS, el=$("#v-positions");
  const B=P.books[posBook]||P.books[0];
  const exits=P.books.flatMap(b=>b.open.filter(p=>p.exit).map(p=>({...p,book:b.label})));
  const buys=P.books.flatMap(b=>b.buys.map(o=>({...o,book:b.label})));
  el.innerHTML=`
  <div class="card"><div class="row"><div class="grow"><div class="t">Portfolio</div><div class="s">App ke rules se apne-aap chalta hai · ${esc(P.asOf)} close</div></div></div>
    <div class="row" style="margin-top:6px;align-items:flex-end"><div class="grow"><div class="big">₹${fmt(P.total.equity,0)}</div>
      <div class="s">₹${fmt(P.total.start,0)} se shuru</div></div><span class="big ${pc(P.total.ret)}">${sgn(P.total.ret,2)}%</span></div>
    <div class="pgrid">${P.books.map(b=>`<div><span>${esc(b.label)}</span><b class="${pc(b.ret)}">${sgn(b.ret,1)}%</b></div>`).join("")}
      <div><span>Open positions</span><b>${P.books.reduce((a,b)=>a+b.open.length,0)}</b></div></div></div>
  ${heatCard(P)}
  ${capCard()}
  ${sizerCard()}
  <h2>Kal ke orders (${exits.length+buys.length})</h2>
  <div class="card">${exits.length+buys.length?[
    ...exits.map(p=>`<div class="mini"><span class="on-pill r">SELL</span><div class="grow"><b>${esc(p.s)}</b><div class="s">${esc(p.book)} · ${esc(p.exit)} · aapki poori qty becho</div></div><span class="s">open par</span></div>`),
    ...buys.map(o=>`<div class="mini"><span class="on-pill g">BUY</span><div class="grow"><b>${esc(o.s)}</b><div class="s">${esc(o.book)} · model ~${o.qty} qty · stop ₹${fmt(o.stop)} · ${esc(o.info)}</div>${o.type==="stop"?`<div class="s" style="color:var(--accent)">Buy-stop: sirf tab jab price ₹${fmt(o.price)} paar kare</div>`:''}${myLine(o.price,o.stop,"Aapke liye")}</div><span class="s">${o.type==="stop"?'₹'+fmt(o.price)+' ke upar':'close ₹'+fmt(o.price)}</span></div>`)
  ].join(""):'<div class="s">Kal koi entry ya exit nahi.</div>'}</div>
  <div class="seg" style="margin-top:14px;grid-template-columns:repeat(${P.books.length},1fr)">${P.books.map((b,i)=>`<button class="${i===posBook?'on':''}" data-pb="${i}">${esc(b.label)} (${b.open.length})</button>`).join("")}</div>
  <div class="card"><div class="row"><div class="grow"><div class="t">${esc(B.label)}</div>
      <div class="s">${B.key==="wedgepop"?'Breadth filter nahi lagta':B.key==="pivot"?(P.on.pivot?'Filter ON: pivot + VCP dono':'Filter OFF: naye pivot trade nahi, VCP chalu'):(P.on[B.key]?'Filter ON: naye trade ban sakte hain':'Filter OFF: naye trade nahi, purane apne exit se chalenge')}</div></div>
      <span class="on-pill ${P.on[B.key]!==false?'g':'r'}">${P.on[B.key]!==false?'ON':'OFF'}</span></div>
    <div class="pgrid"><div><span>Equity</span><b>₹${fmt(B.equity,0)}</b></div><div><span>Cash</span><b>₹${fmt(B.cash,0)}</b></div>
      <div><span>Return</span><b class="${pc(B.ret)}">${sgn(B.ret,2)}%</b></div></div>${spark(B.curve)}</div>
  <h2>Open positions (${B.open.length})</h2>
  ${B.open.length?B.open.slice().sort((a,b)=>b.ret-a.ret).map(posCard).join(""):'<div class="card s">Abhi koi open position nahi.</div>'}
  <h2>Closed trades (${B.closed.length})</h2>
  <div class="card">${B.closed.length?B.closed.map(t=>`<div class="mini"><div class="grow"><b>${esc(t.symbol)}</b>
      <div class="s">${esc(t.entry_date)} → ${esc(t.exit_date)} · ₹${fmt(t.entry)} → ₹${fmt(t.exit)} · ${esc(t.reason)}</div></div>
      <div style="text-align:right"><b class="${pc(t.ret_pct)}">${sgn(t.ret_pct,1)}%</b><div class="s ${pc(t.pnl)}">${inrPL(t.pnl)}</div></div></div>`).join(""):'<div class="s">Abhi tak koi trade close nahi hua.</div>'}</div>
  <p class="note">Rules: 1% risk per trade, max 10 stocks, ek stock max 15%, cost 0.2% har side. Pivot/Positional/Wedge Pop: signal aaj close par → entry kal open. VCP: kal pivot tootne par buy-stop. Exit: stop loss, ya close exit line ke neeche (Pivot & Positional: 50 EMA, VCP: 50 SMA, Wedge Pop: 10 & 20 EMA ya 20% extension). Model portfolio hai, investment advice nahi.</p>`;
  el.querySelectorAll("[data-pb]").forEach(b=>b.onclick=()=>{posBook=+b.dataset.pb;posRender()});
  const ci=el.querySelector("#capIn"), ri=el.querySelector("#riskIn");
  const upd=()=>{const c=+ci.value, r=+ri.value; if(c>0) MYCAP.cap=c; if(r>0&&r<=5) MYCAP.risk=r; saveCap(); const y=window.scrollY; posRender(); window.scrollTo(0,y)};
  ci.onchange=upd; ri.onchange=upd;
  const se=el.querySelector("#szE"), ss=el.querySelector("#szS");
  const szu=()=>{SZ.entry=se.value; SZ.stop=ss.value; const y=window.scrollY; posRender(); window.scrollTo(0,y)};
  if(se){ se.onchange=szu; ss.onchange=szu; }
}
function positions(){
  const el=$("#v-positions");
  if(POS){posRender();return}
  el.innerHTML='<div class="empty">Positions load ho rahi hain…</div>';
  fetch("positions/positions.json?t="+Date.now()).then(r=>{if(!r.ok)throw 0;return r.json()})
    .then(j=>{POS=j;posBook=Math.max(0,j.books.findIndex(b=>b.open.length));posRender()})
    .catch(()=>{el.innerHTML='<div class="empty">Positions abhi available nahi. Agle update ke baad dikhengi.</div>'});
}

/* ---------- NAV ---------- */
const R={home,sectors,stocks,chart,signals,positions};
function show(v){
  document.querySelectorAll(".view").forEach(e=>e.classList.toggle("on",e.id==="v-"+v));
  document.querySelectorAll("nav button").forEach(b=>b.classList.toggle("on",b.dataset.v===v));
  R[v](); window.scrollTo(0,0);
}
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{if(b.dataset.v==="stocks"){stSec="All";stSet="All";} if(b.dataset.v==="sectors")secQ="All"; show(b.dataset.v)});
$("#asof").textContent="Data as of "+D.asOf;
(function(){
  const root=document.documentElement;
  try{const t=localStorage.getItem("theme");if(t)root.dataset.theme=t;}catch(e){}
  $("#theme").onclick=()=>{
    const dark=root.dataset.theme?root.dataset.theme==="dark":matchMedia("(prefers-color-scheme:dark)").matches;
    root.dataset.theme=dark?"light":"dark";
    try{localStorage.setItem("theme",root.dataset.theme)}catch(e){}
  };
})();
home();
</script>
</body></html>"""


# ----------------------------------------------------------------------------- daily strategy signals
UNIVERSE_FILE = "nifty500_list.csv"
NIFTY500_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
# wider list (Nifty Total Market = Nifty 500 + Nifty Microcap 250) - used only for RS rating and market strength
WIDE_FILE = os.path.join("docs", "niftytotalmarket_list.csv")
WIDE_URLS = ("https://www.niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv",
             "https://niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv",
             "https://www.niftyindices.com/IndexConstituent/ind_niftymicrocap250_list.csv",
             "https://niftyindices.com/IndexConstituent/ind_niftymicrocap250_list.csv")


def load_wide_universe(base):
    """symbol -> industry for Nifty Total Market. Downloads the list each run and keeps a copy in docs/;
    if niftyindices.com is down it uses that copy, and if there is none it falls back to the Nifty 500."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, WIDE_FILE)
    wide = dict(base)
    got = False
    try:
        import requests
        for url in WIDE_URLS:
            try:
                r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
                r.raise_for_status()
                u = pd.read_csv(io.StringIO(r.text))
                if "Symbol" not in u or len(u) < 100:
                    continue
                wide.update(dict(zip(u["Symbol"].astype(str).str.strip(), u.get("Industry", pd.Series(["Other"] * len(u))))))
                got = True
                if "totalmarket" in url:
                    break
            except Exception:  # noqa: BLE001
                continue
    except Exception as e:  # noqa: BLE001
        print(f"  wide list download skipped: {e}")
    if got and len(wide) > len(base):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.DataFrame({"symbol": list(wide), "industry": list(wide.values())}).to_csv(path, index=False)
    elif os.path.exists(path):
        u = pd.read_csv(path)
        wide.update(dict(zip(u.symbol, u.industry)))
    print(f"  wide universe for RS rating / market strength: {len(wide)} stocks")
    return wide
FINE_FILE = os.path.join("docs", "industry_fine.csv")


def load_fine_industries(symbols, budget_s=360, max_new=400):
    """symbol -> fine industry group (NSE 'Industry' level, ~55 groups such as Aerospace & Defense).
    Kept in docs/industry_fine.csv; each run only looks up symbols that are missing or older than 120 days,
    first from NSE's quote API, then from Yahoo's industry field if NSE refuses. Returns (map, source)."""
    import time
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, FINE_FILE)
    cols = ["symbol", "nse", "yahoo", "date"]
    cache = pd.read_csv(path, dtype=str).reindex(columns=cols) if os.path.exists(path) else pd.DataFrame(columns=cols)
    cache = cache.drop_duplicates("symbol", keep="last").set_index("symbol")
    today = datetime.now().strftime("%Y-%m-%d")
    old = (pd.Timestamp(today) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    todo = [s for s in symbols if s not in cache.index or not isinstance(cache.at[s, "date"], str)
            or cache.at[s, "date"] < old or (pd.isna(cache.at[s, "nse"]) and pd.isna(cache.at[s, "yahoo"]))]
    todo = todo[:max_new]
    t0, done, nse_ok, nse_fail = time.time(), 0, 0, 0
    sess = None
    if todo:
        print(f"  fine industry lookup: {len(todo)} symbols to fetch ({len(cache)} cached)")
        try:
            import requests
            sess = requests.Session()
            sess.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                 "(KHTML, like Gecko) Chrome/124.0 Safari/537.36", "Accept": "application/json,text/html,*/*",
                                 "Accept-Language": "en-US,en;q=0.9", "Referer": "https://www.nseindia.com/"})
            sess.get("https://www.nseindia.com/", timeout=15)
        except Exception as e:  # noqa: BLE001
            print(f"  NSE session failed: {e}"); sess = None
    for s in todo:
        if time.time() - t0 > budget_s:
            break
        nse = yah = None
        if sess is not None and nse_fail < 15:
            try:
                r = sess.get("https://www.nseindia.com/api/quote-equity", params={"symbol": s}, timeout=10)
                if r.status_code == 401 or r.status_code == 403:
                    sess.get("https://www.nseindia.com/", timeout=15)
                    r = sess.get("https://www.nseindia.com/api/quote-equity", params={"symbol": s}, timeout=10)
                ii = (r.json() or {}).get("industryInfo") or {}
                nse = ii.get("industry") or ii.get("basicIndustry")
                nse_ok += 1 if nse else 0
                nse_fail = 0 if nse else nse_fail + 1
            except Exception:  # noqa: BLE001
                nse_fail += 1
            time.sleep(0.3)
        if not nse:
            try:
                import yfinance as yf
                yah = (yf.Ticker(s + ".NS").info or {}).get("industry")
            except Exception:  # noqa: BLE001
                yah = None
        prev = cache.loc[s] if s in cache.index else None
        cache.loc[s] = [nse or (prev["nse"] if prev is not None else None),
                        yah or (prev["yahoo"] if prev is not None else None), today]
        done += 1
    if todo:
        print(f"  fine industry: fetched {done} ({nse_ok} from NSE) in {time.time() - t0:.0f}s")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cache.reset_index().rename(columns={"index": "symbol"})[cols].to_csv(path, index=False)
    sub = cache.reindex([s for s in symbols if s in cache.index])
    n = max(1, len(symbols))
    nse_cov, yah_cov = sub["nse"].notna().sum() / n, sub["yahoo"].notna().sum() / n
    # one naming scheme only: NSE when it covers most stocks, else Yahoo
    if nse_cov >= 0.6:
        col, src = "nse", "NSE"
    elif yah_cov >= 0.6:
        col, src = "yahoo", "Yahoo"
    else:
        print(f"  fine industry coverage still low (NSE {nse_cov:.0%}, Yahoo {yah_cov:.0%}) - will fill over next runs")
        return {}, None
    m = {s: str(v) for s, v in sub[col].items() if isinstance(v, str) and v.strip()}
    print(f"  fine industry groups from {src}: {len(m)} stocks, {len(set(m.values()))} groups")
    return m, src


POS_SETUPS = ("Base breakout", "Near 52W high", "Weekly uptrend")


def load_universe():
    """symbol -> industry for the Nifty 500 (repo file first, then niftyindices.com, then built-in lists)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for f in (UNIVERSE_FILE, os.path.join(here, UNIVERSE_FILE)):
        if os.path.exists(f):
            u = pd.read_csv(f)
            return dict(zip(u.symbol, u.industry))
    try:
        import requests
        r = requests.get(NIFTY500_URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        u = pd.read_csv(io.StringIO(r.text))
        return dict(zip(u["Symbol"], u["Industry"]))
    except Exception as e:  # last resort: the hand-made sector lists
        print(f"  Nifty 500 list not found ({e}); using built-in sector lists")
        return {s: sec for sec, syms in SECTOR_STOCKS.items() for s in syms}


def ew_index(closes):
    r = closes.pct_change().clip(-0.5, 0.5)
    return 100 * (1 + r.mean(axis=1).fillna(0)).cumprod()


def pivot_state(h, l, c, n=5):
    """5-bar structure pivots, confirmed n bars later (same as the backtest).
    Returns today's break-of-structure flag, the 'near breakout' flag and the levels."""
    h, l, c = h.values, l.values, c.values
    phs, pls, used, bos_today = [], [], None, False
    for t in range(len(c)):
        i = t - n
        if i - n >= 0:
            wh, wl = h[i - n:t + 1], l[i - n:t + 1]
            if h[i] == wh.max() and (wh == h[i]).sum() == 1:
                phs.append(h[i])
            if l[i] == wl.min() and (wl == l[i]).sum() == 1:
                pls.append(l[i])
        bos_today = False
        if len(phs) >= 2 and len(pls) >= 2:
            ph = phs[-1]
            if pls[-1] > pls[-2] and phs[-1] > phs[-2] and c[t] > ph and used != ph:
                used, bos_today = ph, True
    if len(phs) < 2 or len(pls) < 2:
        return None
    ph, pl, close = phs[-1], pls[-1], c[-1]
    uptrend = phs[-1] > phs[-2] and pls[-1] > pls[-2]
    stop = max(pl * 0.995, close * 0.88)
    if close - stop < close * 0.03:
        stop = close * 0.97
    return {"bos": bos_today, "near": bool(uptrend and not bos_today and ph * 0.97 <= close <= ph),
            "uptrend": bool(uptrend), "ph": ph, "pl": pl, "stop": stop}


def minervini_screen(h, l, c):
    """Minervini weekly screen (user's checklist) for each bar. Returns a bool Series."""
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    hi52, lo52 = h.rolling(252, min_periods=200).max(), l.rolling(252, min_periods=200).min()
    rising = (s200 > s200.shift(21)) & (s200.shift(21) > s200.shift(42)) & (s200.shift(42) > s200.shift(63))
    newhigh = (h >= hi52).astype(int).rolling(126).max() == 1
    return ((c >= 0.75 * hi52) & (c >= 30) & rising & (s50 > s200) & (c > s200) & (c >= 2 * lo52) & newhigh).fillna(False)


def vcp_state(df, n=3, maxbase=60, minbase=15, last=0.15):
    """Minervini VCP as back-tested (2016-2026): weekly screen + 2+ shrinking contractions inside a 15-60 day base,
    last contraction <= 15% on drying volume. Returns the buy-stop for TOMORROW (or None)."""
    h, l, c, vol = df["High"], df["Low"], df["Close"], df["Volume"]
    N = len(c)
    if N < 270:
        return None
    t = N - 1
    scr = minervini_screen(h, l, c)
    # the screen of the last completed week is the one valid for tomorrow
    d = c.index[t]
    if d.weekday() == 4:
        ok = bool(scr.iloc[t])
    else:
        prev = scr[c.index.to_period("W") < d.to_period("W")]
        ok = bool(prev.iloc[-1]) if len(prev) else False
    if not ok:
        return None
    hh, ll = h.values, l.values
    seg = hh[t - maxbase:t + 1]
    if np.isnan(seg).any():
        return None
    b0 = t - maxbase + int(np.argmax(seg))
    if t - b0 < minbase:
        return None

    def is_sh(i):
        w = hh[i - n:i + n + 1]
        return len(w) == 2 * n + 1 and hh[i] == w.max() and (w == hh[i]).sum() == 1

    def is_sl(i):
        w = ll[i - n:i + n + 1]
        return len(w) == 2 * n + 1 and ll[i] == w.min() and (w == ll[i]).sum() == 1
    seq = [("H", b0, hh[b0])]
    for i in range(b0 + 1, t - n + 1):
        if is_sl(i):
            if seq[-1][0] == "L":
                if ll[i] < seq[-1][2]:
                    seq[-1] = ("L", i, ll[i])
            else:
                seq.append(("L", i, ll[i]))
        if is_sh(i):
            if seq[-1][0] == "H":
                if hh[i] > seq[-1][2] and seq[-1][1] != b0:
                    seq[-1] = ("H", i, hh[i])
            else:
                seq.append(("H", i, hh[i]))
    cons = [(1 - seq[k + 1][2] / seq[k][2], seq[k][1], seq[k + 1][1])
            for k in range(len(seq) - 1) if seq[k][0] == "H" and seq[k + 1][0] == "L"]
    if len(cons) < 2 or seq[-1][0] != "H":
        return None
    dd = [x[0] for x in cons]
    if dd[-1] > last or any(dd[i + 1] >= dd[i] for i in range(len(dd) - 1)):
        return None
    piv = float(seq[-1][2])
    if c.iloc[t] >= piv:
        return None
    s0, s1 = cons[-1][1], cons[-1][2]
    v50 = vol.rolling(50).mean().iloc[t]
    if not (np.nanmean(vol.values[s0:s1 + 1]) < v50):
        return None
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(20).mean().iloc[t])
    level = piv * 1.001
    stop = level - min(2 * atr, 0.10 * level)
    return {"pivot": round(piv, 2), "level": round(level, 2), "atr": round(atr, 2), "stop": round(stop, 2),
            "cons": [round(x * 100, 1) for x in dd], "base": int(t - b0)}


def wedge_pop(df):
    """Oliver Kell 'Wedge Pop' as back-tested: 3+ of the last 5 closes below the 10 & 20 EMA, EMAs within 1.5%,
    today closes above both on 1.3x volume, 20 EMA above 50 EMA. Stop: 5-day low -0.5%."""
    h, l, c, vol = df["High"], df["Low"], df["Close"], df["Volume"]
    if len(c) < 60:
        return None
    e10, e20, e50 = ema(c, 10), ema(c, 20), ema(c, 50)
    below = ((c < e10) & (c < e20)).astype(int).rolling(5).sum() >= 3
    v20 = vol.rolling(20).mean().shift(1)
    ok = (below.iloc[-2] and abs(e10.iloc[-1] - e20.iloc[-1]) / e20.iloc[-1] < 0.015 and c.iloc[-1] > e10.iloc[-1]
          and c.iloc[-1] > e20.iloc[-1] and vol.iloc[-1] >= 1.3 * v20.iloc[-1] and e20.iloc[-1] > e50.iloc[-1])
    if not ok:
        return None
    stop = float(l.iloc[-5:].min()) * 0.995
    return {"stop": round(stop, 2), "e10": round(float(e10.iloc[-1]), 2), "e20": round(float(e20.iloc[-1]), 2)}


def trend_template(h, l, c):
    """Minervini trend template on daily data (all 5 points). Needs ~270 days of history."""
    if len(c) < 270:
        return False
    s50, s150, s200 = (c.rolling(n).mean() for n in (50, 150, 200))
    cl = c.iloc[-1]
    lo52, hi52 = l.iloc[-252:].min(), h.iloc[-252:].max()
    return bool(cl > s50.iloc[-1] and cl > s150.iloc[-1] and cl > s200.iloc[-1]
                and s50.iloc[-1] > s150.iloc[-1] > s200.iloc[-1] and s200.iloc[-1] > s200.iloc[-22]
                and cl >= 0.75 * hi52 and cl >= 1.30 * lo52)


MKT_LABELS = ("Broad strength", "Healthy, improving", "Mixed", "Soft", "Broad weakness")


def market_read(p50, chg5, h1, l1):
    """One word for the day's market, from % above 50 DMA, its 5-day change and 1-month highs vs lows."""
    if p50 >= 50 and h1 >= 2 * max(l1, 1):
        return MKT_LABELS[0]
    if p50 < 30 and l1 >= 2 * max(h1, 1):
        return MKT_LABELS[4]
    if l1 > h1:
        return MKT_LABELS[3]
    if chg5 >= 3:
        return MKT_LABELS[1]
    return MKT_LABELS[2]


def market_strength(closes, p50, period="2y", days=260, p20=None, highs=None, lows=None):
    """Daily market-strength history: % above 20/50 DMA, fresh 1M / 6M / 52W highs and lows (a stock counts
    when its day's high/low goes past the extreme of the previous N sessions), monthly thrust, a one-word read."""
    hi_ = closes if highs is None else highs.reindex_like(closes)
    lo_ = closes if lows is None else lows.reindex_like(closes)

    def count(win, hi):
        if hi:
            prev = hi_.shift(1).rolling(win, min_periods=win).max(); x = hi_ > prev
        else:
            prev = lo_.shift(1).rolling(win, min_periods=win).min(); x = lo_ < prev
        return x.sum(axis=1).where(prev.notna().sum(axis=1) > 0)
    h1, l1, h6, l6, h52, l52 = (count(21, True), count(21, False), count(126, True), count(126, False),
                                count(252, True), count(252, False))
    m20 = closes / closes.shift(20) - 1
    thrust = ((m20 >= 0.25).sum(axis=1) - (m20 <= -0.25).sum(axis=1)).where(m20.notna().sum(axis=1) > 0)
    chg5 = p50 - p50.shift(5)
    if p20 is None:
        p20 = p50
    df = pd.DataFrame({"p20": p20, "p50": p50, "c5": chg5, "h1": h1, "l1": l1, "h6": h6, "l6": l6,
                       "h52": h52, "l52": l52, "th": thrust})
    df = df.dropna(subset=["p20", "p50", "c5", "h1", "l1", "h6", "l6", "th"]).tail(days)
    iv = lambda v: None if pd.isna(v) else int(v)
    rows = [{"d": f"{d:%Y-%m-%d}", "p20": round(float(r.p20)), "p50": round(float(r.p50)), "h1": int(r.h1), "l1": int(r.l1),
             "h6": int(r.h6), "l6": int(r.l6), "h52": iv(r.h52), "l52": iv(r.l52), "th": int(r.th),
             "r": MKT_LABELS.index(market_read(r.p50, r.c5, r.h1, r.l1))}
            for d, r in df.iterrows()]
    head = {}
    try:
        import yfinance as yf
        nd = yf.download(BENCHMARK[1], period=period, interval="1d", auto_adjust=True, progress=False)
        nc = nd["Close"]
        nc = (nc.iloc[:, 0] if isinstance(nc, pd.DataFrame) else nc).dropna()
        nc = drop_live_bar(nc.to_frame()).iloc[:, 0]
        head = {"n50": round(pct(nc.iloc[-1], nc.rolling(50).mean().iloc[-1]), 1),
                "nHi": round(pct(nc.iloc[-1], nc.tail(252).max()), 1)}
    except Exception as e:  # noqa: BLE001
        print(f"  Nifty level for market strength skipped: {e}")
    return rows, head


def rs_rating(closes, uni):
    """IBD-style RS rating 1-99 inside our Nifty 500 universe: 1-year performance with the latest
    3 months counted twice (2*C/C63 + C/C126 + C/C189 + C/C252), then a percentile rank."""
    c = closes.ffill()
    if len(c) < 253:
        return []
    last = c.iloc[-1]
    perf = 2 * last / c.iloc[-64] + last / c.iloc[-127] + last / c.iloc[-190] + last / c.iloc[-253]
    perf = perf[c.iloc[-253:].notna().all()].dropna()
    rank = (perf.rank(pct=True) * 98 + 1).round().clip(1, 99).astype(int)
    return sorted(({"s": s, "r": int(r), "ind": uni.get(s, "Other")} for s, r in rank.items()), key=lambda x: (-x["r"], x["s"]))


def industry_themes(closes, highs, uni, lag=5, min_n=5):
    """Rank every industry group (>= min_n stocks) on today's strength and 5 sessions ago:
    score = 0.4 * median RS rating + 0.3 * % above 50 DMA + 0.3 * % within 5% of the 52-week high."""
    c = closes.ffill()
    hi = (highs.reindex_like(c) if highs is not None else c).ffill()
    if len(c) < 260 + lag:
        return []
    def snap(k):                                    # k sessions back
        cc = c.iloc[: len(c) - k]; hh = hi.iloc[: len(hi) - k]
        last = cc.iloc[-1]
        perf = 2 * last / cc.iloc[-64] + last / cc.iloc[-127] + last / cc.iloc[-190] + last / cc.iloc[-253]
        rs = perf.rank(pct=True) * 98 + 1
        above = last > cc.tail(50).mean()
        near = last >= 0.95 * hh.tail(252).max()
        return rs, above, near
    now, ago = snap(0), snap(lag)
    ind = pd.Series({s: uni.get(s, "Other") for s in c.columns})
    ew = c.pct_change().fillna(0)
    rows = []
    for g, members in ind.groupby(ind).groups.items():
        m = [s for s in members if s in now[0].index and not np.isnan(now[0][s])]
        if len(m) < min_n or g in ("Other", "", None):
            continue
        def stats(sn):
            rs, ab, nr = sn
            mm = [s for s in m if not np.isnan(rs.get(s, np.nan))]
            return float(rs[mm].median()), float(ab[mm].mean() * 100), float(nr[mm].mean() * 100)
        rs1, ab1, nr1 = stats(now); rs0, ab0, nr0 = stats(ago)
        idx = (1 + ew[m].mean(axis=1)).cumprod()
        steam = "Holding" if idx.iloc[-1] >= idx.ewm(span=10, adjust=False).mean().iloc[-1] else "Fading"
        rows.append({"g": str(g), "n": len(m), "rs": round(rs1), "ab": round(ab1), "abd": round(ab1 - ab0), "nr": round(nr1),
                     "nrd": round(nr1 - nr0), "sc": 0.4 * rs1 + 0.3 * ab1 + 0.3 * nr1, "sc0": 0.4 * rs0 + 0.3 * ab0 + 0.3 * nr0,
                     "steam": steam, "top": [x for x in now[0][m].sort_values(ascending=False).index[:4]]})
    if not rows:
        return []
    for key, rk in (("sc", "rk"), ("sc0", "rk0")):
        for i, r in enumerate(sorted(rows, key=lambda r: -r[key]), 1):
            r[rk] = i
    N = len(rows)
    jump = max(3, N // 10)                          # 3 ranks for ~20 groups, 5 for ~50
    for r in rows:
        up = r["rk0"] - r["rk"]
        if up <= -jump or r["abd"] <= -10:
            r["v"] = "Weakening"
        elif up >= jump or r["abd"] >= 10:
            r["v"] = "Improving"
        elif r["rk"] <= 5:
            r["v"] = "Leading"
        elif r["rk"] > N - 5:
            r["v"] = "Lagging"
        else:
            r["v"] = "Steady"
        r.pop("sc"); r.pop("sc0")
    return sorted(rows, key=lambda r: r["rk"])


def strategy_signals(period="2y"):
    """Daily screen for the two back-tested strategies on the Nifty 500."""
    uni = load_universe()
    print(f"\nDaily strategy screen: {len(uni)} Nifty 500 stocks")
    data = fetch_stocks(list(uni), period)
    if len(data) < 50:
        print("  too few stocks downloaded - strategy screen skipped")
        return None
    closes = pd.DataFrame({s: d["Close"] for s, d in data.items()}).sort_index()
    bench = ew_index(closes)

    def pct_above(n):
        sma = closes.rolling(n).mean()
        return (closes > sma).sum(axis=1) / sma.notna().sum(axis=1) * 100

    p20, p50, p200 = pct_above(20), pct_above(50), pct_above(200)
    # RS rating + market strength on the wider Nifty Total Market list (strategies stay on the Nifty 500)
    wide = load_wide_universe(uni)
    wdata = dict(data)
    extra = [s for s in wide if s not in wdata]
    if extra:
        try:
            wdata.update(fetch_stocks(extra, period))
        except Exception as e:  # noqa: BLE001
            print(f"  extra stocks skipped: {e}")
    wcl = pd.DataFrame({s: d["Close"] for s, d in wdata.items()}).sort_index()
    whi = pd.DataFrame({s: d["High"] for s, d in wdata.items() if "High" in d}).sort_index()
    wlo = pd.DataFrame({s: d["Low"] for s, d in wdata.items() if "Low" in d}).sort_index()

    def wabove(n):
        sma = wcl.rolling(n).mean()
        return (wcl > sma).sum(axis=1) / sma.notna().sum(axis=1) * 100
    mkt, mhead = market_strength(wcl, wabove(50), period, days=500, p20=wabove(20), highs=whi, lows=wlo)
    rsr = rs_rating(wcl, wide)
    try:
        themes = industry_themes(wcl, whi, wide)
    except Exception as e:  # noqa: BLE001
        print(f"  industry themes skipped: {e}"); themes = []
    themes_fine, fine_src = [], None
    try:
        fine, fine_src = load_fine_industries(list(wcl.columns))
        if fine:
            themes_fine = industry_themes(wcl, whi, fine, min_n=4)
    except Exception as e:  # noqa: BLE001
        print(f"  fine industry themes skipped: {e}")

    # industry rotation on equal-weight industry indices (as in the backtest)
    groups = {}
    for s in closes.columns:
        groups.setdefault(uni.get(s, "Other"), []).append(s)
    ind_idx = {k: ew_index(closes[v]) for k, v in groups.items() if len(v) >= 3}
    daily = pd.DataFrame(ind_idx)
    daily[BENCHMARK[0]] = bench
    itab, _, _ = analyse(daily)
    iq = itab.set_index("Sector")
    scan_ind = {k for k, r in iq.iterrows() if r["Signal"].startswith(SCAN_SIGNALS)}

    piv, watch, pos, exits, vcp, wp = [], [], [], {}, [], []
    for sym, df in data.items():
        try:
            c, h, l = df["Close"], df["High"], df["Low"]
            e50 = ema(c, 50).iloc[-1]
            exits[sym] = [round(float(c.iloc[-1]), 2), round(float(e50), 2), round(float(ema(c, 10).iloc[-1]), 2),
                          round(float(ema(c, 20).iloc[-1]), 2), round(float(c.rolling(50).mean().iloc[-1]), 2)]
            b = bench.reindex(c.index).ffill()
            rs3m = pct(c.iloc[-1], c.iloc[-64]) - pct(b.iloc[-1], b.iloc[-64])
            ind = uni.get(sym, "Other")
            ps = pivot_state(h, l, c)
            close = float(c.iloc[-1])
            if ps and ps["bos"]:
                piv.append({"s": sym, "ind": ind, "close": round(close, 2), "ph": round(ps["ph"], 2),
                            "stop": round(ps["stop"], 2), "risk": round((close - ps["stop"]) / close * 100, 1),
                            "rs": round(rs3m, 1), "e50": round(float(e50), 2),
                            "tt": trend_template(h, l, c)})
            elif ps and ps["near"]:
                watch.append({"s": sym, "ind": ind, "close": round(close, 2), "ph": round(ps["ph"], 2),
                              "dist": round((ps["ph"] / close - 1) * 100, 1), "rs": round(rs3m, 1)})
            if "Volume" in df:
                vs = vcp_state(df)
                if vs:
                    vcp.append({"s": sym, "ind": ind, "close": round(close, 2), "rs": round(rs3m, 1), **vs,
                                "risk": round((vs["level"] - vs["stop"]) / vs["level"] * 100, 1)})
                wps = wedge_pop(df)
                if wps and 0.01 <= (close - wps["stop"]) / close <= 0.15:
                    wp.append({"s": sym, "ind": ind, "close": round(close, 2), "rs": round(rs3m, 1), **wps,
                               "risk": round((close - wps["stop"]) / close * 100, 1)})
            if ind in scan_ind and ind in ind_idx:
                m = analyse_stock(df, ind_idx[ind], bench, iq.loc[ind, "Quadrant"])
                if m["Positional score"] >= 75 and m["Positional setup"] in POS_SETUPS:
                    stop = m["Positional stop"]
                    pos.append({"s": sym, "ind": ind, "close": round(close, 2), "score": m["Positional score"],
                                "setup": m["Positional setup"], "stop": round(stop, 2),
                                "risk": round((close - stop) / close * 100, 1), "rs": round(rs3m, 1),
                                "e50": round(float(e50), 2)})
        except Exception as e:
            print(f"  {sym}: skipped ({e})")
    piv.sort(key=lambda x: (not x["tt"], -x["rs"]))
    pos.sort(key=lambda x: (-x["score"], -x["rs"]))
    watch.sort(key=lambda x: x["dist"])
    vcp.sort(key=lambda x: -x["rs"])
    wp.sort(key=lambda x: -x["rs"])
    hist = pd.DataFrame({"p20": p20, "p50": p50, "p200": p200}).dropna().tail(260)
    out = {
        "asOf": f"{closes.index[-1]:%d %b %Y}",
        "n": int(closes.shape[1]),
        "breadth": {"p20": round(float(p20.iloc[-1]), 1), "p50": round(float(p50.iloc[-1]), 1),
                    "p200": round(float(p200.iloc[-1]), 1)},
        "hist": [{"d": f"{d:%Y-%m-%d}", "p20": round(r.p20, 1), "p50": round(r.p50, 1), "p200": round(r.p200, 1)}
                 for d, r in hist.iterrows()],
        "pivotOn": bool(p200.iloc[-1] >= 50), "posOn": bool(p20.iloc[-1] >= 50),
        "mkt": mkt, "mhead": mhead, "rsr": rsr, "themes": themes, "themesFine": themes_fine, "fineSrc": fine_src, "wideN": int(wcl.shape[1]),
        "pivot": piv, "pos": pos, "watch": watch[:40], "exits": exits, "vcp": vcp, "wp": wp,
        "industries": [{"ind": k, "q": r["Quadrant"], "sig": r["Signal"]} for k, r in iq.iterrows()],
    }
    print(f"  breadth 20/50/200 DMA: {out['breadth']}  | pivot signals {len(piv)} ({'ON' if out['pivotOn'] else 'OFF'})"
          f" | positional signals {len(pos)} ({'ON' if out['posOn'] else 'OFF'}) | watchlist {len(watch)}"
          f" | VCP buy-stops {len(vcp)} | wedge pops {len(wp)}")
    return out


def html_report(table, fig, as_of, full_stocks=None, top_n=5, strat=None):
    import json
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    stocks = full_stocks if full_stocks is not None and not full_stocks.empty else pd.DataFrame()
    data = {
        "asOf": f"{as_of:%d %b %Y}",
        "generated": f"{datetime.now():%d %b %Y, %I:%M %p}",
        "top": int(top_n),
        "sectors": json.loads(table.to_json(orient="records")),
        "stocks": json.loads(stocks.to_json(orient="records")) if not stocks.empty else [],
        "chart": base64.b64encode(buf.getvalue()).decode(),
        "strat": strat,
    }
    payload = json.dumps(data).replace("</", "<\\/")
    return APP_TEMPLATE.replace("__DATA__", payload)



# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="NSE sector rotation screener vs Nifty 50")
    ap.add_argument("--window", type=int, default=10, help="RRG z-score window in weeks (default 10)")
    ap.add_argument("--tail", type=int, default=6, help="weeks of tail on the RRG chart (default 6)")
    ap.add_argument("--period", default="2y", help="history to download (default 2y)")
    ap.add_argument("--out", default="sector_rotation_output", help="output folder")
    ap.add_argument("--top", type=int, default=5, help="top stocks to show per sector (default 5)")
    ap.add_argument("--all-sectors", action="store_true", help="scan stocks of every sector, not only rotating ones")
    ap.add_argument("--no-stocks", action="store_true", help="sector rotation only, skip stock scan")
    ap.add_argument("--no-signals", action="store_true", help="skip the daily Nifty 500 strategy screen")
    args = ap.parse_args()

    daily = fetch_prices(args.period)
    table, tails, as_of = analyse(daily, args.window, args.tail)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(f"\nSector rotation vs Nifty 50 — as of {as_of:%d %b %Y}\n")
    print(table[["Sector", "Quadrant", "Signal", "Score", "RS-Ratio", "RS-Mom",
                 "Heading°", "Rel 1M %", "Rel 3M %", "Fresh rotation"]].to_string())

    full_stocks = top_stocks = None
    if not args.no_stocks:
        target = table if args.all_sectors else table[table["Signal"].str.startswith(SCAN_SIGNALS)]
        syms = [s for sec in target["Sector"] for s in SECTOR_STOCKS.get(sec, [])]
        if syms:
            stock_data = fetch_stocks(syms, args.period)
            full_stocks, top_stocks = analyse_stocks(daily, table, stock_data, args.top, args.all_sectors)
        if top_stocks is not None and not top_stocks.empty:
            print(f"\nTop {args.top} stocks in rotating sectors\n")
            for sec, grp in top_stocks.groupby("Sector", sort=False):
                print(f"--- {sec}  [{grp['Sector signal'].iloc[0]}]")
                print(grp[["Stock", "Score", "Setup", "Close", "Swing score", "Swing setup",
                           "Positional score", "Positional setup", "RSI", "ADX", "Supertrend"]]
                      .to_string(index=False))
                print()
        else:
            print("\nNo rotating sectors with stock lists — stock scan skipped.")

    os.makedirs(args.out, exist_ok=True)
    fig = rrg_chart(tails, table, as_of)
    fig.savefig(os.path.join(args.out, "rrg_chart.png"), dpi=130)
    table.to_csv(os.path.join(args.out, "sector_rotation.csv"))
    if full_stocks is not None and not full_stocks.empty:
        full_stocks.to_csv(os.path.join(args.out, "stock_screener.csv"), index=False)
    strat = None
    if not args.no_signals:
        try:
            strat = strategy_signals(args.period)
        except Exception as e:      # the rest of the app still builds if this fails
            print(f"Strategy screen failed: {e}")
        if strat:
            with open(os.path.join(args.out, "signals.json"), "w", encoding="utf-8") as f:
                import json
                json.dump(strat, f)
    page = html_report(table, fig, as_of, full_stocks, args.top, strat)
    for name in ("sector_rotation_report.html", "index.html"):
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            f.write(page)
    make_icons(args.out)
    if os.environ.get("GITHUB_ACTIONS"):      # website build: put app icon + manifest next to index.html
        os.makedirs("docs", exist_ok=True)
        make_icons("docs")
    print(f"\nSaved report, CSVs and chart to {os.path.abspath(args.out)}  (open sector_rotation_report.html)")


if __name__ == "__main__":
    main()
