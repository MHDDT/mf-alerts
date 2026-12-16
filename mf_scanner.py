#!/usr/bin/env python3
"""
Mother & Fetus alert scanner.

Alert fires when, on the LAST CLOSED candle of a timeframe:
    mother = candle[-3]
    fetus  = candle[-2]  -> completely inside mother (high < mother high, low > mother low)
                            and (optional, default ON) same colour as mother (doji allowed)
    next   = candle[-1]  -> same colour as the mother      <-- the alert trigger

Data: Yahoo Finance chart API (free, no key). 4h is built from 1h candles.
Alerts: printed, and sent to Telegram if TG_TOKEN and TG_CHAT env vars are set.
Run every 15 minutes, e.g. cron:  */15 * * * *  python3 /path/mf_scanner.py
"""
import argparse, json, os, sys, time
from pathlib import Path

import pandas as pd
import requests

SYMBOLS = {
    # forex majors
    "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDJPY": "USDJPY=X", "USDCHF": "USDCHF=X",
    "AUDUSD": "AUDUSD=X", "USDCAD": "USDCAD=X", "NZDUSD": "NZDUSD=X",
    # metals (futures)
    "GOLD": "GC=F", "SILVER": "SI=F",
    # crypto
    "BTC": "BTC-USD", "ETH": "ETH-USD", "BNB": "BNB-USD", "SOL": "SOL-USD",
    "XRP": "XRP-USD", "ADA": "ADA-USD", "DOGE": "DOGE-USD",
}

# name -> (yahoo interval, yahoo range, resample rule or None, candle length in seconds)
TIMEFRAMES = {
    "15m": ("15m", "5d", None, 900),
    "30m": ("30m", "5d", None, 1800),
    "1h":  ("60m", "10d", None, 3600),
    "4h":  ("60m", "30d", "4h", 14400),
    "1d":  ("1d", "6mo", None, 86400),
}

STATE_FILE = Path(os.environ.get("MF_STATE", Path(__file__).with_name("mf_state.json")))


def fetch(ticker, interval, rng):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    r = requests.get(url, params={"interval": interval, "range": rng},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"]},
                      index=pd.to_datetime(res["timestamp"], unit="s", utc=True)).dropna()
    return df


def closed_only(df, seconds, now=None):
    """Drop the candle that is still forming."""
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    if len(df) and df.index[-1] + pd.Timedelta(seconds=seconds) > now:
        df = df.iloc[:-1]
    return df


def detect(df, need_fetus_colour=True):
    """Return dict about the pattern on the last three CLOSED candles, or None."""
    if len(df) < 3:
        return None
    m, f, c = df.iloc[-3], df.iloc[-2], df.iloc[-1]
    for dirn in ("bearish", "bullish"):
        up = dirn == "bullish"
        m_ok = m.close > m.open if up else m.close < m.open
        f_col = f.close >= f.open if up else f.close <= f.open       # doji counts
        c_ok = c.close > c.open if up else c.close < c.open
        inside = f.high < m.high and f.low > m.low
        if m_ok and inside and c_ok and (f_col or not need_fetus_colour):
            return {"dir": dirn, "mother_high": m.high, "mother_low": m.low,
                    "fetus_high": f.high, "fetus_low": f.low,
                    "fetus_mid": (f.high + f.low) / 2, "mother_mid": (m.high + m.low) / 2,
                    "time": df.index[-1]}
    return None


def load_state():
    try:
        return json.loads(STATE_FILE.read_text())
    except Exception:
        return {}


def notify(text):
    print(text, flush=True)
    tok, chat = os.environ.get("TG_TOKEN"), os.environ.get("TG_CHAT")
    if tok and chat:
        try:
            requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": text}, timeout=15)
        except Exception as e:
            print("telegram error:", e, file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="*", default=list(TIMEFRAMES), choices=list(TIMEFRAMES))
    ap.add_argument("--symbols", nargs="*", default=list(SYMBOLS))
    ap.add_argument("--any-fetus-colour", action="store_true", help="do not require fetus = mother colour")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--loop", action="store_true", help="stay running; scan 20s after every 15-minute mark")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.loop:
        while True:
            now = time.time()
            time.sleep((900 - now % 900) + 20)      # wait for the next :00/:15/:30/:45 close + 20s
            try:
                scan(a)
            except Exception as e:
                print("scan error:", e, file=sys.stderr)
    scan(a)


def scan(a):
    state, hits = load_state(), 0
    for name in a.symbols:
        for tf in a.tf:
            interval, rng, rule, secs = TIMEFRAMES[tf]
            try:
                df = fetch(SYMBOLS[name], interval, rng)
                if rule:
                    df = df.resample(rule, origin="start_day").agg(
                        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
                df = closed_only(df, secs)
                p = detect(df, not a.any_fetus_colour)
            except Exception as e:
                print(f"[skip] {name} {tf}: {e}", file=sys.stderr)
                continue
            if not p:
                continue
            key = f"{name}|{tf}"
            stamp = str(p["time"])
            if state.get(key) == stamp:
                continue
            state[key] = stamp
            hits += 1
            side = "SELL side (red mother)" if p["dir"] == "bearish" else "BUY side (green mother)"
            notify(f"MOTHER-FETUS: {name} {tf} - candle after fetus closed {p['dir']} like the mother\n"
                   f"{side}\nmother {p['mother_low']:.5g}-{p['mother_high']:.5g} | "
                   f"mother 50%: {p['mother_mid']:.5g} | fetus 50%: {p['fetus_mid']:.5g}\n"
                   f"candle closed (UTC): {stamp}")
            time.sleep(0.2)
    STATE_FILE.write_text(json.dumps(state))
    print(f"done, {hits} new alert(s)")


def selftest():
    idx = pd.date_range("2026-01-01", periods=5, freq="15min", tz="UTC")
    def frame(rows):
        return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx[:len(rows)])
    # bearish: red mother, small red fetus inside, red candle after -> alert
    ok = frame([(10, 10.2, 9.0, 9.1), (9.7, 9.8, 9.5, 9.6), (9.6, 9.6, 8.9, 9.0)])
    assert detect(ok)["dir"] == "bearish"
    # candle after fetus is green -> no alert
    assert detect(frame([(10, 10.2, 9.0, 9.1), (9.7, 9.8, 9.5, 9.6), (9.0, 9.7, 8.9, 9.6)])) is None
    # fetus wick pokes out of mother -> no alert
    assert detect(frame([(10, 10.2, 9.0, 9.1), (9.7, 10.3, 9.5, 9.6), (9.6, 9.6, 8.9, 9.0)])) is None
    # fetus green inside red mother: blocked by default, allowed with flag
    g = frame([(10, 10.2, 9.0, 9.1), (9.5, 9.8, 9.4, 9.7), (9.6, 9.6, 8.9, 9.0)])
    assert detect(g) is None and detect(g, need_fetus_colour=False)["dir"] == "bearish"
    # bullish mirror
    assert detect(frame([(9.1, 10.2, 9.0, 10), (9.6, 9.8, 9.5, 9.7), (9.7, 10.4, 9.7, 10.3)]))["dir"] == "bullish"
    # forming candle is dropped
    now = idx[2] + pd.Timedelta(minutes=5)
    assert len(closed_only(ok, 900, now)) == 2
    print("selftest passed")


if __name__ == "__main__":
    main()
