#!/usr/bin/env python3
"""
Mother & Fetus alert scanner.

Alert fires when, on the LAST CLOSED candle of a timeframe:
    mother = candle[-3]
    fetus  = candle[-2]  -> completely inside mother (high < mother high, low > mother low)
                            and (optional, default ON) same colour as mother (doji allowed)
    next   = candle[-1]  -> same colour as the mother      <-- the alert trigger

Data: Yahoo Finance chart API (free, no key). 4h is built from 1h candles.
Metals: COMEX futures (GC=F, SI=F) first, then spot (XAUUSD=X, XAGUSD=X) if futures fail.
Alerts: Telegram. TG_TOKEN and TG_CHAT are required.
Run every 15 minutes, or run `python mf_scanner.py --loop` on an always-on machine.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import pandas as pd

# name -> Yahoo tickers, in preference order. Metals fall back from futures to spot.
SYMBOLS: dict[str, tuple[str, ...]] = {
    # forex majors
    "EURUSD": ("EURUSD=X",),
    "GBPUSD": ("GBPUSD=X",),
    "USDJPY": ("USDJPY=X",),
    "USDCHF": ("USDCHF=X",),
    "AUDUSD": ("AUDUSD=X",),
    "USDCAD": ("USDCAD=X",),
    "NZDUSD": ("NZDUSD=X",),
    # metals: futures preferred, spot fallback
    "GOLD": ("GC=F", "XAUUSD=X"),
    "SILVER": ("SI=F", "XAGUSD=X"),
    # crypto
    "BTC": ("BTC-USD",),
    "ETH": ("ETH-USD",),
    "BNB": ("BNB-USD",),
    "SOL": ("SOL-USD",),
    "XRP": ("XRP-USD",),
    "ADA": ("ADA-USD",),
    "DOGE": ("DOGE-USD",),
}

METAL_NAMES = {"GOLD", "SILVER"}
METALS_MODE = os.environ.get("MF_METALS", "auto").strip().lower()
if METALS_MODE not in {"auto", "futures", "spot"}:
    raise ValueError("MF_METALS must be one of: auto, futures, spot")

# name -> (Yahoo interval, Yahoo range, resample rule or None, candle length in seconds)
TIMEFRAMES: dict[str, tuple[str, str, str | None, int]] = {
    "15m": ("15m", "5d", None, 900),
    "30m": ("30m", "5d", None, 1800),
    "1h": ("60m", "10d", None, 3600),
    "4h": ("60m", "30d", "4h", 14400),
    "1d": ("1d", "6mo", None, 86400),
}

STATE_FILE = Path(os.environ.get("MF_STATE", Path(__file__).with_name("mf_state.json")))


def _get_json(url: str, timeout: int = 20) -> Any:
    request = Request(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def fetch(ticker: str, interval: str, rng: str) -> pd.DataFrame:
    params = urlencode({"interval": interval, "range": rng})
    ticker_path = quote(ticker, safe="=^.-")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker_path}?{params}"
    payload = _get_json(url)

    try:
        result = payload["chart"]["result"][0]
        timestamps = result["timestamp"]
        quote_data = result["indicators"]["quote"][0]
        frame = pd.DataFrame(
            {
                "open": quote_data["open"],
                "high": quote_data["high"],
                "low": quote_data["low"],
                "close": quote_data["close"],
            },
            index=pd.to_datetime(timestamps, unit="s", utc=True),
        )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError(f"unexpected Yahoo response for {ticker}") from exc

    frame = frame.dropna()
    if frame.empty:
        raise RuntimeError(f"no candles returned for {ticker}")
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def tickers_for(name: str) -> tuple[str, ...]:
    tickers = SYMBOLS[name]
    if name not in METAL_NAMES:
        return tickers
    if METALS_MODE == "futures":
        return tickers[:1]
    if METALS_MODE == "spot":
        return tickers[1:]
    return tickers


def fetch_symbol(name: str, interval: str, rng: str) -> tuple[pd.DataFrame, str]:
    """Fetch a symbol, falling back to spot for metals when futures fail."""
    tickers = tickers_for(name)
    last_error: Exception | None = None
    for ticker in tickers:
        try:
            frame = fetch(ticker, interval, rng)
            if ticker != tickers[0]:
                print(f"[fallback] {name}: using {ticker}", file=sys.stderr)
            return frame, ticker
        except Exception as exc:  # noqa: BLE001 - try the next source
            last_error = exc
            continue
    raise RuntimeError(f"{name}: all sources failed ({last_error})")


def closed_only(df: pd.DataFrame, seconds: int, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Drop the candle that is still forming."""
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    if len(df) and df.index[-1] + pd.Timedelta(seconds=seconds) > now:
        df = df.iloc[:-1]
    return df


def detect(df: pd.DataFrame, need_fetus_colour: bool = True) -> dict[str, Any] | None:
    """Return info about the pattern on the last three CLOSED candles, or None."""
    if len(df) < 3:
        return None
    mother, fetus, trigger = df.iloc[-3], df.iloc[-2], df.iloc[-1]
    for direction in ("bearish", "bullish"):
        up = direction == "bullish"
        mother_ok = mother.close > mother.open if up else mother.close < mother.open
        fetus_colour = fetus.close >= fetus.open if up else fetus.close <= fetus.open
        trigger_ok = trigger.close > trigger.open if up else trigger.close < trigger.open
        inside = fetus.high < mother.high and fetus.low > mother.low
        if mother_ok and inside and trigger_ok and (fetus_colour or not need_fetus_colour):
            return {
                "dir": direction,
                "mother_high": mother.high,
                "mother_low": mother.low,
                "fetus_high": fetus.high,
                "fetus_low": fetus.low,
                "fetus_mid": (fetus.high + fetus.low) / 2,
                "mother_mid": (mother.high + mother.low) / 2,
                "time": df.index[-1],
                "close": trigger.close,
            }
    return None


def load_state() -> dict[str, str]:
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def telegram_credentials() -> tuple[str, str]:
    token = os.environ.get("TG_TOKEN", "").strip()
    chat = os.environ.get("TG_CHAT", "").strip()
    if not token or not chat:
        raise RuntimeError("Telegram is not configured: set TG_TOKEN and TG_CHAT")
    return token, chat


def send_telegram(text: str, token: str, chat: str) -> None:
    data = urlencode(
        {
            "chat_id": chat,
            "text": text,
            "disable_web_page_preview": "true",
        }
    ).encode("utf-8")
    request = Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=20) as response:
            body = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Telegram HTTP {exc.code}: {body[:300]}") from exc
    except Exception as exc:  # noqa: BLE001 - avoid leaking the bot token in logs
        raise RuntimeError(f"Telegram request failed: {type(exc).__name__}") from exc

    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Telegram returned invalid JSON: {body[:200]}") from exc
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram rejected the message: {payload.get('description', body[:200])}")


def scan(args: argparse.Namespace) -> int:
    try:
        token, chat = telegram_credentials()
    except RuntimeError as exc:
        print(f"[config] {exc}", file=sys.stderr)
        return 2

    state = load_state()
    hits = 0
    data_ok = 0
    data_errors = 0
    send_errors = 0
    abort = False

    for name in args.symbols:
        for timeframe in args.tf:
            interval, rng, rule, seconds = TIMEFRAMES[timeframe]
            try:
                df, ticker = fetch_symbol(name, interval, rng)
                if rule:
                    df = (
                        df.resample(rule, origin="start_day")
                        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
                        .dropna()
                    )
                df = closed_only(df, seconds)
                pattern = detect(df, not args.any_fetus_colour)
                data_ok += 1
            except Exception as exc:  # noqa: BLE001 - keep scanning other symbols
                data_errors += 1
                print(f"[data-error] {name} {timeframe}: {exc}", file=sys.stderr)
                if data_ok == 0 and data_errors >= 8:
                    print("[data-error] too many consecutive failures, aborting scan", file=sys.stderr)
                    abort = True
                    break
                continue

            if not pattern:
                continue

            key = f"{name}|{timeframe}"
            stamp = str(pattern["time"])
            if state.get(key) == stamp:
                continue

            hits += 1
            side = "SELL side (red mother)" if pattern["dir"] == "bearish" else "BUY side (green mother)"
            message = (
                f"MOTHER-FETUS: {name} {timeframe} - candle after fetus closed {pattern['dir']} like the mother\n"
                f"{side}\n"
                f"mother {pattern['mother_low']:.5g}-{pattern['mother_high']:.5g} | "
                f"mother 50%: {pattern['mother_mid']:.5g} | fetus 50%: {pattern['fetus_mid']:.5g}\n"
                f"close: {pattern['close']:.5g} | source: {ticker}\n"
                f"candle closed (UTC): {stamp}"
            )
            print(message, flush=True)
            try:
                send_telegram(message, token, chat)
            except Exception as exc:  # noqa: BLE001 - do not mark an unsent alert as delivered
                send_errors += 1
                print(f"[telegram-error] {name} {timeframe}: {exc}", file=sys.stderr)
                continue

            state[key] = stamp
            time.sleep(0.25)

        if abort:
            break

    try:
        STATE_FILE.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    except OSError as exc:
        print(f"[state-error] {exc}", file=sys.stderr)
        send_errors += 1

    print(
        f"done: {hits} new alert(s), {data_errors} data error(s), {send_errors} delivery error(s)",
        flush=True,
    )
    if data_ok == 0:
        print("no market data was fetched successfully", file=sys.stderr)
        return 1
    if send_errors:
        return 1
    return 0


def selftest() -> int:
    idx = pd.date_range("2026-01-01", periods=5, freq="15min", tz="UTC")

    def frame(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
        return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx[: len(rows)])

    ok = frame([(10, 10.2, 9.0, 9.1), (9.7, 9.8, 9.5, 9.6), (9.6, 9.6, 8.9, 9.0)])
    assert detect(ok)["dir"] == "bearish"
    assert detect(frame([(10, 10.2, 9.0, 9.1), (9.7, 9.8, 9.5, 9.6), (9.0, 9.7, 8.9, 9.6)])) is None
    assert detect(frame([(10, 10.2, 9.0, 9.1), (9.7, 10.3, 9.5, 9.6), (9.6, 9.6, 8.9, 9.0)])) is None
    g = frame([(10, 10.2, 9.0, 9.1), (9.5, 9.8, 9.4, 9.7), (9.6, 9.6, 8.9, 9.0)])
    assert detect(g) is None and detect(g, need_fetus_colour=False)["dir"] == "bearish"
    assert detect(frame([(9.1, 10.2, 9.0, 10), (9.6, 9.8, 9.5, 9.7), (9.7, 10.4, 9.7, 10.3)]))["dir"] == "bullish"
    now = idx[2] + pd.Timedelta(minutes=5)
    assert len(closed_only(ok, 900, now)) == 2
    assert tickers_for("GOLD") == ("GC=F", "XAUUSD=X")
    print("selftest passed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Mother-fetus market alert scanner")
    parser.add_argument("--tf", nargs="+", default=list(TIMEFRAMES), choices=list(TIMEFRAMES))
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS), choices=list(SYMBOLS))
    parser.add_argument(
        "--any-fetus-colour",
        action="store_true",
        help="do not require fetus = mother colour",
    )
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--test-telegram", action="store_true", help="send one Telegram test message and exit")
    parser.add_argument("--loop", action="store_true", help="scan every 15 minutes forever")
    args = parser.parse_args()

    if args.selftest:
        return selftest()

    if args.test_telegram:
        try:
            token, chat = telegram_credentials()
            now = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
            send_telegram(f"MF scanner test OK ({now})", token, chat)
        except Exception as exc:  # noqa: BLE001 - report any delivery problem
            print(f"[telegram-error] {exc}", file=sys.stderr)
            return 1
        print("Telegram test message sent.", flush=True)
        return 0

    if args.loop:
        try:
            telegram_credentials()
        except RuntimeError as exc:
            print(f"[config] {exc}", file=sys.stderr)
            return 2
        while True:
            try:
                scan(args)
            except Exception as exc:  # noqa: BLE001 - keep the daemon alive
                print(f"[scan-error] {exc}", file=sys.stderr)
            now = time.time()
            time.sleep((900 - now % 900) + 20)

    return scan(args)


if __name__ == "__main__":
    raise SystemExit(main())
