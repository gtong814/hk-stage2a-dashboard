import json
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import yfinance as yf

# Replace or expand with your full 港股通 / watchlist tickers
TICKERS = [
    "1810.HK", "0700.HK", "9988.HK", "3690.HK", "9660.HK",
    "0020.HK", "9880.HK", "9888.HK", "1211.HK", "0981.HK",
    "9698.HK", "0522.HK", "2533.HK", "0697.HK", "1686.HK"
]
BENCHMARK = "2800.HK"

def analyze_stock(ticker, bench_close):
    df = yf.download(ticker, period="2y", interval="1d", progress=False)
    if df.empty or len(df) < 210:
        return None

    # Handle yfinance MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df["MA50"] = df["Close"].rolling(50).mean()
    df["MA150"] = df["Close"].rolling(150).mean()
    df["MA200"] = df["Close"].rolling(200).mean()
    df["Vol50"] = df["Volume"].rolling(50).mean()
    df["High60"] = df["High"].rolling(60).max().shift(1)

    # Align with benchmark for Mansfield RS (using 200-day RS baseline)
    aligned = pd.concat([df["Close"], bench_close], axis=1, join="inner")
    aligned.columns = ["Stock", "Bench"]
    rs_ratio = aligned["Stock"] / aligned["Bench"]
    mansfield_rs = ((rs_ratio / rs_ratio.rolling(200).mean()) - 1) * 100

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    ma150_10d_ago = df["MA150"].iloc[-11]

    close = float(latest["Close"])
    pct_chg = ((close / float(prev["Close"])) - 1) * 100
    ma50 = float(latest["MA50"])
    ma150 = float(latest["MA150"])
    ma200 = float(latest["MA200"])
    vol_ratio = float(latest["Volume"] / latest["Vol50"]) if latest["Vol50"] > 0 else 0
    turnover_m = (close * float(latest["Volume"])) / 1e6
    dist_150 = ((close / ma150) - 1) * 100
    mrs = float(mansfield_rs.iloc[-1]) if not mansfield_rs.empty else 0.0

    # Stage 2A Conditions
    is_above_150 = close > ma150 and ma50 > ma150
    is_150_rising = ma150 > ma150_10d_ago
    is_early_zone = 0.0 <= dist_150 <= 15.0
    is_breakout = close >= float(latest["High60"]) * 0.98  # Within 2% of 60D breakout
    is_vol_ok = vol_ratio >= 1.2
    is_rs_positive = mrs > 0

    if is_above_150 and is_150_rising and is_early_zone and is_rs_positive:
        stage = "Stage 2A (Breakout)" if (is_breakout and is_vol_ok) else "Stage 2A (Watch)"
    elif close > ma150 and dist_150 > 15.0:
        stage = "Stage 2B/2C (Extended)"
    elif abs(dist_150) <= 5.0 and not is_150_rising:
        stage = "Stage 1 (Basing)"
    else:
        stage = "Stage 3/4"

    return {
        "ticker": ticker,
        "close": round(close, 2),
        "pct_chg": round(pct_chg, 2),
        "dist_150": round(dist_150, 2),
        "vol_ratio": round(vol_ratio, 2),
        "turnover_m": round(turnover_m, 1),
        "mansfield_rs": round(mrs, 2),
        "stage": stage
    }

def main():
    bench = yf.download(BENCHMARK, period="2y", interval="1d", progress=False)
    if isinstance(bench.columns, pd.MultiIndex):
        bench.columns = bench.columns.get_level_values(0)
    bench_close = bench["Close"]

    results = []
    for t in TICKERS:
        try:
            res = analyze_stock(t, bench_close)
            if res:
                results.append(res)
        except Exception as e:
            print(f"Error processing {t}: {e}")

    # Sort Stage 2A to the top, then by Mansfield RS descending
    results.sort(key=lambda x: (not x["stage"].startswith("Stage 2A"), -x["mansfield_rs"]))

    hkt = timezone(timedelta(hours=8))
    output = {
        "updated_at": datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT"),
        "benchmark": BENCHMARK,
        "data": results
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
