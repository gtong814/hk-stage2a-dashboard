import json
import os
import time
from datetime import datetime, timezone, timedelta
import akshare as ak
import numpy as np
import pandas as pd
import requests
import yfinance as yf

BENCHMARK = "2800.HK"
MIN_TURNOVER_M = 30.0  # Minimum daily turnover in HKD Millions
CHUNK_SIZE = 50        # Batch size for yfinance downloads

# Fallback list in case akshare endpoint is temporarily unavailable
FALLBACK_TICKERS = [
    "1810.HK", "0700.HK", "9988.HK", "3690.HK", "9660.HK",
    "0020.HK", "9880.HK", "9888.HK", "1211.HK", "0981.HK"
]


def get_ggt_tickers():
    """Fetch Southbound Stock Connect (港股通) constituents and map to Yahoo Finance format."""
    try:
        df = ak.stock_hk_ggt_components_em()
        code_col = "代码" if "代码" in df.columns else df.columns[1]
        name_col = "名称" if "名称" in df.columns else df.columns[2]

        ticker_map = {}
        for _, row in df.iterrows():
            raw_code = str(row[code_col]).strip().zfill(5)
            # Yahoo Finance uses 4 digits for standard HKEX codes (e.g., 00700 -> 0700.HK)
            yf_code = f"{raw_code[1:]}.HK" if raw_code.startswith("0") else f"{raw_code}.HK"
            ticker_map[yf_code] = str(row[name_col]).strip()
        print(f"Loaded {len(ticker_map)} 港股通 tickers from akshare.")
        return ticker_map
    except Exception as e:
        print(f"akshare fetch failed ({e}); using fallback list.")
        return {t: t for t in FALLBACK_TICKERS}


def analyze_dataframe(ticker, name, df, bench_close):
    df = df.dropna(subset=["Close", "Volume"])
    if len(df) < 210:
        return None

    close_s = df["Close"]
    high_s = df["High"]
    vol_s = df["Volume"]

    ma50 = close_s.rolling(50).mean()
    ma150 = close_s.rolling(150).mean()
    vol50 = vol_s.rolling(50).mean()
    high60 = high_s.rolling(60).max().shift(1)

    latest_close = float(close_s.iloc[-1])
    prev_close = float(close_s.iloc[-2])
    latest_vol = float(vol_s.iloc[-1])
    turnover_m = (latest_close * latest_vol) / 1e6

    if turnover_m < MIN_TURNOVER_M:
        return None

    # Mansfield RS vs 2800.HK (200-day baseline)
    aligned = pd.concat([close_s, bench_close], axis=1, join="inner").dropna()
    if len(aligned) < 200:
        return None
    aligned.columns = ["Stock", "Bench"]
    rs_ratio = aligned["Stock"] / aligned["Bench"]
    mansfield_rs = ((rs_ratio / rs_ratio.rolling(200).mean()) - 1) * 100

    val_ma50 = float(ma50.iloc[-1])
    val_ma150 = float(ma150.iloc[-1])
    val_ma150_10d = float(ma150.iloc[-11])
    val_vol50 = float(vol50.iloc[-1])
    val_high60 = float(high60.iloc[-1])

    pct_chg = ((latest_close / prev_close) - 1) * 100
    dist_150 = ((latest_close / val_ma150) - 1) * 100
    vol_ratio = latest_vol / val_vol50 if val_vol50 > 0 else 0.0
    mrs = float(mansfield_rs.iloc[-1])

    # Weinstein Stage 2A Criteria
    is_above_150 = latest_close > val_ma150 and val_ma50 > val_ma150
    is_150_rising = val_ma150 > val_ma150_10d
    is_early_zone = 0.0 <= dist_150 <= 15.0
    is_breakout = latest_close >= val_high60 * 0.98
    is_vol_ok = vol_ratio >= 1.5
    is_rs_positive = mrs > 0

    if is_above_150 and is_150_rising and is_early_zone and is_rs_positive:
        stage = "Stage 2A (Breakout)" if (is_breakout and is_vol_ok) else "Stage 2A (Watch)"
    elif latest_close > val_ma150 and dist_150 > 15.0:
        stage = "Stage 2B/2C (Extended)"
    elif abs(dist_150) <= 5.0 and not is_150_rising:
        stage = "Stage 1 (Basing)"
    else:
        stage = "Stage 3/4"

    return {
        "ticker": ticker,
        "name": name,
        "close": round(latest_close, 2),
        "pct_chg": round(pct_chg, 2),
        "dist_150": round(dist_150, 2),
        "vol_ratio": round(vol_ratio, 2),
        "turnover_m": round(turnover_m, 1),
        "mansfield_rs": round(mrs, 2),
        "stage": stage
    }


def send_telegram_alert(breakouts, updated_at):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("Telegram credentials not set; skipping alert.")
        return

    if not breakouts:
        msg = f"📊 *HKEX Stage 2A Scan* ({updated_at})\nNo new Stage 2A Breakouts today."
    else:
        lines = [f"🚀 *HKEX Stage 2A Breakouts* ({updated_at})\n"]
        for r in breakouts[:15]:  # Cap message length at top 15
            lines.append(
                f"• `{r['ticker']}` {r['name']} | HK${r['close']} ({r['pct_chg']:+.2f}%) | "
                f"Vol {r['vol_ratio']}x | RS {r['mansfield_rs']:+.2f}"
            )
        msg = "\n".join(lines)

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(url, json={"chat_id": chat_id, "text": msg, "parse_mode": "Markdown"}, timeout=15)
        resp.raise_for_status()
        print("Telegram alert sent.")
    except Exception as e:
        print(f"Failed to send Telegram alert: {e}")


def main():
    bench = yf.download(BENCHMARK, period="2y", interval="1d", progress=False)
    if isinstance(bench.columns, pd.MultiIndex):
        bench.columns = bench.columns.get_level_values(0)
    bench_close = bench["Close"].dropna()

    ticker_map = get_ggt_tickers()
    tickers = list(ticker_map.keys())
    results = []

    for i in range(0, len(tickers), CHUNK_SIZE):
        chunk = tickers[i : i + CHUNK_SIZE]
        try:
            data = yf.download(chunk, period="2y", interval="1d", group_by="ticker", threads=True, progress=False)
            for t in chunk:
                try:
                    df_t = data[t] if len(chunk) > 1 else data
                    res = analyze_dataframe(t, ticker_map[t], df_t, bench_close)
                    if res:
                        results.append(res)
                except Exception:
                    continue
        except Exception as e:
            print(f"Chunk {i} failed: {e}")
        time.sleep(1)  # Gentle pause between batches

    results.sort(key=lambda x: (
        0 if x["stage"] == "Stage 2A (Breakout)" else (1 if x["stage"] == "Stage 2A (Watch)" else 2),
        -x["mansfield_rs"]
    ))

    hkt = timezone(timedelta(hours=8))
    updated_at = datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT")

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump({"updated_at": updated_at, "benchmark": BENCHMARK, "data": results}, f, indent=2, ensure_ascii=False)

    breakouts = [r for r in results if r["stage"] == "Stage 2A (Breakout)"]
    send_telegram_alert(breakouts, updated_at)


if __name__ == "__main__":
    main()
