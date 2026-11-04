
from pathlib import Path
import pandas as pd
from vnstock import Market
import time

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2020-01-01"
END_DATE = "2026-11-04"

STOCK_SYMBOLS = [
    # Banking
    "VCB", "BID", "CTG", "TCB", "MBB",
    "ACB", "VPB", "HDB", "STB", "VIB",

    # Securities
    "SSI", "VND", "VCI", "MBS",

    # Real estate
    "VIC", "VHM", "VRE", "KDH", "DXG",

    # Technology
    "FPT", "CMG",

    # Retail and consumer
    "MWG", "FRT", "PNJ", "MSN",

    # Steel and materials
    "HPG", "HSG", "DGC",

    # Oil and energy
    "GAS", "PLX", "PVS", "POW",

    # Food and beverage
    "VNM", "SAB", "VHC",

    # Transportation and logistics
    "GMD", "HAH", "VSC",

    # Construction
    "CTD", "VCG"
]


def collect_stock(market, symbol, start_date, end_date):
    df = market.equity(symbol).ohlcv(
        start=start_date,
        end=end_date,
        source="vci"
    )

    if df is None or df.empty:
        return None

    return df


def save_stock(df, symbol):
    file_path = RAW_DIR / f"{symbol}.csv"
    df.to_csv(file_path, index=False, encoding="utf-8-sig")
    return file_path


def main():
    market = Market()

    successful = []
    failed = []

    for index, symbol in enumerate(STOCK_SYMBOLS, start=1):
        file_path = RAW_DIR / f"{symbol}.csv"

        print(f"\n[{index}/{len(STOCK_SYMBOLS)}] Collecting {symbol}...")

        # Skip existing files
        if file_path.exists():
            print(f"Skipped: {symbol} already exists.")
            successful.append(symbol)
            continue

        try:
            df = collect_stock(
                market,
                symbol,
                START_DATE,
                END_DATE
            )

            if df is None:
                print(f"No data: {symbol}")
                failed.append(symbol)
                continue

            save_stock(df, symbol)

            print(f"Saved: {symbol} | Shape: {df.shape}")
            successful.append(symbol)

            # Avoid sending requests too quickly
            time.sleep(1)

        except Exception as e:
            print(f"Error collecting {symbol}: {e}")
            failed.append(symbol)

    print("\n========== COLLECTION SUMMARY ==========")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")

    print("\nSuccessful symbols:")
    print(successful)

    print("\nFailed symbols:")
    print(failed)


if __name__ == "__main__":
    main()
