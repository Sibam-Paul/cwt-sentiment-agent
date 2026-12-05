from pathlib import Path
import pandas as pd
import yfinance as yf


def fetch_market_data(universe: dict, out_dir: Path, use_cache: bool = False) -> dict[str, dict[str, pd.DataFrame]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, dict[str, pd.DataFrame]] = {}

    daily_days = universe["daily_history_days"]
    intraday_days = universe["intraday_history_days"]

    for ex_name, ex_cfg in universe["exchanges"].items():
        for asset in ex_cfg["assets"]:
            ticker = asset["ticker"]
            safe_name = ticker.replace(".", "_")
            d_path = out_dir / f"{safe_name}_1d.parquet"
            h_path = out_dir / f"{safe_name}_1h.parquet"

            if use_cache and d_path.exists() and h_path.exists():
                df_d = pd.read_parquet(d_path)
                df_h = pd.read_parquet(h_path)
            else:
                tk = yf.Ticker(ticker)
                df_d = tk.history(period=f"{daily_days}d", interval="1d", auto_adjust=False)
                df_h = tk.history(period=f"{intraday_days}d", interval="1h", auto_adjust=False)

                for df in (df_d, df_h):
                    if not df.empty:
                        if df.index.tz is None:
                            df.index = df.index.tz_localize("UTC")
                        else:
                            df.index = df.index.tz_convert("UTC")
                        df.index.name = "timestamp_utc"

                df_d.to_parquet(d_path)
                df_h.to_parquet(h_path)

            result[ticker] = {"daily": df_d, "hourly": df_h}

    return result