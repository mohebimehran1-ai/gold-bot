"""Out-of-sample test of method C (London breakout), rules unchanged."""
import os, sys, time
import pandas as pd
import requests
import backtest as b

START, END = pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-26 23:55")


def download(key):
    end, parts = END, []
    while end > START:
        p = dict(symbol="XAU/USD", interval="5min", outputsize=5000, timezone="UTC",
                 apikey=key, end_date=end.strftime("%Y-%m-%d %H:%M:%S"))
        j = requests.get("https://api.twelvedata.com/time_series", params=p, timeout=60).json()
        if "values" not in j:
            if j.get("code") == 429 and "day" not in str(j.get("message")):
                time.sleep(65)
                continue
            print("stopped:", j.get("message", j))
            break
        d = pd.DataFrame(j["values"])
        d["datetime"] = pd.to_datetime(d["datetime"])
        parts.append(d)
        oldest = d["datetime"].min()
        print("downloaded back to", oldest, flush=True)
        if len(d) < 2:
            break
        end = oldest - pd.Timedelta(minutes=5)
        time.sleep(8)
    if not parts:
        sys.exit("no data")
    df = pd.concat(parts).drop_duplicates("datetime").set_index("datetime").sort_index()
    return df.loc[START:, ["open", "high", "low", "close"]].astype(float)


def main():
    df = download(os.environ["TD_KEY"])
    t = b.london(df)
    t.to_csv("trades_C_old.csv", index=False)
    print(f"\nXAU/USD {df.index[0]} -> {df.index[-1]}  spread={b.SPREAD}")
    print("C) London breakout")
    print("all:       ", b.stats(t))
    for year, part in t.groupby(pd.to_datetime(t.time).dt.year):
        print(f"{year}:      ", b.stats(part))
    print("buy only:  ", b.stats(t[t.side == 1]))
    print("sell only: ", b.stats(t[t.side == -1]))


if __name__ == "__main__":
    main()
