"""Out-of-sample test of method C (London breakout), rules unchanged."""
import os, sys, time
import numpy as np
import pandas as pd
import requests

START, END = pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-26 23:55")


SPREAD = 0.4


def simulate(df, signals):
    """signals: {entry candle time: (side, stop, target or None, R multiple, exit time)}"""
    pos, trades = None, []
    for b in df.itertuples():
        if not pos and b.Index in signals:
            side, stop, target, mult, until = signals[b.Index]
            risk = side * (b.open - stop)
            if risk > 2 * SPREAD:
                if target is None:
                    target = b.open + side * mult * risk
                if side * (target - b.open) > SPREAD:
                    pos = (side, b.open, stop, target, risk, b.Index, until)
        if pos:
            side, entry, stop, target, risk, t0, until = pos
            worst, best = (b.low, b.high) if side == 1 else (b.high, b.low)
            price = None
            if side * (worst - stop) <= 0:  # stop first (conservative)
                price = b.open if side * (b.open - stop) < 0 else stop
            elif side * (best - target) >= 0:
                price = target
            elif b.Index >= until:
                price = b.close
            if price is not None:
                trades.append(dict(time=t0, exit=b.Index, side=side,
                                   r=(side * (price - entry) - SPREAD) / risk))
                pos = None
    return pd.DataFrame(trades, columns=["time", "exit", "side", "r"])

def london(df):
    """Break of the Asia range (00:00-08:00 London), one trade per day until 12:00."""
    local = df.index.tz_localize("UTC").tz_convert("Europe/London")
    signals = {}
    for _, day in df.assign(local=local).groupby(local.date):
        hour = day["local"].dt.hour
        asia, window = day[hour < 8], day[(hour >= 8) & (hour < 12)]
        if len(asia) < 60:
            continue
        hi, lo = asia.high.max(), asia.low.min()
        for b in window.itertuples():
            side = 1 if b.close > hi else -1 if b.close < lo else 0
            if side:
                t = b.Index + pd.Timedelta("5min")  # next candle open
                until = t + pd.Timedelta(minutes=(17 - b.local.hour) * 60 - b.local.minute - 5)
                signals[t] = (side, (hi + lo) / 2, None, 1.5, until)
                break
    return simulate(df, signals)

def stats(t):
    if t.empty:
        return "no trades"
    eq = np.concatenate([[0], t.r.cumsum()])
    loss = -t.r[t.r < 0].sum()
    pf = t.r[t.r > 0].sum() / loss if loss else float("inf")
    return (f"trades={len(t)}  win={100 * (t.r > 0).mean():.1f}%  avg={t.r.mean():+.3f}R  "
            f"total={t.r.sum():+.1f}R  PF={pf:.2f}  maxDD={(np.maximum.accumulate(eq) - eq).max():.1f}R")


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
    t = london(df)
    t.to_csv("trades_C_old.csv", index=False)
    print(f"\nXAU/USD {df.index[0]} -> {df.index[-1]}  spread={SPREAD}")
    print("C) London breakout")
    print("all:       ", stats(t))
    for year, part in t.groupby(pd.to_datetime(t.time).dt.year):
        print(f"{year}:      ", stats(part))
    print("buy only:  ", stats(t[t.side == 1]))
    print("sell only: ", stats(t[t.side == -1]))


if __name__ == "__main__":
    main()
