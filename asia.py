"""Asia drift: buy gold at 00:00 UTC, close at 06:00 UTC, stop = 1 daily ATR."""
import os, sys, time
import numpy as np
import pandas as pd
import requests

SPREAD = 0.4
M5 = pd.Timedelta("5min")
SPLIT = pd.Timestamp("2025-01-01")


def download(key):
    start, end, parts = pd.Timestamp("2020-01-01"), None, []
    while True:
        p = dict(symbol="XAU/USD", interval="5min", outputsize=5000, timezone="UTC", apikey=key)
        if end is not None:
            p["end_date"] = end.strftime("%Y-%m-%d %H:%M:%S")
        j = requests.get("https://api.twelvedata.com/time_series", params=p, timeout=60).json()
        if "values" not in j:
            if j.get("code") == 429 and "day" not in str(j.get("message")):
                time.sleep(65)
                continue
            print("stopped:", j.get("message"))
            break
        d = pd.DataFrame(j["values"])
        d["datetime"] = pd.to_datetime(d["datetime"])
        parts.append(d)
        oldest = d["datetime"].min()
        print("downloaded back to", oldest, flush=True)
        if oldest <= start or len(d) < 2:
            break
        end = oldest - M5
        time.sleep(8)
    if not parts:
        sys.exit("no data")
    d = pd.concat(parts).drop_duplicates("datetime").set_index("datetime").sort_index()
    return d[["open", "high", "low", "close"]].astype(float)


def resample(d, rule):
    return d.resample(rule).agg({"open": "first", "high": "max",
                                 "low": "min", "close": "last"}).dropna()


def atr_of(d):
    prev = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - prev).abs(), (d.low - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(14).mean()


def pf(t):
    loss = -t.r[t.r < 0].sum()
    return t.r[t.r > 0].sum() / loss if loss else 0.0


def show(label, t):
    if t.empty:
        print(f"  {label}: no trades")
        return
    eq = t.r.cumsum()
    dd = (eq.cummax().clip(lower=0) - eq).max()
    print(f"  {label}: n={len(t)} win={100 * (t.r > 0).mean():.0f}% total={t.r.sum():+.1f}R "
          f"PF={pf(t):.2f} DD={dd:.0f}R")


def asia(d):
    daily = resample(d, "1D")
    daily = daily[d.close.resample("1D").count().reindex(daily.index) >= 100]
    night = d[(d.index.hour < 6) & (d.index.dayofweek < 5)]
    trades = []
    for day, g in night.groupby(night.index.normalize()):
        prior = daily[daily.index < day]
        if len(g) < 60 or len(prior) < 15:
            continue
        risk = atr_of(daily.loc[:prior.index[-1]]).iloc[-1]
        entry = g.open.iloc[0]
        stop, price = entry - risk, g.close.iloc[-1]
        for b in g.itertuples():
            if b.low <= stop:
                price = min(b.open, stop)
                break
        trades.append((day, 1, (price - entry - SPREAD) / risk, price - entry - SPREAD))
    return pd.DataFrame(trades, columns=["time", "side", "r", "usd"])


def main():
    d = download(os.environ["TD_KEY"])
    t = asia(d)
    t.to_csv("trades_asia.csv", index=False)
    new, old = t[t.time >= SPLIT], t[t.time < SPLIT]
    cut = SPLIT + (d.index[-1] - SPLIT) * 0.7
    a, b = new[new.time < cut], new[new.time >= cut]
    ok = (len(new) >= 100 and len(old) >= 100 and pf(new) >= 1.2 and pf(old) >= 1.2
          and a.r.sum() > 0 and b.r.sum() > 0)
    print(f"\nASIA {d.index[0]} -> {d.index[-1]} spread={SPREAD}")
    print("RESULT:", "PASS (demo only)" if ok else "FAIL")
    show("2025-26", new)
    show("  first 70%", a)
    show("  last 30% ", b)
    show("2020-24", old)
    for year, g in t.groupby(t.time.dt.year):
        show(str(year), g)
        print(f"      net dollars per ounce: {g.usd.sum():+.0f}")


if __name__ == "__main__":
    main()
