"""Backtest: 1H trend -> 15m break and retest -> 5m confirmation (XAU/USD)."""
import os, sys, time
import numpy as np
import pandas as pd
import requests

YEARS = 2          # length of history
SPREAD = 0.4       # cost per trade in dollars (set to your broker)
K = 3              # candles on each side that define a swing
WAIT = 16          # 15m candles to wait for the retest
TPS = (1.2, 2.3, 3.6)


def download(key):
    start = pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.DateOffset(years=YEARS)
    end, parts = None, []
    while True:
        p = dict(symbol="XAU/USD", interval="5min", outputsize=5000,
                 timezone="UTC", apikey=key)
        if end is not None:
            p["end_date"] = end.strftime("%Y-%m-%d %H:%M:%S")
        j = requests.get("https://api.twelvedata.com/time_series", params=p, timeout=60).json()
        if "values" not in j:
            if j.get("code") == 429:
                time.sleep(65)
                continue
            if parts:
                break
            sys.exit(f"Data error: {j.get('message', j)}")
        d = pd.DataFrame(j["values"])
        d["datetime"] = pd.to_datetime(d["datetime"])
        parts.append(d)
        oldest = d["datetime"].min()
        print("downloaded back to", oldest, flush=True)
        if oldest <= start or len(d) < 2:
            break
        end = oldest - pd.Timedelta(minutes=5)
        time.sleep(8)
    df = pd.concat(parts).drop_duplicates("datetime").set_index("datetime").sort_index()
    return df[["open", "high", "low", "close"]].astype(float)


def resample(df, rule):
    return df.resample(rule).agg({"open": "first", "high": "max",
                                  "low": "min", "close": "last"}).dropna()


class Swings:
    """A swing is only known K candles after it forms (no look-ahead)."""
    def __init__(self):
        self.bars, self.highs, self.lows = [], [], []

    def add(self, h, l):
        self.bars.append((h, l))
        w = self.bars[-(2 * K + 1):]
        if len(w) == 2 * K + 1:
            if w[K][0] == max(x[0] for x in w):
                self.highs.append(w[K][0])
            if w[K][1] == min(x[1] for x in w):
                self.lows.append(w[K][1])


def run(df, need_sweep):
    m15, h1 = resample(df, "15min"), resample(df, "1h")
    atr = (m15.high - m15.low).rolling(14).mean()
    r15, r1 = list(m15.itertuples()), list(h1.itertuples())
    s15, s1 = Swings(), Swings()
    i15 = i1 = trend = 0
    setup = pos = pending = prev = None
    trades = []

    def close(price, t):
        pos["r"] += pos["left"] * pos["side"] * (price - pos["entry"]) / pos["risk"]
        trades.append(dict(time=pos["time"], exit=t, side=pos["side"],
                           r=pos["r"] - SPREAD / pos["risk"]))

    for b in df.itertuples():
        now = b.Index  # open time of this 5m candle

        # only candles that have already closed
        while i1 < len(r1) and r1[i1].Index + pd.Timedelta("1h") <= now:
            s1.add(r1[i1].high, r1[i1].low)
            i1 += 1
            if len(s1.highs) > 1 and len(s1.lows) > 1:
                up = s1.highs[-1] > s1.highs[-2] and s1.lows[-1] > s1.lows[-2]
                dn = s1.highs[-1] < s1.highs[-2] and s1.lows[-1] < s1.lows[-2]
                trend = 1 if up else -1 if dn else 0
        while i15 < len(r15) and r15[i15].Index + pd.Timedelta("15min") <= now:
            c, a = r15[i15], atr.iloc[i15]
            if setup:
                setup["age"] += 1
                if (setup["age"] > WAIT or setup["side"] != trend
                        or setup["side"] * (c.close - setup["level"]) < -a):
                    setup = None
            if not setup and trend and i15 > 0 and a > 0 and s15.highs and s15.lows:
                level = s15.highs[-1] if trend == 1 else s15.lows[-1]
                broke = (trend * (c.close - level) > 0
                         and trend * (r15[i15 - 1].close - level) <= 0)
                swept = True
                if need_sweep:  # stops taken on the other side before the break
                    opp = s15.lows if trend == 1 else s15.highs
                    recent = r15[max(0, i15 - 12):i15]
                    swept = len(opp) > 1 and (
                        min(x.low for x in recent) < opp[-2] if trend == 1
                        else max(x.high for x in recent) > opp[-2])
                if broke and swept:
                    setup = dict(side=trend, level=level, atr=a, age=0, extreme=None)
            s15.add(c.high, c.low)
            i15 += 1

        if pending and not pos:  # enter at the open after confirmation
            side, stop = pending
            risk = side * (b.open - stop)
            if risk > 2 * SPREAD:
                pos = dict(side=side, entry=b.open, stop=stop, risk=risk,
                           r=0.0, left=1.0, hit=0, time=now)
        pending = None

        if pos:  # stop is checked first (conservative)
            s = pos["side"]
            worst, best = (b.low, b.high) if s == 1 else (b.high, b.low)
            if s * (worst - pos["stop"]) <= 0:
                gap = b.open if s * (b.open - pos["stop"]) < 0 else pos["stop"]
                close(gap, now)
                pos = None
            else:
                while pos["hit"] < 3 and s * (best - pos["entry"]) >= TPS[pos["hit"]] * pos["risk"]:
                    pos["r"] += TPS[pos["hit"]] / 3
                    pos["left"] -= 1 / 3
                    pos["hit"] += 1
                    pos["stop"] = pos["entry"]
                if pos["hit"] == 3:
                    pos["left"] = 0
                    close(pos["entry"], now)
                    pos = None

        if setup and not pos:
            s, lv, a = setup["side"], setup["level"], setup["atr"]
            touched = b.low <= lv + 0.5 * a if s == 1 else b.high >= lv - 0.5 * a
            if touched or setup["extreme"] is not None:
                x = b.low if s == 1 else b.high
                old = setup["extreme"]
                setup["extreme"] = x if old is None else (min if s == 1 else max)(old, x)
                if (prev and s * (b.close - b.open) > 0
                        and (b.close > prev.high if s == 1 else b.close < prev.low)):
                    pending = (s, setup["extreme"] - s * 0.2 * a)
                    setup = None
        prev = b
    return pd.DataFrame(trades, columns=["time", "exit", "side", "r"])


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


def reversion(df):
    """15m close outside 2-sigma band, then back inside: trade toward the 20 average."""
    m = resample(df, "15min")
    mean, sd = m.close.rolling(20).mean(), m.close.rolling(20).std()
    atr = (m.high - m.low).rolling(14).mean()
    up, dn = mean + 2 * sd, mean - 2 * sd
    signals = {}
    for i in range(21, len(m)):
        p, c = m.iloc[i - 1], m.iloc[i]
        side = 0
        if p.close < dn.iloc[i - 1] and c.close > dn.iloc[i]:
            side, stop = 1, min(p.low, c.low) - 0.2 * atr.iloc[i]
        elif p.close > up.iloc[i - 1] and c.close < up.iloc[i]:
            side, stop = -1, max(p.high, c.high) + 0.2 * atr.iloc[i]
        if side:
            t = m.index[i] + pd.Timedelta("15min")  # candle has closed
            signals[t] = (side, stop, mean.iloc[i], None, t + pd.Timedelta("6h"))
    return simulate(df, signals)


def stats(t):
    if t.empty:
        return "no trades"
    eq = np.concatenate([[0], t.r.cumsum()])
    loss = -t.r[t.r < 0].sum()
    pf = t.r[t.r > 0].sum() / loss if loss else float("inf")
    return (f"trades={len(t)}  win={100 * (t.r > 0).mean():.1f}%  avg={t.r.mean():+.3f}R  "
            f"total={t.r.sum():+.1f}R  PF={pf:.2f}  maxDD={(np.maximum.accumulate(eq) - eq).max():.1f}R")


def main():
    key = os.getenv("TD_KEY")
    if not key:
        sys.exit("No Twelve Data key: check the secret name in backtest.yml")
    df = download(key)
    cut = df.index[int(len(df) * 0.7)]
    out = [f"XAU/USD {df.index[0]} -> {df.index[-1]}  spread={SPREAD}"]
    methods = (("A) 3 timeframes: break + retest", "A", lambda d: run(d, False)),
               ("B) 3 timeframes + liquidity sweep", "B", lambda d: run(d, True)),
               ("C) London breakout", "C", london),
               ("D) 15m mean reversion", "D", reversion))
    for name, tag, method in methods:
        t = method(df)
        t.to_csv(f"trades_{tag}.csv", index=False)
        out += ["", name, "all:        " + stats(t),
                "first 70%:  " + stats(t[t.time < cut]),
                "last 30%:   " + stats(t[t.time >= cut]),
                "buy only:   " + stats(t[t.side == 1]),
                "sell only:  " + stats(t[t.side == -1])]
    print("\n".join(out))
    open("results.txt", "w").write("\n".join(out))


if __name__ == "__main__":
    main()
