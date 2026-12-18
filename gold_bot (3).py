#!/usr/bin/env python3
"""
gold_bot.py - ربات هشدار ستاپ طلا (پرایس اکشن + ساختار بازار + کلوز کندل)

کارهایی که ربات می‌کند:
  1) هر 15 دقیقه (بعد از بسته شدن کندل) داده طلا را می‌گیرد
  2) سقف/کف‌ها (swing) را پیدا می‌کند و BOS / CHoCH را در 15m و 1H تشخیص می‌دهد
  3) نواحی حمایت/مقاومت را از خوشه‌بندی سقف و کف‌ها می‌سازد (+ نواحی دستی اختیاری)
  4) شرط‌های کلوز کندل چهار ستاپ را چک می‌کند و در صورت برقرار بودن، پیام تلگرام می‌فرستد

حالت‌ها:
  python gold_bot.py                 اجرای زنده
  python gold_bot.py --demo          اجرا روی داده ساختگی (بدون اینترنت، فقط برای تست)
  python gold_bot.py --backtest      بک‌تست ساده روی داده تاریخی
  python gold_bot.py --test-telegram ارسال پیام تست به تلگرام

هشدار: این ابزار فقط قوانین مکانیکی را اجرا می‌کند. سودآوری تضمین نیست و باید قبل از
استفاده واقعی بک‌تست و تست روی دمو انجام شود. توصیه مالی نیست.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv اختیاری است
    pass

log = logging.getLogger("gold_bot")
STATE_FILE = Path(os.getenv("STATE_FILE", "bot_state.json"))
TF = {"15m": pd.Timedelta("15min"), "1h": pd.Timedelta("1h")}


def _e(name: str, default):
    """مقدار عددی از متغیر محیطی (بدون نیاز به تغییر کد)؛ اگر نبود، پیش‌فرض."""
    v = os.getenv(name)
    return default if v in (None, "") else type(default)(v)


LAST_DIAG: dict = {}
_DIAG = {"risk_filtered": 0, "rr_filtered": 0, "cooldown": 0}


# ----------------------------------------------------------------------------
# تنظیمات
# ----------------------------------------------------------------------------
@dataclass
class Config:
    source: str = os.getenv("DATA_SOURCE", "twelvedata")  # twelvedata | yfinance
    symbol_td: str = "XAU/USD"
    symbol_yf: str = "GC=F"  # فیوچرز طلا؛ چند دلار با اسپات فرق دارد
    poll_seconds: int = 30

    swing_n_15: int = _e("SWING_N_15", 3)  # تعداد کندل دو طرف برای تایید سقف/کف در 15 دقیقه
    swing_n_1h: int = 3
    atr_period: int = 14

    zone_pad_atr: float = 0.3  # پهنای اضافه ناحیه (ضریب ATR)
    sl_buffer_atr: float = 0.3  # فاصله حد ضرر از ناحیه/سایه (ضریب ATR)
    min_risk_atr: float = _e("MIN_RISK_ATR", 0.5)  # حداقل/حداکثر ریسک مجاز (ضریب ATR)
    max_risk_atr: float = _e("MAX_RISK_ATR", 5.0)
    tp_r_single: float = _e("TP_R", 1.0)  # حد سود تکی: نسبت ریوارد به ریسک (1.0 = هم‌اندازه ریسک؛ کمتر = احتمال لمس بیشتر)
    min_rr: float = _e("MIN_RR", 0.5)  # اگر بعد از جلوتر آوردن هدف، ریوارد کمتر از این ضریب ریسک شد، سیگنال حذف می‌شود
    retest_window_bars: int = 24  # بعد از شکست، تا چند کندل 15m منتظر ریتست بمان
    cooldown_bars: int = _e("COOLDOWN_BARS", 6)  # فاصله حداقل بین دو سیگنال هم‌نوع (ستاپ یکسان)
    dir_cooldown_bars: int = _e("DIR_COOLDOWN_BARS", 4)  # فاصله حداقل بین دو سیگنال هم‌جهت (هر ستاپی)

    # نواحی دستی اختیاری، مثلا [(3648, 3656), (3685, 3695)]
    manual_zones: list = field(default_factory=list)

    tz: str = "Asia/Tehran"
    active_start: str = "11:30"
    active_end: str = "21:30"
    max_delay_min: float = float(os.getenv("MAX_DELAY_MIN", "60"))  # سیگنالی که بیش از این دقیقه بعد از کلوز برسد ارسال نمی‌شود
    max_catchup_bars: int = 8  # اگر اجراهایی رد شده باشند، حداکثر چند کندل گذشته دوباره بررسی شود
    send_outside_hours: bool = os.getenv("SEND_OUTSIDE_HOURS", "1") == "1"  # اگر False شود، سیگنال خارج از ساعت فعال ارسال نمی‌شود
    # هشدارهای BOS/CHoCH (فقط خبر، نه ستاپ). پیش‌فرض خاموش: فقط ستاپ‌های تاییدشده ارسال می‌شود
    send_structure_alerts: bool = os.getenv("SEND_STRUCTURE_ALERTS", "0") == "1"
    # اگر قیمت فعلی بیش از این ضریب ریسک از ورود دور شده باشد، سیگنال کهنه حساب می‌شود
    max_drift_r: float = _e("MAX_DRIFT_R", 0.5)
    # حداقل اندازه بدنه کندل برای ستاپ شکست قوی (ضریب ATR). پیش‌فرض 99 = خاموش؛ برای روشن‌کردن در bot.yml مقدار "1.0" بگذارید
    momentum_body_atr: float = _e("MOMENTUM_BODY_ATR", 99.0)
    # بازه‌های ممنوعه خبری (وقت تهران)، مثال: "2026-12-19 16:00-17:30; 2026-12-23 16:00-17:00"
    blackouts: str = os.getenv("BLACKOUTS", "")


# ----------------------------------------------------------------------------
# دریافت داده
# ----------------------------------------------------------------------------
def fetch_twelvedata(cfg: Config, tf: str, size: int = 500) -> pd.DataFrame:
    key = os.environ["TWELVEDATA_API_KEY"]
    interval = {"15m": "15min", "1h": "1h"}[tf]
    r = requests.get(
        "https://api.twelvedata.com/time_series",
        params={
            "symbol": cfg.symbol_td, "interval": interval, "outputsize": size,
            "apikey": key, "order": "ASC", "timezone": "UTC",
        },
        timeout=20,
    )
    j = r.json()
    if "values" not in j:
        raise RuntimeError(f"Twelve Data error: {j}")
    df = pd.DataFrame(j["values"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    return df.set_index("datetime")[["open", "high", "low", "close"]].sort_index()


def fetch_yfinance(cfg: Config, tf: str, size: int = 500) -> pd.DataFrame:
    import yfinance as yf

    interval, period = {"15m": ("15m", "30d"), "1h": ("60m", "60d")}[tf]
    df = yf.download(cfg.symbol_yf, interval=interval, period=period, progress=False, auto_adjust=False)
    df.columns = [(c[0] if isinstance(c, tuple) else c).lower() for c in df.columns]
    df.index = pd.to_datetime(df.index, utc=True) if df.index.tz is None else df.index.tz_convert("UTC")
    return df[["open", "high", "low", "close"]].dropna().sort_index()


def drop_forming(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """کندل در حال تشکیل را حذف می‌کند تا فقط کندل‌های بسته‌شده تحلیل شوند."""
    now = pd.Timestamp.now(tz="UTC")
    if len(df) and df.index[-1] + TF[tf] > now:
        df = df.iloc[:-1]
    return df


def get_candles(cfg: Config, tf: str, size: int = 500) -> pd.DataFrame:
    fn = fetch_twelvedata if cfg.source == "twelvedata" else fetch_yfinance
    return drop_forming(fn(cfg, tf, size), tf)


# ----------------------------------------------------------------------------
# ابزارهای تحلیل
# ----------------------------------------------------------------------------
def atr(df: pd.DataFrame, n: int = 14) -> float:
    pc = df["close"].shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    v = tr.rolling(n).mean().iloc[-1]
    return float(v) if v == v else 0.0


def swings(df: pd.DataFrame, n: int):
    """سقف/کف تاییدشده (fractal). خروجی: (لیست سقف‌ها، لیست کف‌ها) به شکل (موقعیت، قیمت)."""
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    sh, sl = [], []
    for i in range(n, len(df) - n):
        if h[i] == h[i - n : i + n + 1].max():
            sh.append((i, float(h[i])))
        if l[i] == l[i - n : i + n + 1].min():
            sl.append((i, float(l[i])))
    return sh, sl


def structure(df: pd.DataFrame, n: int) -> dict:
    """روند (up/down/range) و رویداد BOS/CHoCH روی آخرین کندل بسته‌شده."""
    sh, sl = swings(df, n)
    res = {"trend": "range", "event": None, "level": None}
    if len(sh) < 2 or len(sl) < 2:
        return res
    hh = sh[-1][1] > sh[-2][1]
    hl = sl[-1][1] > sl[-2][1]
    trend = "up" if (hh and hl) else "down" if (not hh and not hl) else "range"
    res["trend"] = trend
    last, prev = float(df.close.iloc[-1]), float(df.close.iloc[-2])
    hi, lo = sh[-1][1], sl[-1][1]
    if prev <= hi < last:  # کلوز بالای آخرین سقف
        res["event"] = ("BOS" if trend == "up" else "CHoCH" if trend == "down" else "BREAK", "up")
        res["level"] = hi
    elif prev >= lo > last:  # کلوز زیر آخرین کف
        res["event"] = ("BOS" if trend == "down" else "CHoCH" if trend == "up" else "BREAK", "down")
        res["level"] = lo
    return res


def build_zones(df15: pd.DataFrame, df1h: pd.DataFrame, a: float, cfg: Config) -> list[dict]:
    """نواحی حمایت/مقاومت از خوشه‌بندی سقف و کف‌ها (وزن 1H بیشتر است)."""
    pts = []
    for df, n, w in ((df15.tail(400), cfg.swing_n_15, 1), (df1h.tail(300), cfg.swing_n_1h, 2)):
        sh, sl = swings(df, n)
        pts += [(p, w) for _, p in sh + sl]
    pts.sort()
    tol = max(a * 1.5, 2.0)
    clusters: list[dict] = []
    for p, w in pts:
        if clusters and p - clusters[-1]["hi"] <= tol and p - clusters[-1]["lo"] <= tol * 2:
            c = clusters[-1]
            c["hi"], c["w"] = p, c["w"] + w
        else:
            clusters.append({"lo": p, "hi": p, "w": w})
    pad = a * cfg.zone_pad_atr
    zones = [{"lo": c["lo"] - pad, "hi": c["hi"] + pad, "w": c["w"]} for c in clusters if c["w"] >= 2]
    for lo, hi in cfg.manual_zones:
        zones.append({"lo": float(lo), "hi": float(hi), "w": 99})
    price = float(df15.close.iloc[-1])
    return [z for z in zones if abs((z["lo"] + z["hi"]) / 2 - price) <= a * 25]


# ----------------------------------------------------------------------------
# ستاپ‌ها
# ----------------------------------------------------------------------------
NAMES = {
    "pullback_buy": "خرید در پولبک به حمایت",
    "reject_sell": "فروش با رد قیمت از مقاومت",
    "breakout_buy": "خرید بعد از شکست و ریتست مقاومت",
    "breakdown_sell": "فروش بعد از شکست و ریتست حمایت",
    "momentum_buy": "خرید با شکست قوی (مومنتوم)",
    "momentum_sell": "فروش با شکست قوی (مومنتوم)",
}


def make_signal(setup: str, direction: str, z: dict, last3: pd.DataFrame, entry: float,
                a: float, cfg: Config, ts, cond: str, invalid: str) -> dict | None:
    buf = cfg.sl_buffer_atr * a
    if direction == "buy":
        sl = min(float(last3.low.min()), z["lo"]) - buf
        risk = entry - sl
        sign = 1
    else:
        sl = max(float(last3.high.max()), z["hi"]) + buf
        risk = sl - entry
        sign = -1
    if not (cfg.min_risk_atr * a <= risk <= cfg.max_risk_atr * a):
        _DIAG["risk_filtered"] += 1
        return None
    return {
        "kind": "signal", "setup": setup, "dir": direction, "ts": ts, "zone": (z["lo"], z["hi"]),
        "entry": entry, "sl": sl, "tps": [entry + sign * risk * cfg.tp_r_single],
        "risk": risk, "cond": cond, "invalid": invalid,
    }


def finalize_tp(sig: dict, zones: list[dict], a: float, cfg: Config) -> dict | None:
    """اگر ناحیه مخالف قبل از هدف باشد، هدف را کمی قبل از آن می‌گذارد (احتمال لمس بیشتر)."""
    d, entry, tp = sig["dir"], sig["entry"], sig["tps"][0]
    sign = 1 if d == "buy" else -1
    for z in zones:
        if d == "buy" and entry < z["lo"] < tp:
            tp = z["lo"] - 0.1 * a
        elif d == "sell" and tp < z["hi"] < entry:
            tp = z["hi"] + 0.1 * a
    if (tp - entry) * sign < cfg.min_rr * sig["risk"]:
        _DIAG["rr_filtered"] += 1
        return None
    sig["tps"] = [tp]
    return sig


def eval_signals(df15, st15, zones, a, state, cfg) -> list[dict]:
    sigs: list[dict] = []
    c = df15.iloc[-1]
    ts = df15.index[-1]
    o, h, l, cl = float(c.open), float(c.high), float(c.low), float(c.close)
    pclose = float(df15.close.iloc[-2])
    body = abs(cl - o)
    upper = h - max(o, cl)
    last3, last2 = df15.tail(3), df15.tail(2)

    # --- وضعیت شکست‌های در انتظار ریتست ---
    alive = []
    for s in state["bo"]:
        age = (ts - pd.Timestamp(s["ts"])).total_seconds() / 900
        dead = age > cfg.retest_window_bars or (s["dir"] == "up" and cl < s["lo"]) or (s["dir"] == "down" and cl > s["hi"])
        if dead:
            continue
        if pd.Timestamp(s["ts"]) < ts:
            if s["dir"] == "up" and l <= s["hi"] + 0.2 * a and cl > s["hi"] and cl > o:
                z = {"lo": s["lo"], "hi": s["hi"]}
                g = make_signal(
                    "breakout_buy", "buy", z, last3, cl, a, cfg, ts,
                    f"قبلاً کلوز 15m بالای {s['hi']:.2f} آمده؛ حالا ریتست و کلوز سبز بالای {s['hi']:.2f}",
                    f"کلوز 15m زیر {s['lo']:.2f}")
                if g:
                    sigs.append(g)
                continue
            if s["dir"] == "down" and h >= s["lo"] - 0.2 * a and cl < s["lo"] and cl < o:
                z = {"lo": s["lo"], "hi": s["hi"]}
                g = make_signal(
                    "breakdown_sell", "sell", z, last3, cl, a, cfg, ts,
                    f"قبلاً کلوز 15m زیر {s['lo']:.2f} آمده؛ حالا ریتست و کلوز قرمز زیر {s['lo']:.2f}",
                    f"کلوز 15m بالای {s['hi']:.2f}")
                if g:
                    sigs.append(g)
                continue
        alive.append(s)
    state["bo"] = alive

    for z in zones:
        mid = (z["lo"] + z["hi"]) / 2
        # 1) خرید در پولبک به حمایت
        if (mid < cl and st15["trend"] in ("up", "range") and float(last3.low.min()) <= z["hi"]
                and float(last3.close.min()) >= z["lo"] and cl > z["hi"] and cl > o):
            g = make_signal(
                "pullback_buy", "buy", z, last3, cl, a, cfg, ts,
                f"لمس ناحیه {z['lo']:.2f}-{z['hi']:.2f} و کلوز سبز 15m بالای {z['hi']:.2f}",
                f"کلوز 15m زیر {z['lo']:.2f}")
            if g:
                sigs.append(g)
        # 2) فروش با رد قیمت از مقاومت
        if (mid > cl and st15["trend"] in ("down", "range") and float(last2.high.max()) >= z["lo"]
                and float(last3.close.max()) <= z["hi"] and cl < z["lo"]
                and (cl < o or upper >= 1.5 * max(body, 1e-9))):
            g = make_signal(
                "reject_sell", "sell", z, last3, cl, a, cfg, ts,
                f"لمس ناحیه {z['lo']:.2f}-{z['hi']:.2f} و کلوز 15m زیر {z['lo']:.2f} (کندل قرمز یا سایه بالایی بلند)",
                f"کلوز 15m بالای {z['hi']:.2f}")
            if g:
                sigs.append(g)
        # 3) شکست قوی (مومنتوم): کندل بزرگ با کلوز نزدیک سقف/کف خودش
        rng = max(h - l, 1e-9)
        if (cl > z["hi"] + 0.1 * a and pclose <= z["hi"] and cl > o
                and body >= cfg.momentum_body_atr * a and (cl - l) / rng >= 0.75):
            g = make_signal(
                "momentum_buy", "buy", z, last3, cl, a, cfg, ts,
                f"کندل قوی 15m با بدنه بزرگ بالای {z['hi']:.2f} کلوز کرد",
                f"کلوز 15m زیر {z['lo']:.2f}")
            if g:
                sigs.append(g)
        elif (cl < z["lo"] - 0.1 * a and pclose >= z["lo"] and cl < o
                and body >= cfg.momentum_body_atr * a and (h - cl) / rng >= 0.75):
            g = make_signal(
                "momentum_sell", "sell", z, last3, cl, a, cfg, ts,
                f"کندل قوی 15m با بدنه بزرگ زیر {z['lo']:.2f} کلوز کرد",
                f"کلوز 15m بالای {z['hi']:.2f}")
            if g:
                sigs.append(g)
        # ثبت شکست جدید (برای ستاپ‌های ریتست)
        known = lambda d: any(s["dir"] == d and abs((s["lo"] + s["hi"]) / 2 - mid) <= a for s in state["bo"])
        if cl > z["hi"] + 0.1 * a and cl > o and body >= 0.5 * a and pclose <= z["hi"] and not known("up"):
            state["bo"].append({"dir": "up", "ts": str(ts), "lo": z["lo"], "hi": z["hi"]})
        elif cl < z["lo"] - 0.1 * a and cl < o and body >= 0.5 * a and pclose >= z["lo"] and not known("down"):
            state["bo"].append({"dir": "down", "ts": str(ts), "lo": z["lo"], "hi": z["hi"]})
    return sigs


def analyze(df15: pd.DataFrame, df1h: pd.DataFrame, cfg: Config, state: dict) -> list[dict]:
    """منطق اصلی. فقط داده می‌گیرد و رویدادها/سیگنال‌های جدید را برمی‌گرداند (بدون I/O)."""
    out: list[dict] = []
    if len(df15) < 60 or len(df1h) < 30:
        return out
    a = atr(df15, cfg.atr_period)
    if a <= 0:
        return out
    st15 = structure(df15, cfg.swing_n_15)
    st1h = structure(df1h, cfg.swing_n_1h)
    ts15 = df15.index[-1]

    for tf, st, ts in (("15m", st15, ts15), ("1H", st1h, df1h.index[-1])):
        if st["event"] and cfg.send_structure_alerts:
            key = f"ev:{tf}:{ts}"
            if key not in state["sent"]:
                state["sent"][key] = str(ts)
                out.append({"kind": "alert", "tf": tf, "event": st["event"], "level": st["level"],
                            "ts": ts, "close": float(df15.close.iloc[-1])})

    zones = build_zones(df15, df1h, a, cfg)
    _DIAG.update(risk_filtered=0, rr_filtered=0, cooldown=0)
    raw = eval_signals(df15, st15, zones, a, state, cfg)
    for s in raw:
        s = finalize_tp(s, zones, a, cfg)
        if s is None:
            continue
        last = state["last"].get(s["setup"])
        if last and (ts15 - pd.Timestamp(last)) < cfg.cooldown_bars * TF["15m"]:
            _DIAG["cooldown"] += 1
            continue
        lastd = state["last"].get("dir:" + s["dir"])
        if lastd and (ts15 - pd.Timestamp(lastd)) < cfg.dir_cooldown_bars * TF["15m"]:
            _DIAG["cooldown"] += 1
            continue
        state["last"][s["setup"]] = str(ts15)
        state["last"]["dir:" + s["dir"]] = str(ts15)
        s["trend15"], s["trend1h"] = st15["trend"], st1h["trend"]
        out.append(s)

    LAST_DIAG.update(
        time=str(ts15), trend15=st15["trend"], trend1h=st1h["trend"], zones=len(zones), raw=len(raw),
        risk=_DIAG["risk_filtered"], rr=_DIAG["rr_filtered"], cooldown=_DIAG["cooldown"],
        out=sum(1 for x in out if x["kind"] == "signal"))
    if len(state["sent"]) > 300:  # جلوگیری از بزرگ شدن فایل
        state["sent"] = dict(list(state["sent"].items())[-150:])
    return out


# ----------------------------------------------------------------------------
# پیام‌ها
# ----------------------------------------------------------------------------
TREND_FA = {"up": "صعودی", "down": "نزولی", "range": "رنج"}
EV_FA = {"BOS": "BOS (شکست ساختار هم‌جهت روند)", "CHoCH": "CHoCH (تغییر ساختار)", "BREAK": "شکست سقف/کف در رنج"}


def in_active_hours(ts, cfg: Config) -> bool:
    t = (ts + TF["15m"]).tz_convert(ZoneInfo(cfg.tz))
    hm = t.strftime("%H:%M")
    return cfg.active_start <= hm <= cfg.active_end


def fmt(item: dict, cfg: Config) -> str:
    close_time = (item["ts"] + TF["15m"]).tz_convert(ZoneInfo(cfg.tz)).strftime("%H:%M")
    if item["kind"] == "alert":
        name, d = item["event"]
        arrow = "بالا ⬆️" if d == "up" else "پایین ⬇️"
        return (f"🔔 رویداد ساختار ({item['tf']})\n{EV_FA[name]}\nجهت: کلوز {arrow} سطح {item['level']:.2f}\n"
                f"قیمت: {item['close']:.2f} | ساعت: {close_time}\n"
                "این فقط هشدار است، ستاپ نیست.")
    side = "خرید 🟢" if item["dir"] == "buy" else "فروش 🔴"
    rr = abs(item["tps"][0] - item["entry"]) / item["risk"]
    lines = [
        f"📌 {side} | {NAMES[item['setup']]}",
        f"ورود: {item['entry']:.2f}",
        f"حد ضرر: {item['sl']:.2f}",
        f"حد سود: {item['tps'][0]:.2f}",
        f"ریسک به ریوارد: 1:{rr:.2f}",
        "روند 1H: " + TREND_FA[item["trend1h"]] + (
            " (هم‌جهت ✅)" if (item["dir"] == "buy" and item["trend1h"] == "up")
            or (item["dir"] == "sell" and item["trend1h"] == "down")
            else " (خلاف روند ⚠️)" if item["trend1h"] in ("up", "down") else ""),
        f"تأیید: {item['cond']} (کلوز 15m، ساعت {close_time} تهران)",
    ]
    if "last_price" in item:
        lines.append(f"آخرین قیمت (کلوز کندل اخیر): {item['last_price']:.2f}")
    if item.get("delay_min", 0) >= 1:
        lines.append(f"⏱ ارسال حدود {item['delay_min']:.0f} دقیقه بعد از کلوز کندل؛ قیمت فعلی را با ورود مقایسه کنید.")
    if not in_active_hours(item["ts"], cfg):
        lines.append("⏰ خارج از ساعت فعال بازار.")
    lines.append("اخبار دلاری و قیمت بروکر را چک کنید.")
    return "\n".join(lines)


def send_telegram(text: str) -> None:
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat = os.environ["TELEGRAM_CHAT_ID"]
    r = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat, "text": text, "disable_web_page_preview": True},
        timeout=20,
    )
    r.raise_for_status()


# ----------------------------------------------------------------------------
# وضعیت (state)
# ----------------------------------------------------------------------------
def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            s = json.loads(STATE_FILE.read_text())
            s.setdefault("bo", []), s.setdefault("sent", {}), s.setdefault("last", {}), s.setdefault("ts", None)
            return s
        except Exception:
            log.warning("state file خراب بود، از اول شروع می‌شود")
    return {"bo": [], "sent": {}, "last": {}, "ts": None}


def save_state(s: dict) -> None:
    STATE_FILE.write_text(json.dumps(s, ensure_ascii=False))


# ----------------------------------------------------------------------------
# بک‌تست و دمو
# ----------------------------------------------------------------------------
def resample_1h(df15: pd.DataFrame) -> pd.DataFrame:
    return df15.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def replay(df15: pd.DataFrame, cfg: Config, warmup: int = 250):
    df1h_all = resample_1h(df15)
    state = {"bo": [], "sent": {}, "last": {}, "ts": None}
    found = []
    for i in range(warmup, len(df15)):
        d15 = df15.iloc[: i + 1]
        d1h = df1h_all[df1h_all.index + TF["1h"] <= d15.index[-1] + TF["15m"]]
        for it in analyze(d15, d1h, cfg, state):
            found.append((i, it))
    return found


def backtest(df15: pd.DataFrame, cfg: Config, horizon: int = 48) -> None:
    found = [(i, it) for i, it in replay(df15, cfg) if it["kind"] == "signal"]
    n = len(found)
    tp1 = tp2 = sl_hit = open_ = 0
    r_total = 0.0
    for i, s in found:
        fut = df15.iloc[i + 1 : i + 1 + horizon]
        res = "open"
        for _, row in fut.iterrows():
            hit_sl = row.low <= s["sl"] if s["dir"] == "buy" else row.high >= s["sl"]
            hit1 = row.high >= s["tps"][0] if s["dir"] == "buy" else row.low <= s["tps"][0]
            if hit_sl:  # اگر در یک کندل هر دو خورد، محافظه‌کارانه حد ضرر فرض می‌شود
                res = "sl"
                break
            if hit1:
                res = "tp1"
                break
        if res == "sl":
            sl_hit += 1
            r_total -= 1
        elif res == "tp1":
            tp1 += 1
            r_total += abs(s["tps"][0] - s["entry"]) / s["risk"]
        else:
            open_ += 1
    print(f"تعداد سیگنال: {n}")
    if n:
        print(f"رسیدن به هدف 1 قبل از حد ضرر: {tp1} ({tp1 / n:.0%})")
        print(f"حد ضرر خورده: {sl_hit} ({sl_hit / n:.0%}) | بدون نتیجه در {horizon} کندل: {open_}")
        print(f"میانگین R با خروج کامل در هدف 1: {r_total / n:+.2f}R")
    print("نکته: این بک‌تست ساده است (بدون اسپرد/اسلیپیج) و نتیجه گذشته تضمین آینده نیست.")


def synthetic(n: int = 3500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 3650 + np.cumsum(rng.normal(0, 1.6, n)) + 25 * np.sin(np.arange(n) / 180)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.9, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.9, n))
    end = pd.Timestamp.now(tz="UTC").floor("15min") - TF["15m"]
    idx = pd.date_range(end=end, periods=n, freq="15min")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


# ----------------------------------------------------------------------------
# اجرای اصلی
# ----------------------------------------------------------------------------
def in_blackout(ts, cfg: Config) -> bool:
    """آیا کلوز این کندل نزدیک (±30 دقیقه) یکی از بازه‌های خبری ممنوعه است؟"""
    if not cfg.blackouts.strip():
        return False
    tz = ZoneInfo(cfg.tz)
    t = ts + TF["15m"]
    for part in cfg.blackouts.split(";"):
        part = part.strip()
        if not part:
            continue
        try:
            day, rng = part.split()
            a_, b_ = rng.split("-")
            start = pd.Timestamp(f"{day} {a_}", tz=tz).tz_convert("UTC") - pd.Timedelta("30min")
            end = pd.Timestamp(f"{day} {b_}", tz=tz).tz_convert("UTC") + pd.Timedelta("30min")
            if start <= t <= end:
                return True
        except Exception:  # noqa: BLE001
            log.warning("فرمت BLACKOUTS نامعتبر: %s", part)
    return False


def process_new(df15: pd.DataFrame, df1h: pd.DataFrame, cfg: Config, state: dict) -> list[dict]:
    """کندل‌های پردازش‌نشده را به ترتیب بررسی می‌کند (برای اجراهای ردشده GitHub) و موارد قابل ارسال را برمی‌گرداند."""
    last = pd.Timestamp(state["ts"]) if state["ts"] else None
    idx = [i for i, t in enumerate(df15.index) if last is None or t > last]
    if last is None:
        idx = idx[-1:]
    idx = idx[-cfg.max_catchup_bars:]
    now = pd.Timestamp.now(tz="UTC")
    out: list[dict] = []
    for i in idx:
        d15 = df15.iloc[: i + 1]
        d1h = df1h[df1h.index + TF["1h"] <= d15.index[-1] + TF["15m"]]
        items = analyze(d15, d1h, cfg, state)
        dg = LAST_DIAG
        log.info("کندل %s | روند 15m=%s 1H=%s | نواحی=%s | کاندیدا=%s | حذف: ریسک=%s سود‌کم=%s فاصله=%s | سیگنال=%s",
                 dg.get("time"), dg.get("trend15"), dg.get("trend1h"), dg.get("zones"), dg.get("raw"),
                 dg.get("risk"), dg.get("rr"), dg.get("cooldown"), dg.get("out"))
        for it in items:
            delay = (now - (it["ts"] + TF["15m"])).total_seconds() / 60
            it["delay_min"] = max(delay, 0.0)
            if it["kind"] == "signal":
                if delay > cfg.max_delay_min:
                    log.info("سیگنال حذف شد: %.0f دقیقه تأخیر (بیش از حد مجاز)", delay)
                    continue
                if in_blackout(it["ts"], cfg):
                    log.info("سیگنال حذف شد: نزدیک بازه خبری ممنوعه")
                    continue
                if not cfg.send_outside_hours and not in_active_hours(it["ts"], cfg):
                    continue
                after = df15[df15.index > it["ts"]]
                last_price = float(df15.close.iloc[-1])
                it["last_price"] = last_price
                if len(after):
                    if it["dir"] == "buy":
                        done = after.low.min() <= it["sl"] or after.high.max() >= it["tps"][0]
                    else:
                        done = after.high.max() >= it["sl"] or after.low.min() <= it["tps"][0]
                    if done:
                        log.info("سیگنال حذف شد: قیمت بعد از آن به حد ضرر یا حد سود رسیده")
                        continue
                if abs(last_price - it["entry"]) > cfg.max_drift_r * it["risk"]:
                    log.info("سیگنال حذف شد: قیمت فعلی از ورود دور شده")
                    continue
            out.append(it)
    if len(df15):
        state["ts"] = str(df15.index[-1])
    return out


def _send(it: dict, cfg: Config) -> None:
    try:
        send_telegram(fmt(it, cfg))
        log.info("ارسال شد: %s", it.get("setup") or it.get("event"))
    except Exception as e:  # noqa: BLE001
        log.error("ارسال تلگرام ناموفق بود: %s", e)


def run_live(cfg: Config) -> None:
    state = load_state()
    log.info("ربات شروع شد (منبع داده: %s)", cfg.source)
    while True:
        try:
            df15 = get_candles(cfg, "15m")
            if state["ts"] != str(df15.index[-1]):  # کندل بسته‌شده جدید
                df1h = get_candles(cfg, "1h")
                for it in process_new(df15, df1h, cfg, state):
                    _send(it, cfg)
                save_state(state)
        except Exception as e:  # noqa: BLE001
            log.error("خطا: %s", e)
        now = pd.Timestamp.now(tz="UTC")
        latest_closed_open = now.floor("15min") - TF["15m"]
        if state["ts"] == str(latest_closed_open):
            wait = (now.ceil("15min") + pd.Timedelta(seconds=5) - now).total_seconds()
        else:
            wait = cfg.poll_seconds
        time.sleep(max(wait, 5))


def run_once(cfg: Config) -> None:
    """یک بار اجرا و خروج (برای GitHub Actions). وضعیت در bot_state.json ذخیره می‌شود."""
    state = load_state()
    df15 = get_candles(cfg, "15m")
    if state["ts"] == str(df15.index[-1]):
        log.info("کندل جدیدی نیست؛ خروج")
        return
    df1h = get_candles(cfg, "1h")
    for it in process_new(df15, df1h, cfg, state):
        _send(it, cfg)
    save_state(state)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--test-telegram", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = Config()
    if os.getenv("MANUAL_ZONES"):  # مثال: MANUAL_ZONES="3648-3656,3685-3695"
        cfg.manual_zones = [tuple(map(float, z.split("-"))) for z in os.environ["MANUAL_ZONES"].split(",")]

    if args.test_telegram:
        send_telegram("✅ ربات طلا به تلگرام وصل شد.")
        print("پیام تست ارسال شد.")
    elif args.once:
        run_once(cfg)
    elif args.demo:
        for i, it in replay(synthetic(), cfg)[-8:]:
            print("-" * 40)
            print(fmt(it, cfg))
    elif args.backtest:
        df = get_candles(cfg, "15m", 5000)
        backtest(df, cfg)
    else:
        run_live(cfg)


if __name__ == "__main__":
    sys.exit(main())
