#!/usr/bin/env python3
"""
trend_bot.py - ربات هشدار «دنبال‌کردن روند» طلا روی کندل 1 ساعته

منطق (همان که روی 4.5 سال داده آزمایش شد):
  - ورود خرید: کلوز کندل 1H بالاتر از بالاترین سقف N کندل قبلی (پیش‌فرض N=20؛ حدود 1.8 ورود در هفته)
  - ورود فروش: کلوز زیر پایین‌ترین کف N کندل قبلی (پیش‌فرض خاموش؛ در آزمون برتری نشان نداد)
  - حد ضرر اولیه: 3 برابر ATR(14) از قیمت ورود
  - حد سود ندارد؛ حد ضرر شناور: بعد از هر کندل به اندازه کلوز ∓ 3×ATR بالا (یا پایین) می‌آید
  - هر بار حد ضرر شناور به‌اندازه کافی جابه‌جا شد، پیام «حد ضرر را به ... ببرید» می‌آید
  - وقتی حد ضرر شناور خورد، پیام خروج و آمار می‌آید
  - کندل‌های آخر هفته (داده بی‌حرکت) نادیده گرفته می‌شوند

حالت‌ها:
  python trend_bot.py --once            یک بار اجرا (برای GitHub Actions)
  python trend_bot.py --test-telegram   پیام تست
  python trend_bot.py --replay فایل.csv  بازپخش روی داده تاریخی (برای راستی‌آزمایی)

این ربات سفارش باز نمی‌کند؛ فقط هشدار می‌فرستد. سودآوری تضمین نیست.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

log = logging.getLogger("trend_bot")
STATE_FILE = Path(os.getenv("TREND_STATE_FILE", "trend_state.json"))
H1 = pd.Timedelta("1h")


def _e(name: str, default):
    v = os.getenv(name)
    return default if v in (None, "") else type(default)(v)


@dataclass
class Config:
    symbol: str = "XAU/USD"
    donchian_n: int = _e("DONCHIAN_N", 20)
    atr_period: int = 14
    atr_mult: float = _e("ATR_MULT", 3.0)
    allow_short: bool = os.getenv("ALLOW_SHORT", "0") == "1"
    update_step_atr: float = _e("UPDATE_STEP_ATR", 1.0)  # پیام به‌روزرسانی فقط وقتی حد ضرر حداقل این‌قدر (×ATR) جابه‌جا شود
    max_catchup_bars: int = _e("MAX_CATCHUP_BARS", 48)
    cost_usd: float = _e("COST_USD", 0.5)  # هزینه فرضی هر معامله (اسپرد+لغزش) برای آمار خالص
    account_balance: float = _e("ACCOUNT_BALANCE", 0.0)  # اگر بدهید، حجم پیشنهادی هم نوشته می‌شود
    risk_pct: float = _e("RISK_PCT", 1.0)
    contract_oz: float = _e("CONTRACT_OZ", 100.0)  # اونس در هر لات (برای بیشتر بروکرها 100)
    # نقاط مرجع (نه حد سود): ضریب R و احتمال تجربی لمس قبل از خوردن حد ضرر شناور (فقط خرید، آزمون 4.5 ساله)
    # کلید: طول کانال -> (تعداد معامله، احتمال لمس +1R، +2R، +3R، +5R)
    touch_levels: tuple = (1.0, 2.0, 3.0, 5.0)
    touch_table = {20: (420, 0.45, 0.24, 0.12, 0.05), 15: (494, 0.43, 0.24, 0.13, 0.05)}
    tz: str = "Asia/Tehran"


# ----------------------------------------------------------------------------
# داده
# ----------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """کندل‌های آخر هفته (بازار بسته؛ قیمت تقریباً ثابت) و تکراری‌ها را حذف می‌کند."""
    d, hr = df.index.dayofweek, df.index.hour
    df = df[~((d == 5) | ((d == 6) & (hr < 22)) | ((d == 4) & (hr >= 22)))]
    return df[~df.index.duplicated()].sort_index()


def fetch(cfg: Config, size: int = 700) -> pd.DataFrame:
    key = os.environ["TWELVEDATA_API_KEY"]
    r = requests.get(
        "https://api.twelvedata.com/time_series",
        params={"symbol": cfg.symbol, "interval": "1h", "outputsize": size, "apikey": key,
                "order": "ASC", "timezone": "UTC"},
        timeout=30,
    )
    j = r.json()
    if "values" not in j:
        raise RuntimeError(f"Twelve Data error: {j}")
    df = pd.DataFrame(j["values"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    df = clean(df.set_index("datetime")[["open", "high", "low", "close"]])
    now = pd.Timestamp.now(tz="UTC")
    if len(df) and df.index[-1] + H1 > now:  # کندل در حال تشکیل
        df = df.iloc[:-1]
    return df


def indicators(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = df.copy()
    pc = df["close"].shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(cfg.atr_period).mean()
    df["hi"] = df["high"].rolling(cfg.donchian_n).max().shift(1)
    df["lo"] = df["low"].rolling(cfg.donchian_n).min().shift(1)
    return df


# ----------------------------------------------------------------------------
# موتور معامله (همان منطق آزمون تاریخی)
# ----------------------------------------------------------------------------
def new_state() -> dict:
    return {"pos": 0, "entry": 0.0, "stop": 0.0, "risk": 0.0, "entry_ts": None,
            "notified_stop": 0.0, "last_ts": None, "trades": []}


def process_bar(state: dict, ts, o: float, h: float, l: float, c: float, atr: float,
                hi: float, lo: float, cfg: Config) -> list[dict]:
    """یک کندل بسته‌شده را پردازش می‌کند و رویدادها (ورود، به‌روزرسانی حد ضرر، خروج) را برمی‌گرداند."""
    ev: list[dict] = []
    pos = state["pos"]
    if pos != 0:
        stop = state["stop"]
        hit = (pos == 1 and l <= stop) or (pos == -1 and h >= stop)
        if hit:
            px = min(o, stop) if pos == 1 else max(o, stop)
            risk = state["risk"]
            rg = (px - state["entry"]) * pos / risk
            rn = rg - cfg.cost_usd / risk
            trade = {"entry_ts": state["entry_ts"], "exit_ts": str(ts), "dir": pos, "entry": state["entry"],
                     "exit": px, "risk": risk, "R": round(rg, 3), "Rn": round(rn, 3)}
            state["trades"].append(trade)
            state["trades"] = state["trades"][-500:]
            ev.append({"type": "exit", "ts": ts, "trade": trade})
            state.update(pos=0, entry=0.0, stop=0.0, risk=0.0, entry_ts=None, notified_stop=0.0)
        else:
            new = max(stop, c - cfg.atr_mult * atr) if pos == 1 else min(stop, c + cfg.atr_mult * atr)
            state["stop"] = new
            if abs(new - state["notified_stop"]) >= cfg.update_step_atr * atr:
                ev.append({"type": "update", "ts": ts, "dir": pos, "old": state["notified_stop"], "stop": new,
                           "close": c, "R_float": (c - state["entry"]) * pos / state["risk"],
                           "entry": state["entry"], "risk": state["risk"]})
                state["notified_stop"] = new
    if state["pos"] == 0 and not (math.isnan(atr) or math.isnan(hi) or math.isnan(lo)):
        d = 1 if c > hi else (-1 if (cfg.allow_short and c < lo) else 0)
        if d != 0:
            risk = cfg.atr_mult * atr
            stop = c - risk if d == 1 else c + risk
            state.update(pos=d, entry=c, stop=stop, risk=risk, entry_ts=str(ts), notified_stop=stop)
            ev.append({"type": "entry", "ts": ts, "dir": d, "entry": c, "stop": stop, "risk": risk,
                       "atr": atr, "level": hi if d == 1 else lo})
    return ev


def process_df(state: dict, df: pd.DataFrame, cfg: Config, start_after=None, max_bars: int | None = None) -> list[dict]:
    """کندل‌های جدید (بعد از start_after) را به ترتیب پردازش می‌کند. پیام‌های به‌روزرسانی قدیمی ادغام می‌شوند."""
    mask = np.ones(len(df), dtype=bool) if start_after is None else (df.index > start_after)
    pos_idx = np.where(mask)[0]
    if max_bars:
        pos_idx = pos_idx[-max_bars:]
    out: list[dict] = []
    pending = None
    for i in pos_idx:
        r = df.iloc[i]
        for e in process_bar(state, df.index[i], r.open, r.high, r.low, r.close, r.atr, r.hi, r.lo, cfg):
            if e["type"] == "update":
                pending = e
            else:
                pending = None
                out.append(e)
        state["last_ts"] = str(df.index[i])
    if pending is not None and state["pos"] != 0:
        out.append(pending)
    return out


# ----------------------------------------------------------------------------
# پیام‌ها
# ----------------------------------------------------------------------------
def _stats(state: dict) -> str:
    tr = state["trades"]
    if not tr:
        return ""
    n = len(tr)
    w = sum(1 for t in tr if t["Rn"] > 0)
    tot = sum(t["Rn"] for t in tr)
    return f"آمار ربات تاکنون: {n} معامله | برد {w} ({w / n:.0%}) | مجموع R خالص {tot:+.1f}"


def _lots(cfg: Config, risk: float) -> str:
    if cfg.account_balance > 0:
        lots = cfg.account_balance * cfg.risk_pct / 100 / (risk * cfg.contract_oz)
        return f"حجم پیشنهادی برای ریسک {cfg.risk_pct:g}٪: حدود {lots:.2f} لات (فرض: هر لات {cfg.contract_oz:g} اونس)"
    return (f"حجم (لات) = (ریسک {cfg.risk_pct:g}٪ سرمایه) ÷ (فاصله حد ضرر به دلار × {cfg.contract_oz:g}). "
            "مقدار هر لات را برای بروکر خودتان چک کنید.")


def fmt_event(ev: dict, state: dict, cfg: Config, now=None, last_price: float | None = None) -> str:
    tz = ZoneInfo(cfg.tz)
    close_time = (ev["ts"] + H1).tz_convert(tz).strftime("%H:%M")
    delay = None
    if now is not None:
        delay = max((now - (ev["ts"] + H1)).total_seconds() / 60, 0)
    late = f"\n⏱ ارسال حدود {delay:.0f} دقیقه بعد از کلوز کندل." if delay and delay >= 10 else ""
    if ev["type"] == "entry":
        side = "خرید 🟢" if ev["dir"] == 1 else "فروش 🔴"
        brk = "بالاترین سقف" if ev["dir"] == 1 else "پایین‌ترین کف"
        lines = [
            f"{side} | سیگنال روند 1 ساعته (طلا)",
            f"دلیل: کلوز 1H بیرون از {brk} {cfg.donchian_n} کندل اخیر ({ev['level']:.2f})",
            f"ورود: حدود {ev['entry']:.2f} (قیمت کلوز کندل)",
            f"حد ضرر اولیه: {ev['stop']:.2f} (فاصله {ev['risk']:.1f} دلار = {cfg.atr_mult:g}×ATR)",
            "حد سود: ندارد. حد ضرر شناور را با هر پیام «به‌روزرسانی» جابه‌جا کنید.",
            _lots(cfg, ev["risk"]),
            f"ساعت کلوز کندل (تهران): {close_time}",
        ]
        row = cfg.touch_table.get(cfg.donchian_n)
        if ev["dir"] == 1 and row:
            lines.append("🎯 نقاط مرجع (حد سود نیستند) و احتمال تاریخی لمس قبل از خوردن حد ضرر شناور:")
            for k, pr in zip(cfg.touch_levels, row[1:]):
                lines.append(f"  +{k:g}R = {ev['entry'] + k * ev['risk']:.2f} (حدود +{k * ev['risk']:.0f} دلار): احتمال {pr:.0%}")
            lines.append(f"(از {row[0]} معامله گذشته؛ تضمین نیست. معامله با حد ضرر شناور بسته می‌شود و بستن زودهنگام در آزمون بازدهی را کم کرد.)")
        if last_price is not None:
            lines.append(f"آخرین قیمت: {last_price:.2f}")
            away = abs(last_price - ev["entry"]) / ev["risk"]
            if away > 0.5:
                lines.append("⚠️ قیمت بیش از نصف فاصله حد ضرر از ورود دور شده؛ ورود دیرهنگام است.")
        return "\n".join(lines) + late
    if ev["type"] == "update":
        side = "خرید" if ev["dir"] == 1 else "فروش"
        locked = (ev["stop"] - ev["entry"]) * ev["dir"]
        if locked > 0:
            lock_line = (f"اگر قیمت به این حد ضرر برسد، معامله با سود حدود {locked:.1f} دلار "
                         f"({locked * 10:.0f} پیپ، {locked / ev['risk']:+.2f}R) بسته می‌شود.")
        else:
            lock_line = f"هنوز سودی قفل نشده؛ این حد ضرر {-locked:.1f} دلار زیر ورود است."
        return (f"🔧 به‌روزرسانی حد ضرر شناور ({side})\n"
                f"حد ضرر را به {ev['stop']:.2f} ببرید (قبلی {ev['old']:.2f})\n"
                f"{lock_line}\n"
                f"قیمت کلوز: {ev['close']:.2f} | سود شناور: {ev['R_float']:+.2f}R\n"
                f"ساعت کلوز کندل (تهران): {close_time}") + late
    t = ev["trade"]
    side = "خرید" if t["dir"] == 1 else "فروش"
    icon = "✅" if t["Rn"] > 0 else "❌"
    return (f"🏁 {icon} معامله {side} با حد ضرر شناور بسته شد\n"
            f"ورود {t['entry']:.2f} ← خروج حدود {t['exit']:.2f}\n"
            f"نتیجه: {(t['exit'] - t['entry']) * t['dir']:+.1f} دلار ({t['R']:+.2f}R) | بعد از هزینه فرضی {cfg.cost_usd:g}$: {t['Rn']:+.2f}R\n"
            "اگر حد ضرر را در متاتریدر گذاشته بودید، خودکار بسته شده است.\n"
            f"{_stats(state)}") + late


def send_telegram(text: str) -> None:
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat = os.environ["TELEGRAM_CHAT_ID"]
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      json={"chat_id": chat, "text": text, "disable_web_page_preview": True}, timeout=20)
    r.raise_for_status()


def _send(text: str) -> None:
    try:
        send_telegram(text)
    except Exception as e:  # noqa: BLE001
        log.error("ارسال تلگرام ناموفق بود: %s", e)


# ----------------------------------------------------------------------------
# وضعیت و اجرا
# ----------------------------------------------------------------------------
def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            s = json.loads(STATE_FILE.read_text())
            base = new_state()
            base.update(s)
            return base
        except Exception:
            log.warning("فایل وضعیت خراب بود؛ از اول شروع می‌شود")
    return new_state()


def save_state(s: dict) -> None:
    STATE_FILE.write_text(json.dumps(s, ensure_ascii=False))


def run_once(cfg: Config, df: pd.DataFrame | None = None, now=None, send=_send) -> list[str]:
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    state = load_state()
    df = indicators(fetch(cfg) if df is None else df, cfg)
    if df.empty:
        return []
    msgs: list[str] = []
    if state["last_ts"] is None:  # اولین اجرا: از کندل بعدی شروع می‌کنیم، نه از تاریخچه
        state["last_ts"] = str(df.index[-1])
        save_state(state)
        msgs.append("✅ ربات روند 1 ساعته فعال شد. از کندل‌های بعدی سیگنال می‌دهد (معمولاً چند سیگنال در ماه، با ضررهای متوالی عادی).")
        for m in msgs:
            send(m)
        return msgs
    last = pd.Timestamp(state["last_ts"])
    events = process_df(state, df, cfg, start_after=last, max_bars=cfg.max_catchup_bars)
    last_price = float(df.close.iloc[-1])
    for ev in events:
        m = fmt_event(ev, state, cfg, now=now, last_price=last_price)
        msgs.append(m)
        send(m)
    save_state(state)
    return msgs


def replay(path: str, cfg: Config) -> dict:
    df = clean(pd.read_csv(path, index_col=0, parse_dates=True))
    df = indicators(df, cfg)
    state = new_state()
    process_df(state, df, cfg)
    return state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--test-telegram", action="store_true")
    ap.add_argument("--replay", metavar="CSV")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = Config()
    if a.test_telegram:
        send_telegram("✅ ربات روندی طلا به تلگرام وصل شد.")
        print("پیام تست ارسال شد.")
    elif a.replay:
        st = replay(a.replay, cfg)
        tr = st["trades"]
        print(f"معاملات: {len(tr)} | مجموع R خالص: {sum(t['Rn'] for t in tr):+.1f}")
    else:
        run_once(cfg)


if __name__ == "__main__":
    sys.exit(main())
