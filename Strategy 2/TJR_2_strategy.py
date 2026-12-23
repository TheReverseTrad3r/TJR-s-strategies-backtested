import argparse

import numpy as np
import pandas as pd

MIN = 60_000
HOUR = 3_600_000
CLOCK_SHIFT = 7 * HOUR
TIMEFRAMES = {"1H": (60, 0), "4H": (240, 60)}

PIVOT_K = 2
LIQUIDITY_LOOKBACK = 120
LEG_LOOKBACK = 60
INVERSION_WINDOW = 30
ENTRY_WINDOW = 30
TICK = 0.25
MIN_RR = 1.0
FALLBACK_RR = 2.0
CHUNK = 20_000


def load_bars(path):
    df = pd.read_parquet(path) if path.lower().endswith(".parquet") else pd.read_csv(path)
    ny = pd.to_datetime(df["time"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    t = ny.to_numpy().astype("datetime64[ms]").astype(np.int64) + CLOCK_SHIFT
    out = pd.DataFrame({"t": t, "o": df["open"].astype(float).to_numpy(), "h": df["high"].astype(float).to_numpy(),
                        "l": df["low"].astype(float).to_numpy(), "c": df["close"].astype(float).to_numpy()})
    return out.drop_duplicates("t", keep="last").sort_values("t").reset_index(drop=True)


def to_utc(ms):
    ny = pd.to_datetime(np.asarray(ms, dtype=np.int64) - CLOCK_SHIFT, unit="ms")
    return pd.DatetimeIndex(ny).tz_localize("America/New_York", ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")


def resample(b, minutes, offset_minutes=0):
    step = minutes * MIN
    off = offset_minutes * MIN
    k = (b.t.to_numpy(np.int64) - off) // step * step + off
    g = b.assign(k=k).groupby("k")
    r = pd.DataFrame({"o": g.o.first(), "h": g.h.max(), "l": g.l.min(), "c": g.c.last(), "tc": g.t.max() + MIN})
    r.index.name = "t"
    return r.reset_index()


def pivots(h, l, k=PIVOT_K):
    n = len(h)
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    if n > 2 * k:
        hw = np.lib.stride_tricks.sliding_window_view(h, 2 * k + 1)
        lw = np.lib.stride_tricks.sliding_window_view(l, 2 * k + 1)
        ph[k:n - k] = (h[k:n - k] >= hw.max(1)) & (h[k:n - k] > hw[:, :k].max(1))
        pl[k:n - k] = (l[k:n - k] <= lw.min(1)) & (l[k:n - k] < lw[:, :k].min(1))
    return ph, pl


def fvg_stack(o, h, l, c, q):
    top, bottom, first = l[q - 2], h[q], q
    k = q - 1
    while k >= 2:
        if not c[k] < o[k]:
            break
        if h[k] < l[k - 2]:
            top = max(top, l[k - 2])
            bottom = min(bottom, h[k])
            first = k
        k -= 1
    return float(top), float(bottom), first


def take_profit(h, ph, now, entry, stop):
    risk = entry - stop
    best = None
    a = max(0, now - LIQUIDITY_LOOKBACK)
    for q in np.flatnonzero(ph[a:now - PIVOT_K + 1]) + a:
        lv = h[q]
        if lv <= entry or h[q + 1:now + 1].max(initial=-np.inf) >= lv:
            continue
        if lv - entry >= MIN_RR * risk and (best is None or lv < best):
            best = lv
    if best is not None:
        return float(best), "liquidity"
    return float(entry + FALLBACK_RR * risk), "fallback"


def scan_side(b, side):
    s = 1 if side > 0 else -1
    t = b.t.to_numpy(np.int64)
    tc = b.tc.to_numpy(np.int64)
    if s > 0:
        o, h, l, c = (b[k].to_numpy(np.float64) for k in ("o", "h", "l", "c"))
    else:
        o, h, l, c = -b.o.to_numpy(np.float64), -b.l.to_numpy(np.float64), -b.h.to_numpy(np.float64), -b.c.to_numpy(np.float64)
    n = len(t)
    ph, pl = pivots(h, l)
    fvg_against = np.zeros(n, bool)
    fvg_with = np.zeros(n, bool)
    fvg_against[2:] = h[2:] < l[:-2]
    fvg_with[2:] = l[2:] > h[:-2]
    levels = []
    signals = []
    st = None
    for i in range(n):
        j = i - PIVOT_K
        if j >= 0 and pl[j]:
            levels.append((float(l[j]), j))
        levels = [(lv, jj) for lv, jj in levels if i - jj <= LIQUIDITY_LOOKBACK]
        swept = [(lv, jj) for lv, jj in levels if l[i] < lv]
        if swept:
            levels = [(lv, jj) for lv, jj in levels if l[i] >= lv]
            if st is not None and st["stage"] == "entry":
                st = None
            if st is not None:
                st["level"], st["level_bar"] = max(swept)
            if st is None:
                lv, jj = max(swept)
                st = dict(stage="inversion", sweep_bar=i, level=lv, level_bar=jj, ext=float(l[i]), ext_bar=i)
        if st is None:
            continue
        if st["stage"] == "inversion":
            if l[i] < st["ext"]:
                st["ext"], st["ext_bar"] = float(l[i]), i
            if i - st["sweep_bar"] > INVERSION_WINDOW:
                st = None
                continue
            hi = min(st["ext_bar"], i - PIVOT_K)
            lo = max(st["ext_bar"] - LEG_LOOKBACK, 2)
            ks = [k for k in range(hi, lo, -1) if ph[k]]
            start = ks[0] if ks else lo
            qs = [q for q in range(min(st["ext_bar"] + 1, i - 1), start, -1) if fvg_against[q]]
            if not qs:
                continue
            top, bottom, first = fvg_stack(o, h, l, c, qs[0])
            if c[qs[0] + 1:i].max(initial=-np.inf) > top:
                continue
            if c[i] > top:
                st.update(stage="entry", inv_bar=i, stack=(top, bottom), gap=None)
            continue
        if c[i] < st["ext"] or i - st["inv_bar"] > ENTRY_WINDOW:
            st = None
            continue
        g = st["gap"]
        if g is not None and c[i] < g[1]:
            st["gap"] = g = None
        if g is not None and l[i] <= g[0] and c[i] > o[i] and c[i] > g[0]:
            entry, stop = float(c[i]), st["ext"] - TICK
            if entry - stop > 4 * TICK:
                tp, kind = take_profit(h, ph, i, entry, stop)
                top, bottom = st["stack"]
                signals.append(dict(side=s, t_signal=int(tc[i]), ref=s * entry, sl=s * stop, tp=s * tp, tp_kind=kind,
                                    level=s * st["level"], t_sweep=int(t[st["ext_bar"]]), sweep_extreme=s * st["ext"],
                                    zone_low=min(s * top, s * bottom), zone_high=max(s * top, s * bottom),
                                    t_inversion=int(tc[st["inv_bar"]]), gap_low=min(s * g[0], s * g[1]),
                                    gap_high=max(s * g[0], s * g[1])))
                st = None
                continue
        if fvg_with[i] and i - 2 >= st["ext_bar"]:
            st["gap"] = (float(l[i]), float(h[i - 2]), i)
    return signals


def generate_signals(m1, tf):
    minutes, offset = TIMEFRAMES[tf]
    b = resample(m1, minutes, offset)
    out = []
    for side in (1, -1):
        for sg in scan_side(b, side):
            sg["tf"] = tf
            out.append(sg)
    out.sort(key=lambda r: r["t_signal"])
    return out


def first_exit(t, h, l, k, side, sl, tp):
    while k < len(t):
        e = min(k + CHUNK, len(t))
        if side > 0:
            hit = np.flatnonzero((l[k:e] <= sl) | (h[k:e] >= tp))
        else:
            hit = np.flatnonzero((h[k:e] >= sl) | (l[k:e] <= tp))
        if len(hit):
            j = k + int(hit[0])
            stop = l[j] <= sl if side > 0 else h[j] >= sl
            return j, (sl, "stop loss") if stop else (tp, "take profit")
        k = e
    return None, (None, "end of data")


def manage(m1, signals):
    t = m1.t.to_numpy(np.int64)
    o, h, l, c = (m1[k].to_numpy(np.float64) for k in ("o", "h", "l", "c"))
    trades = []
    busy = {}
    for sg in signals:
        key = (sg["tf"], sg["side"])
        if sg["t_signal"] < busy.get(key, -1):
            continue
        k = int(np.searchsorted(t, sg["t_signal"]))
        if k >= len(t):
            continue
        side, sl, tp, entry = sg["side"], sg["sl"], sg["tp"], float(o[k])
        if (side > 0 and not sl < entry < tp) or (side < 0 and not tp < entry < sl):
            continue
        j, (px, why) = first_exit(t, h, l, k, side, sl, tp)
        if j is None:
            j, px = len(t) - 1, float(c[-1])
        risk = abs(entry - sl)
        trades.append(dict(tf=sg["tf"], side=side, t_signal=sg["t_signal"], t_in=int(t[k]), entry=entry, sl=sl, tp=tp,
                           t_out=int(t[j]), exit=float(px), reason=why, r=side * (px - entry) / risk,
                           rr=abs(tp - entry) / risk))
        busy[key] = int(t[j]) + MIN
    return trades


def fmt(ms):
    return to_utc(ms).strftime("%Y-%m-%d %H:%M:%S")


def main():
    ap = argparse.ArgumentParser(description="TJR - Strategy #2 (liquidity sweep, inverse FVG, continuation FVG)")
    ap.add_argument("--bars", required=True, help="1-minute bars (csv or parquet): time (UTC), open, high, low, close")
    ap.add_argument("--timeframes", nargs="+", default=["1H", "4H"], choices=list(TIMEFRAMES))
    ap.add_argument("--signals-out", default="TJR_2_signals.csv")
    ap.add_argument("--trades-out", default="TJR_2_trades.csv")
    a = ap.parse_args()
    m1 = load_bars(a.bars)
    signals = []
    for tf in a.timeframes:
        signals += generate_signals(m1, tf)
    signals.sort(key=lambda r: (r["tf"], r["t_signal"]))
    sg = pd.DataFrame(signals)
    pd.DataFrame({
        "Timeframe": sg.tf, "Direction": np.where(sg.side > 0, "Long", "Short"),
        "Signal time (UTC)": fmt(sg.t_signal), "Signal candle close": sg.ref.round(2),
        "Stop loss": sg.sl.round(2), "Take profit": sg.tp.round(2), "Take profit type": sg.tp_kind,
        "Swept level": sg.level.round(2), "Sweep time (UTC)": fmt(sg.t_sweep), "Swept extreme": sg.sweep_extreme.round(2),
        "Inverted FVG zone low": sg.zone_low.round(2), "Inverted FVG zone high": sg.zone_high.round(2),
        "Inversion candle close (UTC)": fmt(sg.t_inversion), "Continuation FVG low": sg.gap_low.round(2),
        "Continuation FVG high": sg.gap_high.round(2),
    }).to_csv(a.signals_out, index=False)
    tr = pd.DataFrame(manage(m1, signals))
    pd.DataFrame({
        "Timeframe": tr.tf, "Direction": np.where(tr.side > 0, "Long", "Short"),
        "Entry time (UTC)": fmt(tr.t_in), "Entry": tr.entry.round(2), "Stop loss": tr.sl.round(2),
        "Take profit": tr.tp.round(2), "Planned risk/reward": tr.rr.round(2), "Exit time (UTC)": fmt(tr.t_out),
        "Exit": tr.exit.round(2), "Exit reason": tr.reason, "Result (R)": tr.r.round(3),
    }).to_csv(a.trades_out, index=False)
    print(f"{len(sg)} signals, {len(tr)} trades, total {tr.r.sum():+.2f} R")


if __name__ == "__main__":
    main()
