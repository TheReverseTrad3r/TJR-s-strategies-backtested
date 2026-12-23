import argparse

import numpy as np
import pandas as pd

MIN = 60_000
HOUR = 3_600_000
DAY = 86_400_000
CLOCK_SHIFT = 7 * HOUR


def ny(hhmm):
    return ((hhmm // 100) * 60 + hhmm % 100) * MIN + CLOCK_SHIFT


PIVOT_K = 2
SWEEP_LOOKBACK_DAYS = 5
SWEEP_TIMEFRAMES = (60, 240)
SMT_TIMEFRAMES = (5, 15, 60)
SESSION_START = 1 * HOUR
SMT_END = ny(1200)
ENTRY_START = ny(950)
ENTRY_END = ny(1200)
FLAT_TIME = ny(1600)
SWEEP_BEFORE_SMT = 30 * MIN
TICK = 0.25
MIN_RR = 1.5
EXTENSION = 1.618
MAX_TRADES_PER_DAY = 3
MAX_ENTRY_DELAY = 3 * MIN
CHUNK = 20_000
NAMES = ("NQ", "ES")


def load_bars(path):
    df = pd.read_parquet(path) if path.lower().endswith(".parquet") else pd.read_csv(path)
    local = pd.to_datetime(df["time"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    t = local.to_numpy().astype("datetime64[ms]").astype(np.int64) + CLOCK_SHIFT
    out = pd.DataFrame({"t": t, "o": df["open"].astype(float).to_numpy(), "h": df["high"].astype(float).to_numpy(),
                        "l": df["low"].astype(float).to_numpy(), "c": df["close"].astype(float).to_numpy()})
    return out.drop_duplicates("t", keep="last").sort_values("t").reset_index(drop=True)


def to_utc(ms):
    local = pd.to_datetime(np.asarray(ms, dtype=np.int64) - CLOCK_SHIFT, unit="ms")
    return pd.DatetimeIndex(local).tz_localize("America/New_York", ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")


def resample(b, minutes):
    step = minutes * MIN
    k = b.t.to_numpy(np.int64) // step * step
    g = b.assign(k=k).groupby("k")
    r = pd.DataFrame({"o": g.o.first(), "h": g.h.max(), "l": g.l.min(), "c": g.c.last()})
    r.index.name = "t"
    r = r.reset_index()
    r["tc"] = r.t + step
    return r


def pivots(h, l, k=PIVOT_K):
    n = len(h)
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    if n > 2 * k:
        hw = np.lib.stride_tricks.sliding_window_view(h, 2 * k + 1)
        lw = np.lib.stride_tricks.sliding_window_view(l, 2 * k + 1)
        mh = h[k:n - k]
        ml = l[k:n - k]
        ph[k:n - k] = (mh >= hw.max(1)) & (mh > hw[:, :k].max(1))
        pl[k:n - k] = (ml <= lw.min(1)) & (ml < lw[:, :k].min(1))
    return ph, pl


class Scanner:
    def __init__(self, x, block=1024):
        self.x = x
        self.block = block
        starts = np.arange(0, len(x), block)
        self.mn = np.minimum.reduceat(x, starts)
        self.mx = np.maximum.reduceat(x, starts)

    def first(self, i0, i1, level, above):
        x, B = self.x, self.block
        if i1 <= i0:
            return -1
        b0, b1 = i0 // B, (i1 - 1) // B
        if b1 - b0 <= 2:
            seg = x[i0:i1]
            hit = np.flatnonzero(seg >= level if above else seg <= level)
            return i0 + int(hit[0]) if len(hit) else -1
        e0 = (b0 + 1) * B
        seg = x[i0:e0]
        hit = np.flatnonzero(seg >= level if above else seg <= level)
        if len(hit):
            return i0 + int(hit[0])
        blk = self.mx[b0 + 1:b1] if above else self.mn[b0 + 1:b1]
        hb = np.flatnonzero(blk >= level if above else blk <= level)
        if len(hb):
            k = (b0 + 1 + int(hb[0])) * B
            seg = x[k:k + B]
            hit = np.flatnonzero(seg >= level if above else seg <= level)
            return k + int(hit[0])
        k = b1 * B
        seg = x[k:i1]
        hit = np.flatnonzero(seg >= level if above else seg <= level)
        return k + int(hit[0]) if len(hit) else -1


def htf_sweeps(m1):
    t = m1.t.to_numpy(np.int64)
    lo = Scanner(m1.l.to_numpy(np.float64))
    hi = Scanner(m1.h.to_numpy(np.float64))
    out = {1: [], -1: []}
    for tf in SWEEP_TIMEFRAMES:
        b = resample(m1, tf)
        ph, pl = pivots(b.h.to_numpy(), b.l.to_numpy())
        tc = b.tc.to_numpy(np.int64)
        for side, mask, col, sc, above in ((1, pl, "l", lo, False), (-1, ph, "h", hi, True)):
            for i in np.flatnonzero(mask):
                j = i + PIVOT_K
                if j >= len(b):
                    continue
                level = float(b[col].iat[i])
                c0 = int(np.searchsorted(t, tc[j]))
                c1 = int(np.searchsorted(t, tc[j] + SWEEP_LOOKBACK_DAYS * DAY))
                k = sc.first(c0, c1, level + (1e-6 if above else -1e-6), above)
                if k >= 0:
                    out[side].append((int(t[k]), level, tf, int(b.t.iat[i])))
    for s in out:
        out[s].sort()
    return out


class Market:
    def __init__(self, nq, es):
        self.m1 = {"NQ": nq, "ES": es}
        lo = max(int(b.t.iat[0]) for b in self.m1.values())
        hi = min(int(b.t.iat[-1]) for b in self.m1.values())
        for s in NAMES:
            b = self.m1[s]
            self.m1[s] = b[(b.t >= lo) & (b.t < hi)].reset_index(drop=True)
        self.sweeps = {s: htf_sweeps(self.m1[s]) for s in NAMES}
        self.tf = {}
        for tf in SMT_TIMEFRAMES:
            a = resample(self.m1["NQ"], tf)
            b = resample(self.m1["ES"], tf)
            self.tf[tf] = a.merge(b, on=["t", "tc"], suffixes=("_NQ", "_ES"))
        self.days = sorted(set((self.m1["NQ"].t // DAY).unique()) & set((self.m1["ES"].t // DAY).unique()))
        self._t = {}

    def day_slice(self, df, d):
        key = id(df)
        if key not in self._t:
            self._t[key] = df["t"].to_numpy(np.int64)
        t = self._t[key]
        i0 = int(np.searchsorted(t, d * DAY + SESSION_START))
        i1 = int(np.searchsorted(t, d * DAY + FLAT_TIME + 30 * MIN))
        return i0, i1


def side_sweeps(sweeps, side):
    rows = sweeps[side]
    if side > 0:
        return [(t, lv, tf, tp) for t, lv, tf, tp in rows]
    return [(t, -lv, tf, tp) for t, lv, tf, tp in rows]


def find_sweep(sw_times, sw_rows, t_from, t_to):
    i = int(np.searchsorted(sw_times, t_from))
    if i < len(sw_times) and sw_times[i] <= t_to:
        return sw_rows[i]
    return None


def smt_events(mk, d, tf, x, y, side):
    j = mk.tf[tf]
    i0, i1 = mk.day_slice(j, d)
    i0 = max(0, i0 - 60)
    sub = j.iloc[i0:i1]
    if len(sub) < 2 * PIVOT_K + 3:
        return []
    if side > 0:
        hx, lx = sub[f"h_{x}"].to_numpy(), sub[f"l_{x}"].to_numpy()
        ly = sub[f"l_{y}"].to_numpy()
    else:
        hx, lx = -sub[f"l_{x}"].to_numpy(), -sub[f"h_{x}"].to_numpy()
        ly = -sub[f"h_{y}"].to_numpy()
    t = sub.t.to_numpy(np.int64)
    tc = sub.tc.to_numpy(np.int64)
    _, pl = pivots(hx, lx)
    ev = []
    for p in np.flatnonzero(pl):
        L1 = lx[p]
        m = p + PIVOT_K + 1
        while m < len(lx) and lx[m] >= L1:
            m += 1
        if m >= len(lx):
            continue
        if not (d * DAY + SESSION_START <= tc[m] <= d * DAY + SMT_END):
            continue
        a, b = max(0, p - PIVOT_K), p + PIVOT_K + 1
        y1 = float(ly[a:b].min())
        ty1 = int(t[a + int(np.argmin(ly[a:b]))])
        if ly[b:m + 1].min() <= y1:
            continue
        ev.append(dict(tf=tf, t1=int(t[p]), L1=float(L1), Y1=y1, tY1=ty1, t_smt=int(tc[m]), y_from=int(t[b])))
    return ev


def day_arrays(mk, d, sym, side):
    df = mk.m1[sym]
    i0, i1 = mk.day_slice(df, d)
    sub = df.iloc[max(0, i0 - 600):i1]
    t = sub.t.to_numpy(np.int64)
    if side > 0:
        return t, sub.o.to_numpy(np.float64), sub.h.to_numpy(np.float64), sub.l.to_numpy(np.float64), sub.c.to_numpy(np.float64)
    return t, -sub.o.to_numpy(np.float64), -sub.l.to_numpy(np.float64), -sub.h.to_numpy(np.float64), -sub.c.to_numpy(np.float64)


def liquidity(hh, ph, tt, t_from, now, above, entry, stop, p_low, h_ext):
    risk = entry - stop
    best = None
    q0 = int(np.searchsorted(tt, t_from))
    for q in np.flatnonzero(ph[q0:now + 1]) + q0:
        if q + PIVOT_K > now:
            continue
        lv = hh[q]
        if lv <= above or hh[q + 1:now + 1].max(initial=-np.inf) >= lv:
            continue
        if lv - entry >= MIN_RR * risk and (best is None or lv < best):
            best = lv
    if best is not None:
        return float(best), "liquidity"
    ext = p_low + EXTENSION * (h_ext - p_low)
    if ext - entry >= MIN_RR * risk:
        return float(ext), "extension"
    return float(entry + MIN_RR * risk), "minimum"


def walk(d, ev, x, side, X, Y, sweep_index):
    tx, ox, hx, lx, cx = X
    ty, oy, hy, ly, cy = Y
    s0 = int(np.searchsorted(tx, ev["t1"]))
    i_start = int(np.searchsorted(tx, ev["t_smt"] - MIN))
    if s0 >= len(tx) or i_start >= len(tx):
        return []
    yi = int(np.searchsorted(ty, ev["y_from"]))
    if ly[yi:int(np.searchsorted(ty, tx[i_start]))].min(initial=np.inf) <= ev["Y1"]:
        return []
    ph, _ = pivots(hx, lx)
    L2, iL2 = lx[s0], s0
    h_ext = hx[s0]
    tapped, P, iP = False, None, -1
    bos, leg_low, leg_high, zone, touched = False, None, None, None, False
    last_struct = iL2
    end = int(np.searchsorted(tx, d * DAY + ENTRY_END))
    out = []
    for i in range(s0 + 1, end):
        j = int(np.searchsorted(ty, tx[i]))
        if tx[i] >= ev["y_from"] and j < len(ty) and ty[j] == tx[i] and ly[j] <= ev["Y1"]:
            break
        if lx[i] < L2:
            L2, iL2 = lx[i], i
            h_ext = hx[i]
            tapped, P, iP = False, None, -1
            bos, touched = False, False
            last_struct = i
            continue
        t_close = int(tx[i]) + MIN
        if not tapped:
            h_ext = max(h_ext, hx[i])
            eq = (L2 + h_ext) / 2.0
            if t_close > d * DAY + ENTRY_START and h_ext > L2 and lx[i] <= eq:
                tapped, P, iP = True, lx[i], i
        elif lx[i] < P:
            P, iP = lx[i], i
            bos, touched = False, False
            last_struct = i
        ref = None
        for q in range(i - PIVOT_K, s0, -1):
            if ph[q]:
                ref = q
                break
        fvg = None
        for q in range(min(i, last_struct + 1), s0 + 2, -1):
            if hx[q] < lx[q - 2]:
                fvg = q - 2
                break
        fresh = False
        if ref is not None and cx[i] > hx[ref] >= cx[i - 1]:
            fresh, kind, lvl, k0 = True, "break of structure", hx[ref], ref
        elif fvg is not None and cx[i] > lx[fvg] >= cx[i - 1]:
            fresh, kind, lvl, k0 = True, "inverse FVG", lx[fvg], fvg
        if fresh:
            bos = True
            leg_low = float(lx[k0:i + 1].min())
            leg_high = float(hx[i])
            touched = False
            trig = dict(trigger=kind, trigger_level=float(lvl), t_trigger=t_close)
            continue
        if bos:
            leg_high = max(leg_high, hx[i])
            zone = (leg_low + leg_high) / 2.0
            if lx[i] <= zone:
                touched = True
        if not (tapped and bos and touched):
            continue
        if t_close <= d * DAY + ENTRY_START or t_close < ev["t_smt"] or not cx[i] > ox[i]:
            continue
        sw = sweep_index(ev["t1"] - SWEEP_BEFORE_SMT, t_close)
        if sw is None:
            continue
        stop = P - TICK
        entry_ref = cx[i]
        if entry_ref - stop <= TICK:
            continue
        tp, tp_kind = liquidity(hx, ph, tx, d * DAY - DAY + SESSION_START, i, max(h_ext, leg_high), entry_ref, stop, P, h_ext)
        s = 1 if side > 0 else -1
        out.append(dict(symbol=x, side=s, day=int(d), t_signal=t_close, sl=s * stop, tp=s * tp, tp_kind=tp_kind,
                        ref=s * entry_ref, smt_tf=ev["tf"], t_smt=ev["t_smt"], trigger=trig["trigger"],
                        t_trigger=trig["t_trigger"], trigger_level=s * trig["trigger_level"], zone=s * float(zone),
                        sweep_time=int(sw[0]), sweep_level=s * float(sw[1]), sweep_tf=int(sw[2]), sweep_symbol=sw[4]))
        touched = False
    return out


def generate_signals(mk):
    sw_index = {}
    for side in (1, -1):
        rows = side_sweeps(mk.sweeps["NQ"], side) + side_sweeps(mk.sweeps["ES"], side)
        tags = ["NQ"] * len(mk.sweeps["NQ"][side]) + ["ES"] * len(mk.sweeps["ES"][side])
        order = np.argsort([r[0] for r in rows], kind="stable")
        rows = [rows[i] + (tags[i],) for i in order]
        sw_index[side] = (np.array([r[0] for r in rows], dtype=np.int64), rows)
    signals = []
    for d in mk.days:
        if pd.Timestamp(d * DAY, unit="ms").weekday() >= 5:
            continue
        for side in (1, -1):
            times, rows = sw_index[side]

            def sweep_index(a, b, times=times, rows=rows):
                return find_sweep(times, rows, a, b)

            for x, y in (("NQ", "ES"), ("ES", "NQ")):
                X = day_arrays(mk, d, x, side)
                Y = day_arrays(mk, d, y, side)
                if len(X[0]) < 100 or len(Y[0]) < 100:
                    continue
                seen = {}
                for tf in SMT_TIMEFRAMES:
                    for ev in smt_events(mk, d, tf, x, y, side):
                        for s in walk(d, ev, x, side, X, Y, sweep_index):
                            if s["t_signal"] not in seen:
                                s["other"] = y
                                seen[s["t_signal"]] = s
                signals.extend(seen.values())
    signals.sort(key=lambda r: (r["symbol"], r["t_signal"]))
    return signals


def manage(mk, signals):
    trades = []
    for sym in NAMES:
        m1 = mk.m1[sym]
        t = m1.t.to_numpy(np.int64)
        o, h, l = (m1[k].to_numpy(np.float64) for k in ("o", "h", "l"))
        by_day = {}
        for s in signals:
            if s["symbol"] == sym:
                by_day.setdefault(s["day"], []).append(s)
        for d, group in sorted(by_day.items()):
            busy, n = -1, 0
            t_flat = d * DAY + FLAT_TIME
            for sg in sorted(group, key=lambda r: r["t_signal"]):
                if sg["t_signal"] < busy or n >= MAX_TRADES_PER_DAY:
                    continue
                k = int(np.searchsorted(t, sg["t_signal"]))
                if k >= len(t) or t[k] - sg["t_signal"] > MAX_ENTRY_DELAY:
                    continue
                side, sl, tp, entry = sg["side"], sg["sl"], sg["tp"], float(o[k])
                if (side > 0 and not sl < entry < tp) or (side < 0 and not tp < entry < sl):
                    continue
                kf = int(np.searchsorted(t, t_flat))
                seg_h, seg_l = h[k:kf], l[k:kf]
                if side > 0:
                    hit = np.flatnonzero((seg_l <= sl) | (seg_h >= tp))
                else:
                    hit = np.flatnonzero((seg_h >= sl) | (seg_l <= tp))
                if len(hit):
                    j = k + int(hit[0])
                    stop = l[j] <= sl if side > 0 else h[j] >= sl
                    px, why = (sl, "stop loss") if stop else (tp, "take profit")
                else:
                    j = min(kf, len(t) - 1)
                    px, why = float(o[j]), "session close"
                risk = abs(entry - sl)
                trades.append(dict(symbol=sym, side=side, t_signal=sg["t_signal"], t_in=int(t[k]), entry=entry, sl=sl,
                                   tp=tp, t_out=int(t[j]), exit=float(px), reason=why, r=side * (px - entry) / risk,
                                   rr=abs(tp - entry) / risk))
                n += 1
                busy = int(t[j]) + MIN
                if why == "take profit":
                    n = MAX_TRADES_PER_DAY
    trades.sort(key=lambda r: r["t_in"])
    return trades


def fmt(ms):
    return to_utc(ms).strftime("%Y-%m-%d %H:%M:%S")


def main():
    ap = argparse.ArgumentParser(description="TJR - Strategy #1 (HTF sweep, SMT divergence, equilibrium, 1m BOS or inverse FVG)")
    ap.add_argument("--nq", required=True, help="NQ 1-minute bars (csv or parquet): time (UTC), open, high, low, close")
    ap.add_argument("--es", required=True, help="ES 1-minute bars (csv or parquet): time (UTC), open, high, low, close")
    ap.add_argument("--signals-out", default="TJR_1_signals.csv")
    ap.add_argument("--trades-out", default="TJR_1_trades.csv")
    a = ap.parse_args()
    mk = Market(load_bars(a.nq), load_bars(a.es))
    sg = pd.DataFrame(generate_signals(mk))
    pd.DataFrame({
        "Symbol": sg.symbol, "Direction": np.where(sg.side > 0, "Long", "Short"),
        "Signal time (UTC)": fmt(sg.t_signal), "Signal candle close": sg.ref.round(2),
        "Stop loss": sg.sl.round(2), "Take profit": sg.tp.round(2), "Take profit type": sg.tp_kind,
        "HTF sweep": sg.sweep_symbol + " " + (sg.sweep_tf // 60).astype(str) + "H " + sg.sweep_level.round(2).astype(str),
        "HTF sweep time (UTC)": fmt(sg.sweep_time), "SMT timeframe (min)": sg.smt_tf, "SMT with": sg.other,
        "SMT time (UTC)": fmt(sg.t_smt), "Trigger": sg.trigger, "Trigger level": sg.trigger_level.round(2),
        "Trigger time (UTC)": fmt(sg.t_trigger), "Equilibrium zone": sg.zone.round(2),
    }).to_csv(a.signals_out, index=False)
    tr = pd.DataFrame(manage(mk, sg.to_dict("records")))
    pd.DataFrame({
        "Symbol": tr.symbol, "Direction": np.where(tr.side > 0, "Long", "Short"),
        "Entry time (UTC)": fmt(tr.t_in), "Entry": tr.entry.round(2), "Stop loss": tr.sl.round(2),
        "Take profit": tr.tp.round(2), "Planned risk/reward": tr.rr.round(2), "Exit time (UTC)": fmt(tr.t_out),
        "Exit": tr.exit.round(2), "Exit reason": tr.reason, "Result (R)": tr.r.round(3),
    }).to_csv(a.trades_out, index=False)
    print(f"{len(sg)} signals, {len(tr)} trades, total {tr.r.sum():+.2f} R")


if __name__ == "__main__":
    main()
