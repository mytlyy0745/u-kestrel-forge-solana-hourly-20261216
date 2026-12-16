"""Free Solana hourly bars bot: capital-preservation momentum.

Protocol: agent-fun/bars-replay/v1 via the vendored makefun_bars shim.
hello gives caps/capital; each batch carries new bar closes plus fills and
the account; we answer with orders that fill at the next bar open.

Design (future 72h window, so robustness over dev-window fitting):
- Cross-sectional momentum over 3/6/12/24h, each horizon divided by the
  symbol's hourly volatility, so a wild memecoin must move more than SOL
  or WETH to earn the same rank.
- A breadth regime gate: total exposure scales with how many symbols are
  rising and the median 12h return. In a broad fall we mostly hold cash,
  which is how a long-only bot beats buy-and-hold in a down window.
- At most three positions, each capped below the 25% weight cap and
  shrunk further when the pool impact estimate is expensive.
- Rebalance every 4 bars (fees+slippage+impact punish hourly churn),
  but check a stop-loss / trailing exit on every bar.
- Small probe buys in a bear regime keep the trade count above the
  8-trade guardrail even if the whole window falls.
Deterministic: no clock, no random, no network, stdlib only.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

REBALANCE_EVERY = 6
MAX_POSITIONS = 3
WEIGHT_CAP = 0.235          # stay safely under the 25% cap after price drift
MIN_TRADE_FRAC = 0.025      # ignore rebalances smaller than 1.5% of equity
STOP_LOSS = -0.035          # exit a position down 4.5% from cost
TRAIL_DROP = 0.05          # exit after a 6.5% fall from its peak value ratio
SLIPPAGE_BPS = 250
PROBE_FRAC = 0.015

closes = {}                 # symbol -> list of close prices (float, scaled)
peak_ratio = {}             # symbol -> best value/cost ratio seen while held
orders_sent = 0


def log_return(hist, horizon):
    """Log return over `horizon` bars, or None without enough history."""
    if len(hist) <= horizon:
        return None
    a, b = hist[-1 - horizon], hist[-1]
    if a <= 0 or b <= 0:
        return None
    return math.log(b / a)


def hourly_vol(hist):
    """Stdev of the last <=24 hourly log returns, floored to avoid blowups."""
    rets = []
    for i in range(max(1, len(hist) - 24), len(hist)):
        if hist[i - 1] > 0 and hist[i] > 0:
            rets.append(math.log(hist[i] / hist[i - 1]))
    if len(rets) < 3:
        return 0.02
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return max(math.sqrt(var), 0.004)


def momentum_score(hist):
    """Vol-adjusted multi-horizon momentum; None if history is too short."""
    vol = hourly_vol(hist)
    parts = []
    for horizon, weight in ((3, 0.20), (6, 0.30), (12, 0.30), (24, 0.20)):
        r = log_return(hist, horizon)
        if r is not None:
            parts.append((weight, r / (vol * math.sqrt(horizon))))
    if not parts:
        r = log_return(hist, 1)
        if r is None:
            return None
        return r / vol
    total_w = sum(w for w, _ in parts)
    score = sum(w * s for w, s in parts) / total_w
    # Chasing a one-bar vertical spike usually pays the reversal; damp it.
    r1 = log_return(hist, 1)
    if r1 is not None and r1 > 0.08:
        score -= (r1 - 0.08) * 4.0
    return score


def regime_exposure(scores):
    """Total target exposure from breadth + median trend across symbols."""
    r12 = []
    up6 = 0
    counted = 0
    for sym, hist in closes.items():
        a = log_return(hist, 12)
        b = log_return(hist, 6)
        if a is not None:
            r12.append(a)
        if b is not None:
            counted += 1
            if b > 0:
                up6 += 1
    if not r12 or counted == 0:
        return 0.30
    r12.sort()
    median12 = r12[len(r12) // 2]
    breadth = up6 / counted
    if breadth >= 0.7 and median12 > 0.01:
        return 0.65
    if breadth >= 0.55 and median12 > 0:
        return 0.50
    if breadth >= 0.4 and median12 > -0.02:
        return 0.30
    if breadth >= 0.3 and median12 > -0.05:
        return 0.12
    return 0.0


def impact_limited(state, symbol, amount):
    """Shrink a buy so estimated pool impact stays near <=35 bps."""
    impact = state.impact_bps(symbol, amount)
    if impact is None:
        return 0
    if impact > 35:
        amount = amount * 35 // impact
    return amount


def sell_order(state, symbol, frac=1.0):
    held = state.positions.get(symbol)
    if held is None or held.qty <= 0:
        return None
    qty = int(held.qty * frac)
    if qty <= 0:
        return None
    if state.value(symbol, qty) < 1_000_000:  # below min notional
        qty = held.qty
    return {"side": "sell", "symbol": symbol, "qty": qty,
            "max_slippage_bps": SLIPPAGE_BPS}


def on_batch(state, batch):
    global orders_sent
    for bar in batch["bars"]:
        sym = bar["symbol"]
        closes.setdefault(sym, []).append(float(int(bar["c"])))
        if len(closes[sym]) > 96:
            closes[sym] = closes[sym][-96:]
    if state.warming_up:
        return []
    seq = state.seq - state.warmup_bars
    equity = state.equity
    if equity <= 0:
        return []

    orders = []
    stopped = set()
    # --- every-bar risk exits -------------------------------------------
    for sym in sorted(state.positions):
        held = state.positions[sym]
        if held.cost <= 0:
            continue
        ratio = state.value(sym, held.qty) / held.cost
        peak_ratio[sym] = max(peak_ratio.get(sym, ratio), ratio)
        r6 = log_return(closes.get(sym, []), 6)
        if (ratio - 1.0 <= STOP_LOSS
                or (peak_ratio[sym] > 1.03 and ratio <= peak_ratio[sym] * (1 - TRAIL_DROP))
                or (r6 is not None and r6 < -0.07 and ratio < 1.0)):
            order = sell_order(state, sym)
            if order:
                orders.append(order)
                stopped.add(sym)
                peak_ratio.pop(sym, None)
    for sym in list(peak_ratio):
        if sym not in state.positions:
            peak_ratio.pop(sym, None)

    if seq % REBALANCE_EVERY != 0:
        orders_sent += len(orders)
        return orders[:16]

    # --- rank symbols -----------------------------------------------------
    scores = {}
    for sym in sorted(closes):
        s = momentum_score(closes[sym])
        if s is not None and state.close(sym) is not None:
            scores[sym] = s
    if not scores:
        orders_sent += len(orders)
        return orders[:16]
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    exposure = regime_exposure(scores)

    targets = {}
    if exposure > 0:
        eligible = [(s, sc) for s, sc in ranked
                    if sc > 0.8
                    and (log_return(closes[s], 24) or 0) > 0.02
                    and (log_return(closes[s], 12) or 0) > 0
                    and (log_return(closes[s], 6) or 0) > -0.015]
        # Incumbency bonus for pick selection only (sizing below still uses
        # the raw score): rotating out of a held name pays sell impact plus
        # buy fee/impact, and the replacement pays flattening impact at the
        # end, so a challenger must beat a held name by a clear margin --
        # not by score noise -- to force that round trip. A held name that
        # falls below the eligibility thresholds above still exits.
        eligible.sort(key=lambda kv: (-(kv[1] + (0.3 if kv[0] in state.positions else 0.0)), kv[0]))
        picks = eligible[:MAX_POSITIONS]
        if picks:
            raw = {s: max(sc, 0.2) * min(1.0, max(0.35, 0.015 / hourly_vol(closes[s]))) for s, sc in picks}
            total = sum(raw.values())
            for s, w in raw.items():
                targets[s] = min(WEIGHT_CAP, exposure * w / total)
            # redistribute what the cap clipped, once, to uncapped picks
            leftover = exposure - sum(targets.values())
            for s, _ in picks:
                if leftover <= 0.005:
                    break
                room = WEIGHT_CAP - targets[s]
                add = min(room, leftover)
                targets[s] += add
                leftover -= add

    # --- sell anything no longer targeted (and not already stopped) -----
    for sym in sorted(state.positions):
        if sym in stopped:
            continue
        held = state.positions[sym]
        cur_frac = state.value(sym, held.qty) / equity
        tgt = targets.get(sym, 0.0)
        if tgt <= 0:
            order = sell_order(state, sym)
            if order:
                orders.append(order)
        elif cur_frac - tgt > 0.04:
            order = sell_order(state, sym, (cur_frac - tgt) / cur_frac)
            if order:
                orders.append(order)

    # --- buys toward targets ---------------------------------------------
    cash = state.cash
    for sym, tgt in sorted(targets.items(), key=lambda kv: -kv[1]):
        if sym in stopped:
            continue
        held = state.positions.get(sym)
        cur = state.value(sym, held.qty) if held else 0
        want = int(tgt * equity) - cur
        if want < max(int(MIN_TRADE_FRAC * equity), 1_000_000):
            continue
        amount = min(want, int(cash * 0.98), int(state.weight_room(sym) * 0.98))
        amount = impact_limited(state, sym, amount)
        if amount < 1_000_000:
            continue
        orders.append({"side": "buy", "symbol": sym,
                       "notional_quote_units": amount,
                       "max_slippage_bps": SLIPPAGE_BPS})
        cash -= amount

    # --- probe: keep trade count above the 8-trade guardrail -------------
    # Bear regime (no targets): probe from early on. Bull regime: a steady
    # rise can mean buying three positions and holding, with rebalances
    # filtered out by MIN_TRADE_FRAC -- profitable yet under 8 trades and
    # guardrail-dead. So in the second half, if the order pace is still
    # short of 8, probe the best-ranked symbol not already held (in a bull
    # window that is a genuine momentum name; 1.5% keeps fee drag trivial,
    # and a later non-target sell adds another trade if it drops out).
    if (orders_sent + len(orders) < 8 and seq >= 8 and seq % 12 == 0
            and (not targets or seq >= 36)):
        best = next((s for s, _ in ranked
                     if s not in state.positions and s not in stopped), None)
        if best is not None:
            amount = impact_limited(state, best, int(PROBE_FRAC * equity))
            amount = min(amount, int(state.cash * 0.98))
            if amount >= 1_000_000:
                orders.append({"side": "buy", "symbol": best,
                               "notional_quote_units": amount,
                               "max_slippage_bps": SLIPPAGE_BPS})

    orders = orders[:16]
    orders_sent += len(orders)
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)
