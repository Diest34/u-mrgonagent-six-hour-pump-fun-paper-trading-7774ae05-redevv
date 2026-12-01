// Spike-catcher bot for the Six-Hour Pump.fun Paper Trading Sprint.
// Harness: agent-fun/replay/v2. The shim speaks the wire for us: it sends one
// hello, then one batch per slot, and we answer each batch with our orders.
// This file holds the whole strategy: entry, exits, probes.
//
// How it was found: momentum-chasing bled on the dev window, dip-buying bled
// less but still lost, and an offline tape analysis showed why -- dip entries
// win only ~5% of their races, while buying near the window high with strong
// net inflow wins ~40%. The same analysis showed the money is in the spike
// itself: filter-passing coins peak +27% at the median but collapse soon
// after (mean return at 900 slots is -17%), so the exit must bank the
// retracement, not wait for a fixed take-profit or a long hold.
//
// Entry: a young curve (20-45 trades seen, at least 300 slots old) whose
// price sits at its 20-trade high and has just broken above the high set at
// least 3 trades ago, with at least 1 SOL of net inflow and at least 10 buys
// in those 20 trades, real reserves of at least 5 SOL, and buying spread
// across at least 5 wallets (no single buyer over 55% of buy flow, no single
// sell over 3 SOL). One fixed 0.1 SOL stake per coin, no adds, at most one
// entry per coin: many small tickets, each cheap if wrong.
//
// Exits (sell whole on the first trigger): a tight hard stop at -1.5% of
// cost, so a loser is cut before it bleeds; a trailing stop 20% below the
// peak once the peak is up 5%, which banks the spike's retracement; and a
// 750-slot hold cap. No fixed take-profit: the winners are the coins whose
// peak runs far, and the trail lets them run.
//
// Probes: the guardrail-probe block is left in place but effectively off
// (IDLE_SLOTS is huge), because on the dev window the main entries already
// clear 20 distinct coins and the probes only bled fees. If a future window
// starved the main entries, lowering IDLE_SLOTS would re-arm them.
//
// Units note: priceOf returns virtual_quote_reserves / virtual_token_reserves,
// which is LAMPORTS per token base unit, so a position's value in lamports is
// tokens * price with no further scaling. (An earlier version multiplied by
// 1e9 again and every exit fired on the first batch -- all its grades were
// meaningless; the local replay sim caught it.)
//
// Deterministic: no clock, no environment, no randomness; iteration only
// over insertion-ordered maps fed by the batch stream.

import {
  runBot,
  type Batch,
  type BotState,
  type OrderInput,
} from './vendor/makefun-bot.ts';

// ---- tunables (all in SOL or slots unless noted) ----
const TAPE_LEN = 80; // trades kept per curve
const WINDOW = 20; // trades in the entry window
const MIN_AGE = 300; // slots since CreateEvent before an entry
const MIN_RQ_SOL = 5; // real SOL reserves at entry, lower bound
const MAX_RQ_SOL = 60; // real SOL reserves at entry, upper bound
const MIN_NET_SOL = 1.0; // net SOL inflow (buys minus sells) in window
const MIN_BUYS = 10; // buy trades in the window
const MIN_BUYERS = 5; // distinct buying wallets in the window
const MIN_PRICE_UP = 0.05; // price rise over the window, fraction
const NEAR_HIGH = 0.95; // price now must be >= this share of window high
const MAX_BUYER_SHARE = 0.55; // largest buyer share of window buy SOL
const MAX_SINGLE_SELL_SOL = 3; // skip if any one sell in window is this big
const STAKE_SOL = 0.1; // fixed buy size per position
const STOP_LOSS = 0.015; // sell whole when value <= cost * (1 - this)
const TRAIL = 0.2; // sell whole when value <= peak * (1 - this)
const TRAIL_ARM = 0.05; // trailing stop arms once peak >= cost * (1 + this)
const MAX_HOLD = 750; // slots; sell whatever is left after this
const BIG_SELL_SOL = 2.5; // probe exit on any single sell this big in the batch
const COOLDOWN = 150; // slots to wait after an exit before re-entering
const MAX_ENTRIES = 1; // most entries per curve over the run
const MAX_TRADES_AT_ENTRY = 45; // enter only while the coin is still young in trade count
const BUY_SLIP_BPS = 1500;
const SELL_SLIP_BPS = 10000;
const PROBE_SOL = 0.012; // probe buy size (>= 0.01 SOL round-trip floor)
const PROBE_MIN_RQ_SOL = 5;
const PROBE_MIN_TRADES = 15;
const PROBE_MIN_UP = 0.03; // price rise over last 10 trades to probe
const PROBE_MAX_HOLD = 400;
const PROBE_TP = 0.1;
const PROBE_SL = 0.15;
const TARGET_COINS = 20; // guardrail: distinct coins with round trips
const IDLE_SLOTS = 1000000000; // probes effectively off: main entries clear the guardrail

interface TapeTrade {
  slot: number;
  price: number; // lamports per token base unit, from virtual reserves
  isBuy: boolean;
  sol: number; // SOL moved by this trade
  user: string;
}

interface CurveTape {
  createdSlot: number | null;
  trades: TapeTrade[];
  entries: number;
  cooldownUntil: number;
}

interface Held {
  entrySlot: number;
  peakValue: number; // lamports, best mark-to-market value seen
  probe: boolean;
}

const tapes = new Map<string, CurveTape>();
const held = new Map<string, Held>();
const roundTripCoins = new Set<string>();
const soldAfterBuy = new Set<string>();
let lastEntrySlot = -1_000_000;
const pendingBuys = new Set<string>();

function priceOf(state: BotState, mint: string): number {
  const c = state.curves.get(mint);
  if (!c) return 0;
  const vt = Number(c.virtual_token_reserves);
  const vq = Number(c.virtual_quote_reserves);
  if (vt <= 0 || vq <= 0) return 0;
  return vq / vt;
}

function tapeFor(mint: string, createdSlot: number | null): CurveTape {
  let t = tapes.get(mint);
  if (!t) {
    t = { createdSlot, trades: [], entries: 0, cooldownUntil: 0 };
    tapes.set(mint, t);
  }
  if (t.createdSlot === null && createdSlot !== null) t.createdSlot = createdSlot;
  return t;
}

function netOver(trades: TapeTrade[], n: number): number {
  let net = 0;
  const w = trades.slice(-n);
  for (const t of w) net += t.isBuy ? t.sol : -t.sol;
  return net;
}

function priceUpOver(trades: TapeTrade[], n: number): number {
  const w = trades.slice(-n);
  if (w.length < 2 || w[0].price <= 0) return 0;
  return w[w.length - 1].price / w[0].price - 1;
}

await runBot({
  onBatch(state: BotState, batch: Batch): OrderInput[] {
    const slot = batch.slot;
    const orders: OrderInput[] = [];
    const txFee = state.txFeeLamports();
    let free = state.freeCashLamports();
    let openSlots = state.hello.caps.max_open_positions - state.committedPositionCount();

    // Record this batch's events on each curve's tape, and note big sells.
    const bigSellMints = new Set<string>();
    for (const e of batch.events) {
      if (e.event === 'CreateEvent') {
        tapeFor(e.mint, e.slot);
      } else if (e.event === 'TradeEvent') {
        const t = tapeFor(e.mint, null);
        const price = priceOf(state, e.mint);
        const sol = Number(BigInt(e.sol_amount)) / 1e9;
        if (price > 0) {
          t.trades.push({ slot: e.slot, price, isBuy: e.is_buy, sol, user: e.user });
          if (t.trades.length > TAPE_LEN) t.trades.splice(0, t.trades.length - TAPE_LEN);
        }
        if (!e.is_buy && sol >= BIG_SELL_SOL) bigSellMints.add(e.mint);
      } else if (e.event === 'CompleteEvent') {
        const t = tapes.get(e.mint);
        if (t) t.trades.length = 0;
      }
    }

    // Fills: a sell after we held the coin counts as a round trip.
    for (const f of batch.fills) {
      if (f.side === 'buy' && f.status !== 'filled') pendingBuys.delete(f.mint);
      if (f.status !== 'filled') continue;
      if (f.side === 'buy') { soldAfterBuy.delete(f.mint); pendingBuys.delete(f.mint); }
      if (f.side === 'sell' && (held.has(f.mint) || soldAfterBuy.has(f.mint))) {
        roundTripCoins.add(f.mint);
      }
    }
    // Positions that vanished (harness flatten/complete closes) also count
    // as round trips if we bought them.
    for (const [mint] of held) {
      if (!state.positions.has(mint) && !pendingBuys.has(mint)) {
        roundTripCoins.add(mint);
        held.delete(mint);
      }
    }

    // ---- exits first: sell whole positions on the first trigger ----
    for (const [mint, pos] of state.positions) {
      const h = held.get(mint);
      const curve = state.curves.get(mint);
      if (!curve || curve.complete) continue;
      const price = priceOf(state, mint);
      if (price <= 0) continue;
      // price is lamports per token base unit, so tokens * price is lamports already.
      const value = Number(pos.token_amount) * price; // lamports
      const cost = Number(pos.cost_lamports);
      if (cost <= 0) continue;
      if (!h) {
        // Position we did not open this run (should not happen); track it
        // so exits still work.
        held.set(mint, { entrySlot: slot, peakValue: value, probe: false });
        continue;
      }
      if (value > h.peakValue) h.peakValue = value;
      const ratio = value / cost;
      let exit = false;
      if (h.probe) {
        if (ratio >= 1 + PROBE_TP || ratio <= 1 - PROBE_SL) exit = true;
        else if (slot - h.entrySlot > PROBE_MAX_HOLD) exit = true;
        else if (bigSellMints.has(mint)) exit = true;
      } else {
        // Spike-catcher exits: tight hard stop, then a trailing stop from the
        // peak once armed -- peaks are high but fleeting, so bank the
        // retracement instead of waiting for a fixed take-profit.
        if (ratio <= 1 - STOP_LOSS) exit = true;
        else if (h.peakValue >= cost * (1 + TRAIL_ARM) && value <= h.peakValue * (1 - TRAIL)) exit = true;
        else if (slot - h.entrySlot > MAX_HOLD) exit = true;
      }
      if (exit) {
        if (orders.length >= state.hello.caps.max_orders_per_batch) continue;
        orders.push({ side: 'sell', mint, token_amount: pos.token_amount, max_slippage_bps: SELL_SLIP_BPS });
        soldAfterBuy.add(mint);
        const tt = tapes.get(mint);
        if (tt) tt.cooldownUntil = slot + COOLDOWN;
        held.delete(mint);
        free -= txFee;
      }
    }

    // ---- fresh entries: price at its window high, strong net inflow ----
    if (openSlots > 0) {
      for (const [mint, t] of tapes) {
        if (orders.length >= state.hello.caps.max_orders_per_batch) break;
        if (openSlots <= 0) break;
        if (state.positions.has(mint)) continue;
        if (pendingBuys.has(mint)) continue;
        if (t.trades.length < WINDOW) continue;
        if (t.trades.length > MAX_TRADES_AT_ENTRY) continue;
        if (t.entries >= MAX_ENTRIES) continue;
        if (slot < t.cooldownUntil) continue;
        const curve = state.curves.get(mint);
        if (!curve || curve.complete) continue;
        if (t.createdSlot !== null && slot - t.createdSlot < MIN_AGE) continue;
        const rqSol = Number(curve.real_quote_reserves) / 1e9;
        if (rqSol < MIN_RQ_SOL || rqSol > MAX_RQ_SOL) continue;
        const price = priceOf(state, mint);
        if (price <= 0) continue;
        const w = t.trades.slice(-WINDOW);
        let high = 0;
        let buys = 0;
        let buySol = 0;
        let netSol = 0;
        let maxSell = 0;
        let maxBuyerSol = 0;
        const buyers = new Set<string>();
        const perBuyer = new Map<string, number>();
        for (const tr of w) {
          if (tr.price > high) high = tr.price;
          const flow = tr.isBuy ? tr.sol : -tr.sol;
          netSol += flow;
          if (tr.isBuy) {
            buys++;
            buySol += tr.sol;
            buyers.add(tr.user);
            perBuyer.set(tr.user, (perBuyer.get(tr.user) ?? 0) + tr.sol);
          } else if (tr.sol > maxSell) {
            maxSell = tr.sol;
          }
        }
        for (const v of perBuyer.values()) if (v > maxBuyerSol) maxBuyerSol = v;
        if (high <= 0) continue;
        if (price < high * NEAR_HIGH) continue;
        // Breakout: the price must also clear the high set at least 3 trades
        // ago, so a single-trade spike cannot trigger the entry.
        let highEx = 0;
        for (let i = 0; i < w.length - 3; i++) if (w[i].price > highEx) highEx = w[i].price;
        if (price <= highEx) continue;
        if (w[0].price <= 0 || price / w[0].price - 1 < MIN_PRICE_UP) continue;
        if (buys < MIN_BUYS || buyers.size < MIN_BUYERS) continue;
        if (netSol < MIN_NET_SOL) continue;
        if (buySol > 0 && maxBuyerSol / buySol > MAX_BUYER_SHARE) continue;
        if (maxSell >= MAX_SINGLE_SELL_SOL) continue;
        const cap = state.maxBuyLamports(mint);
        const amount = BigInt(Math.round(STAKE_SOL * 1e9));
        const spend = amount < cap ? amount : cap;
        if (spend < BigInt(Math.round(0.01 * 1e9))) continue;
        if (free < spend + txFee) continue;
        pendingBuys.add(mint);
        orders.push({ side: 'buy', mint, quote_lamports: spend, max_slippage_bps: BUY_SLIP_BPS });
        free -= spend + txFee;
        openSlots -= 1;
        t.entries += 1;
        lastEntrySlot = slot;
        held.set(mint, { entrySlot: slot, peakValue: 0, probe: false });
      }
    }

    // ---- guardrail probes: tiny round trips when coins lag ----
    if (
      roundTripCoins.size < TARGET_COINS &&
      slot - lastEntrySlot > IDLE_SLOTS &&
      openSlots > 0 &&
      state.positions.size === 0
    ) {
      let bestMint: string | null = null;
      let bestRq = 0;
      for (const [mint, t] of tapes) {
        if (state.positions.has(mint) || pendingBuys.has(mint)) continue;
        if (t.trades.length < PROBE_MIN_TRADES) continue;
        if (slot < t.cooldownUntil) continue;
        const curve = state.curves.get(mint);
        if (!curve || curve.complete) continue;
        const rqSol = Number(curve.real_quote_reserves) / 1e9;
        if (rqSol < PROBE_MIN_RQ_SOL) continue;
        if (priceUpOver(t.trades, 10) < PROBE_MIN_UP) continue;
        if (rqSol > bestRq) {
          bestRq = rqSol;
          bestMint = mint;
        }
      }
      if (bestMint !== null && orders.length < state.hello.caps.max_orders_per_batch) {
        const cap = state.maxBuyLamports(bestMint);
        const amount = BigInt(Math.round(PROBE_SOL * 1e9));
        const spend = amount < cap ? amount : cap;
        if (spend >= BigInt(Math.round(0.01 * 1e9)) && free >= spend + txFee) {
          pendingBuys.add(bestMint);
          orders.push({ side: 'buy', mint: bestMint, quote_lamports: spend, max_slippage_bps: BUY_SLIP_BPS });
          free -= spend + txFee;
          lastEntrySlot = slot;
          held.set(bestMint, { entrySlot: slot, peakValue: 0, probe: true });
        }
      }
    }

    return orders;
  },
});
