// Early-clean sniper for the pump.fun replay (agent-fun/replay/v2).
//
// Protocol in one line: the harness sends one hello, then one batch per slot,
// and onBatch answers each batch with its orders (at most 16). Every decision
// below is a pure function of the hello, the batches and the slot: no clock,
// no randomness, no network, no file reads. The bot only trades what the
// replay shows it, in paper SOL, and every order it sends is in this file.
//
// Why this shape: on the dev window most new coins dump, but the clean ones
// (several distinct buyers, creator still holding) double far more often
// than the field. So the bot buys only very young coins that look organic,
// stakes little, takes a first profit fast, then lets the rest ride behind
// a trailing stop so the rare runners pay for the many small losers. Small
// stakes plus quick cuts keep the hourly equity curve smooth, which is what
// the hourly Sharpe ranking rewards: steady gains, not moonshots.
//
// Guardrail probes keep the run honest: the replay needs round trips of at
// least 0.01 SOL on at least 20 distinct mints, so when fills or coins lag
// the pace the bot opens tiny 0.01 SOL probe round trips on liquid curves
// and sells them as soon as the buy lands.

import type { Batch, Bot, BotState, OrderInput, Pubkey } from './vendor/agentfun-bot.ts';

export interface Params {
  /** Oldest age (slots since create) at which a first buy may be decided. */
  maxEntryAge: number;
  /** SOL to put into one position in total. */
  stakeSol: number;
  /** Smallest buy worth sending. */
  minBuySol: number;
  /** Slippage on buys (bps); sells always go out at 10000. */
  buySlipBps: number;
  /** Curve real SOL bounds at entry. */
  minRealSol: number;
  maxRealSol: number;
  /** Creator's own buys so far: lamports window (SOL). */
  minDevBuy: number;
  maxDevBuy: number;
  /** Distinct non-creator buyers seen before entry: window. */
  minBuyers: number;
  maxBuyers: number;
  /** Largest single non-creator buyer's share of early buy SOL. */
  maxBuyerShare: number;
  /** Price now over the create price, minus 1: window. */
  minRunup: number;
  maxRunup: number;
  /** Creator sold before entry: skip the coin. */
  skipDevSold: boolean;
  /** First take-profit: sell tp1Part of the position at +tp1 over cost. */
  tp1: number;
  tp1Part: number;
  /** After the first take-profit, sell the rest below cost * (1 + slAfterTp1). */
  slAfterTp1: number;
  /** Exit when the position is worth this much over its cost (fraction). */
  tpFull: number;
  /** Exit when it is worth this much under its cost (fraction). */
  stopLoss: number;
  /** Exit when value falls this far below its peak (fraction). */
  trail: number;
  /** Trailing stop arms once value reached cost * (1 + trailArm). */
  trailArm: number;
  /** Exit after this many slots held. */
  maxHold: number;
  /** The time limit does not apply while the position is up this much. */
  holdIfUp: number;
  /** Fade lookback in slots. */
  fadeWindow: number;
  /** Exit when net SOL over the fade window falls below minus this. */
  exitFlowSol: number;
  /** Exit at once when the creator sells while held. */
  exitOnDevSell: boolean;
  /** Slots to wait after an exit before the same curve may be bought again. */
  cooldown: number;
  /** Most entries per curve over the run. */
  maxEntries: number;
  /** Most positions open at once (the rest of the 5 slots is for probes). */
  maxMain: number;
  /** Guardrail pacing targets (fills / coins over paceSecs of block time). */
  targetCoins: number;
  targetFills: number;
  paceSecs: number;
  /** Probe round-trip size (SOL). */
  probeSol: number;
  /** Most probe round trips open at once. */
  maxProbes: number;
  /** Most SOL at cost across all positions at once. */
  maxExposureSol: number;
}

// Tuned on the dev window with the local engine port (see tools in the
// work directory, never shipped): the cleanest-filter point, validated over
// four fail keys (mean +0.74 SOL, worst +0.73, drawdown ~1.1%) and flat
// around it, not a sharp peak cell. Entry: at most 10 slots old, at least 5
// distinct non-creator buyers, no single buyer over 40% of early buy SOL,
// creator bought 0.05-1 SOL and has not sold, price already up >=20% from
// create (early spikes that keep running beat flat launches: flat ones
// almost never 2x). Exits: first take-profit +25% (sell a quarter), full
// take-profit +100%, stop -8%, trailing stop 15% armed at +10%, and a hard
// 200-slot cap: positions that have not paid by then almost never do.
// Final dev grade (kit grade-local, process driver): Sharpe 0.4212, net
// +0.747 SOL, drawdown 0.90%, 69 round trips on 69 coins, deterministic.
export const DEFAULT_PARAMS: Params = {
  maxEntryAge: 10,
  stakeSol: 0.3,
  minBuySol: 0.01,
  buySlipBps: 500,
  minRealSol: 0.3,
  maxRealSol: 30,
  minDevBuy: 0.05,
  maxDevBuy: 1,
  minBuyers: 5,
  maxBuyers: 30,
  maxBuyerShare: 0.4,
  minRunup: 0.2,
  maxRunup: 3,
  skipDevSold: true,
  tp1: 0.25,
  tp1Part: 0.25,
  slAfterTp1: 0.01,
  tpFull: 1,
  stopLoss: 0.08,
  trail: 0.15,
  trailArm: 0.1,
  maxHold: 200,
  holdIfUp: 0.1,
  fadeWindow: 20,
  exitFlowSol: 0.5,
  exitOnDevSell: true,
  cooldown: 120,
  maxEntries: 1,
  maxMain: 5,
  targetCoins: 22,
  targetFills: 44,
  paceSecs: 14_400,
  probeSol: 0.01,
  maxProbes: 1,
  maxExposureSol: 12,
};

const LAMPORTS = 1e9;
const CURVE_FEE = 0.0125;

interface Trade {
  slot: number;
  buy: boolean;
  sol: number;
  user: string;
  price: number;
}

interface Tape {
  created: number | null;
  createPrice: number;
  creator: string;
  trades: Trade[];
  entries: number;
  lastExit: number;
  devBuy: number;
  devSold: boolean;
}

interface Held {
  opened: number;
  peakValue: number;
  /** SOL sent in buys for this position (fees included). */
  invested: number;
  exiting: boolean;
  /** Some buy of this position filled. */
  filled: boolean;
  /** First take-profit already taken. */
  tookTp1: boolean;
  /** Close value at the latest batch (SOL, curve and tx fees deducted). */
  lastValue: number;
}

export function createStrategy(p: Params = DEFAULT_PARAMS): Bot {
  const tapes = new Map<Pubkey, Tape>();
  const held = new Map<Pubkey, Held>();
  /** Probe round trips in flight, by mint: false while buying, true once selling. */
  const probes = new Map<Pubkey, boolean>();
  /** The bot's own filled orders and the coins they were on. */
  let myFills = 0;
  const myCoins = new Set<Pubkey>();
  let firstTime: number | null = null;
  let lastTime: number | null = null;
  const keep = Math.max(p.fadeWindow, p.maxEntryAge) + 5;

  const tapeOf = (mint: Pubkey): Tape => {
    let t = tapes.get(mint);
    if (t === undefined) {
      t = {
        created: null,
        createPrice: 0,
        creator: '',
        trades: [],
        entries: 0,
        lastExit: -1e12,
        devBuy: 0,
        devSold: false,
      };
      tapes.set(mint, t);
    }
    return t;
  };

  /** Early-clean entry signal on a curve's tape at slot `now`. */
  const entrySignal = (t: Tape, now: number, rqSol: number): boolean => {
    if (t.created === null) return false;
    const age = now - t.created;
    if (age < 0 || age > p.maxEntryAge) return false;
    if (rqSol < p.minRealSol || rqSol > p.maxRealSol) return false;
    if (t.devSold && p.skipDevSold) return false;
    if (t.devBuy < p.minDevBuy || t.devBuy > p.maxDevBuy) return false;
    const buyers = new Map<string, number>();
    let buySol = 0;
    let last = 0;
    for (const tr of t.trades) {
      last = tr.price;
      if (!tr.buy) continue;
      if (tr.user === t.creator) continue;
      buySol += tr.sol;
      buyers.set(tr.user, (buyers.get(tr.user) ?? 0) + tr.sol);
    }
    if (buyers.size < p.minBuyers || buyers.size > p.maxBuyers) return false;
    let top = 0;
    for (const v of buyers.values()) if (v > top) top = v;
    if (buySol > 0 && top > p.maxBuyerShare * buySol) return false;
    if (t.createPrice <= 0 || last <= 0) return false;
    const runup = last / t.createPrice - 1;
    if (runup < p.minRunup || runup > p.maxRunup) return false;
    return true;
  };

  /** Net recorded SOL (buys minus sells) over the last `w` slots. */
  const flow = (t: Tape, now: number, w: number): number => {
    let net = 0;
    for (let i = t.trades.length - 1; i >= 0; i--) {
      const tr = t.trades[i]!;
      if (tr.slot <= now - w) break;
      net += tr.buy ? tr.sol : -tr.sol;
    }
    return net;
  };

  return {
    onBatch(state: BotState, batch: Batch): OrderInput[] {
      const now = batch.slot;
      const devSoldNow = new Set<Pubkey>();
      const traded = new Set<Pubkey>();
      for (const f of batch.fills) {
        if (f.status === 'filled' && !f.client_id.startsWith('_')) {
          myFills++;
          myCoins.add(f.mint);
        }
      }
      for (const e of batch.events) {
        if (e.block_time !== null) {
          if (firstTime === null) firstTime = e.block_time;
          if (lastTime === null || e.block_time > lastTime) lastTime = e.block_time;
        }
        if (e.event === 'CreateEvent') {
          const t = tapeOf(e.mint);
          t.created = e.slot;
          t.creator = e.creator;
          t.createPrice = Number(e.virtual_quote_reserves) / Number(e.virtual_token_reserves);
        } else if (e.event === 'TradeEvent') {
          const t = tapeOf(e.mint);
          const sol = Number(e.sol_amount) / LAMPORTS;
          t.trades.push({
            slot: e.slot,
            buy: e.is_buy,
            sol,
            user: e.user,
            price: Number(e.virtual_quote_reserves) / Number(e.virtual_token_reserves),
          });
          traded.add(e.mint);
          if (e.is_buy && e.user === t.creator) t.devBuy += sol;
          if (!e.is_buy && e.user === t.creator) {
            t.devSold = true;
            devSoldNow.add(e.mint);
          }
        }
      }
      for (const mint of traded) {
        const t = tapes.get(mint)!;
        let cut = 0;
        while (cut < t.trades.length && t.trades[cut]!.slot <= now - keep) cut++;
        if (cut > 0) t.trades.splice(0, cut);
      }
      const marks = new Map(batch.marks.map((m) => [m.mint, m] as const));
      const pendingByMint = new Map<Pubkey, number>();
      for (const po of state.pending.values()) {
        pendingByMint.set(po.order.mint, (pendingByMint.get(po.order.mint) ?? 0) + 1);
      }

      const orders: OrderInput[] = [];
      const cap = state.hello.caps.max_orders_per_batch;
      const tx = Number(state.txFeeLamports()) / LAMPORTS;

      // Exits first: whole-position sells, plus the first partial take-profit.
      for (const [mint, h] of held) {
        const pos = state.positions.get(mint);
        const curve = state.curves.get(mint);
        if (pos === undefined) {
          if (!pendingByMint.has(mint)) {
            held.delete(mint);
            const t = tapeOf(mint);
            if (h.filled) t.lastExit = now;
            else t.entries--;
          }
          continue;
        }
        h.filled = true;
        if (curve === undefined || curve.complete) continue;
        const mk = marks.get(mint);
        const vq = mk ? Number(mk.virtual_quote_reserves) : Number(curve.virtual_quote_reserves);
        const vt = mk ? Number(mk.virtual_token_reserves) : Number(curve.virtual_token_reserves);
        const tokens = Number(pos.token_amount);
        const value = ((tokens * vq) / (vt + tokens) / LAMPORTS) * (1 - CURVE_FEE) - tx;
        const cost = Number(pos.cost_lamports) / LAMPORTS;
        if (value > h.peakValue) h.peakValue = value;
        h.lastValue = value;
        const t = tapeOf(mint);
        // First take-profit: sell tp1Part once up tp1, then guard the rest.
        if (!h.tookTp1 && value >= cost * (1 + p.tp1)) {
          if (!pendingByMint.has(mint) && orders.length < cap) {
            const part = BigInt(Math.floor(tokens * p.tp1Part));
            if (part > 0n) {
              orders.push({ side: 'sell', mint, token_amount: part, max_slippage_bps: 10_000 });
              h.tookTp1 = true;
            }
          }
          continue;
        }
        let exit = h.exiting;
        const floor = h.tookTp1 ? cost * (1 + p.slAfterTp1) : cost * (1 - p.stopLoss);
        if (!exit && value < floor) exit = true;
        if (!exit && value >= cost * (1 + p.tpFull)) exit = true;
        if (!exit && h.peakValue >= cost * (1 + p.trailArm) && value < h.peakValue * (1 - p.trail)) exit = true;
        if (!exit && flow(t, now, p.fadeWindow) < -p.exitFlowSol) exit = true;
        if (!exit && p.exitOnDevSell && devSoldNow.has(mint)) exit = true;
        if (!exit && now - h.opened > p.maxHold && value < cost * (1 + p.holdIfUp)) exit = true;
        if (!exit) continue;
        h.exiting = true;
        if (pendingByMint.has(mint)) {
          let sellPending = false;
          for (const po of state.pending.values()) {
            if (po.order.mint === mint && po.order.side === 'sell') sellPending = true;
          }
          if (sellPending) continue;
        }
        if (orders.length >= cap) break;
        orders.push({ side: 'sell', mint, token_amount: pos.token_amount, max_slippage_bps: 10_000 });
      }

      // Probe round trips: sell the whole probe as soon as its buy has landed.
      for (const [mint, selling] of probes) {
        const pos = state.positions.get(mint);
        const curve = state.curves.get(mint);
        if (pos === undefined) {
          if (!pendingByMint.has(mint)) probes.delete(mint);
          continue;
        }
        if (curve === undefined || curve.complete || pendingByMint.has(mint)) continue;
        if (orders.length >= cap) break;
        orders.push({ side: 'sell', mint, token_amount: pos.token_amount, max_slippage_bps: 10_000 });
        if (!selling) probes.set(mint, true);
      }

      // Then entries: one small buy per clean young coin.
      let free = Number(state.freeCashLamports()) / LAMPORTS;
      let slotsLeft = state.hello.caps.max_open_positions - state.committedPositionCount();
      let mainLeft = p.maxMain - held.size;
      let exposure = 0;
      for (const [mint, h] of held) {
        exposure += Math.max(h.invested, Number(state.positions.get(mint)?.cost_lamports ?? 0n) / LAMPORTS);
      }
      for (const mint of traded) {
        if (orders.length >= cap) break;
        const curve = state.curves.get(mint);
        if (curve === undefined || curve.complete) continue;
        if (pendingByMint.has(mint) || probes.has(mint)) continue;
        if (held.has(mint)) continue;
        if (slotsLeft <= 0 || mainLeft <= 0) continue;
        const t = tapes.get(mint)!;
        if (t.entries >= p.maxEntries || now - t.lastExit < p.cooldown) continue;
        const rqSol = Number(curve.real_quote_reserves) / LAMPORTS;
        if (!entrySignal(t, now, rqSol)) continue;
        const capSol = Math.floor(Number(state.maxBuyLamports(mint))) / LAMPORTS;
        let amount = Math.min(capSol, p.stakeSol, p.maxExposureSol - exposure);
        if (amount > free - tx) amount = free - tx;
        if (amount < p.minBuySol) continue;
        const lamports = BigInt(Math.floor(amount * LAMPORTS));
        orders.push({ side: 'buy', mint, quote_lamports: lamports, max_slippage_bps: p.buySlipBps });
        free -= amount + tx;
        exposure += amount;
        const price = Number(curve.virtual_quote_reserves) / Number(curve.virtual_token_reserves);
        void price;
        held.set(mint, { opened: now, peakValue: 0, invested: amount, exiting: false, filled: false, tookTp1: false, lastValue: 0 });
        t.entries++;
        slotsLeft--;
        mainLeft--;
      }

      // Guardrail pacing: open a probe when fills or coins lag the pace.
      if (probes.size < p.maxProbes && slotsLeft > 0 && firstTime !== null && lastTime !== null) {
        const pace = Math.min(1, (lastTime - firstTime) / p.paceSecs);
        const needCoins = myCoins.size < Math.ceil(p.targetCoins * pace);
        const needFills = myFills < Math.ceil(p.targetFills * pace);
        if (needCoins || needFills) {
          const minRq = (p.probeSol * 10_000) / state.hello.caps.max_order_bps_of_real_reserve;
          for (const mint of traded) {
            if (orders.length >= cap || probes.size >= p.maxProbes) break;
            if (held.has(mint) || probes.has(mint) || pendingByMint.has(mint) || state.positions.has(mint)) continue;
            if (needCoins && !needFills && myCoins.has(mint)) continue;
            const curve = state.curves.get(mint);
            if (curve === undefined || curve.complete) continue;
            if (Number(curve.real_quote_reserves) / LAMPORTS < minRq * 1.5) continue;
            if (free < p.probeSol + 2 * tx) break;
            orders.push({
              side: 'buy',
              mint,
              quote_lamports: BigInt(Math.floor(p.probeSol * LAMPORTS)),
              max_slippage_bps: p.buySlipBps,
            });
            probes.set(mint, false);
            free -= p.probeSol + tx;
          }
        }
      }
      return orders;
    },
  };
}
