"""Fading spikes in multiple-choice markets whose answers must add up to 100%. Paper only: it never places a bet.

Second look at markets the main strategy skips (2026-12-16). Walk-forward backtest on recorded prices, from 2,000:
May-Nov 2026 +2,866 (+1,252 on strict terms), unseen Dec 4-16 +291 (+193 strict). Rules here are the backtest's: a bet
moving an answer 5+ points, 2 minutes' wait, 8+ traders and 3+ answers, no single sports games, stake 5-100 by predicted
profit after price impact (Kelly, at most 10% of equity per trade and per market), sold 24 hours after the spike.
It keeps its own book (state/onepool.json, onepool_trades.csv, onepool_equity.csv) and shares nothing with the real one.
"""
from __future__ import annotations

import heapq
import math
import re
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import api
from book import Book, Position

GAME = re.compile(r"all games|all fixtures|matchweek|matchday|mega-market|\bvs?\.?\s|\bat\b.*(dec|nov|oct|sep) \d|\bbeats?\b|\bgame \d|fixtures", re.I)
MIN, HOUR = 60_000, 3_600_000
DAY, WAIT, COOL, LATE = 24 * HOUR, 2 * MIN, 10 * MIN, 5 * MIN
SPIKE, MIN_TRADERS, MIN_ANSWERS, MAX_PAGES = 0.05, 8, 3, 8
STAKES = (5, 10, 25, 50, 100)


class Trees:
    """Averaged boosted trees stored as flat arrays (written by bot/onepool_export.py)."""

    def __init__(self, path: Path) -> None:
        z = np.load(path)
        self.feat, self.thr, self.left, self.right, self.value, self.roots, self.k = (z[n].tolist() for n in ("feat", "thr", "left", "right", "value", "roots", "k"))
        self.users = {u: (int(c), float(t)) for u, c, t in zip(z["uid"].tolist(), z["cnt"].tolist(), z["tot"].tolist())}

    def predict(self, x: list[float]) -> float:
        total = 0.0
        for n in self.roots:
            while self.feat[n] >= 0:
                n = self.left[n] if x[self.feat[n]] <= self.thr[n] else self.right[n]
            total += self.value[n]
        return total / self.k


def depth(b: tuple) -> float | None:
    """sqrt(k) of the pool implied by one buy: (time, user, amount, yes, before, after, api)."""
    q0, q1 = (b[4], b[5]) if b[3] else (1 - b[4], 1 - b[5])
    if b[2] < 1 or q1 - q0 < 0.003 or not 0.01 < q0 < 0.99 or not 0.01 < q1 < 0.99:
        return None
    return b[2] / (math.sqrt(q1 / (1 - q1)) - math.sqrt(q0 / (1 - q0)))


def buy(rk: float, q: float, m: float) -> float:
    r0 = math.sqrt(q / (1 - q))
    return m + rk * (1 / r0 - 1 / (r0 + m / rk))


def sell(rk: float, q: float, s: float) -> float:
    q = min(max(q, 0.003), 0.997)
    y, n = rk / math.sqrt(q / (1 - q)), rk * math.sqrt(q / (1 - q))
    z = y + s + n
    return (z - math.sqrt(max(z * z - 4 * s * n, 0.0))) / 2


def histories(bets: list[dict]) -> dict[str, list[tuple]]:
    out: dict[str, list[tuple]] = {}
    for b in bets:
        if not b.get("isRedemption") and b.get("amount") and b.get("probBefore") is not None and b.get("answerId"):
            out.setdefault(b["answerId"], []).append((b["createdTime"], b["userId"], b["amount"], b["outcome"] == "YES", b["probBefore"], b["probAfter"], bool(b.get("isApi"))))
    for h in out.values():
        h.sort()
    return out


def features(hist: dict[str, list[tuple]], aid: str, t: int, uid: str, price: float, created: int, n_answers: int, users: dict) -> dict | None:
    """The backtest's inputs (bot/recnet.py build) for the spike by uid at t on answer aid, at price `price` now.
    None if that bet isn't a spike the backtest would have counted."""
    h = hist.get(aid) or []
    every = sorted(b[0] for x in hist.values() for b in x if b[0] <= t)
    deep = sorted((b[0], d) for x in hist.values() for b in x if b[0] <= t and (d := depth(b)) is not None)
    dt = [x[0] for x in deep]
    ts, busy, past = [b[0] for b in h], -1, []
    for s, b in enumerate(h):
        if b[0] > t:
            break
        size = abs(b[5] - b[4])
        if size < SPIKE or b[0] < busy:
            continue
        busy = b[0] + COOL
        up = b[5] > b[4]
        ds = [d for _, d in deep[max(0, bisect_right(dt, b[0]) - 15):bisect_right(dt, b[0])]]
        if b[0] == t and b[1] == uid:
            c = 1 - price if up else price
            if not ds or not 0.03 <= c <= 0.97:
                return None
            known, before, rk = [g for tk, g in past if tk <= t], h[:s], float(np.median(ds))
            cnt, tot = users.get(uid, (0, 0.0))
            f = [size, float(up), b[4], b[5], price, c, (price - b[5]) * (-1 if up else 1), math.log1p(abs(b[2])), float(b[6]), math.log1p(len(before)), len({z[1] for z in before}),
                 math.log1p((t - before[-1][0]) / HOUR) if before else 9.0, abs(b[4] - before[-1][5]) if before else 0.0, len(known), (sum(known) + 0.6) / (len(known) + 3),
                 math.log1p((t - created) / DAY), n_answers, math.log1p(len(every) - bisect_left(every, t - HOUR)), math.log1p(len(every) - bisect_left(every, t - DAY)),
                 math.log(max(rk, 1.0)), float(datetime.fromtimestamp(t / 1000, timezone.utc).hour), float(any(z[1] == uid for z in before)), math.log1p(cnt), (tot + 0.5) / (cnt + 5)]
            return {"f": f, "up": up, "c": c, "rk": rk}
        # an earlier spike: how it came back, if 24 hours have passed
        i, k = bisect_left(ts, b[0] + WAIT), bisect_left(ts, b[0] + DAY)
        if i >= len(h) or k >= len(h) or not ds or not 0.03 <= (1 - h[i][4] if up else h[i][4]) <= 0.97:
            continue
        past.append((max(h[k][0], h[i][0]), min(max((b[5] - h[k][4]) / (b[5] - b[4]), -1.0), 2.0)))
    return None


class OnePool:
    def __init__(self, folder: Path, state: Path, cfg: dict, skip: set[str], say) -> None:  # noqa: ANN001
        self.trees, self.skip, self.say = Trees(folder / "onepool.npz"), skip, say
        self.book = Book(state, "onepool", float(cfg.get("bankroll", 2000)))
        self.ignore: set[str] = set()  # markets it doesn't trade (separate pools, sports games, under 3 answers)
        self.due: list[tuple[int, str, dict]] = []
        self.checked = 0
        say(f"onepool (paper only): {self.book.equity():.0f} mana, {len(self.book.positions)} open")

    def note(self, x: dict) -> None:
        """A bet from the feed; keeps spikes on multiple-choice answers for a look 2 minutes later."""
        if (x.get("answerId") and x["contractId"] not in self.ignore and x["userId"] not in self.skip
                and abs((x.get("probAfter") or 0) - (x.get("probBefore") or 0)) >= SPIKE):
            heapq.heappush(self.due, (x["createdTime"] + WAIT, x["id"], x))

    def step(self, now: int) -> None:
        for _ in range(3):  # a few at a time, so the main strategy is never kept waiting
            if not self.due or self.due[0][0] > now:
                break
            when, _, x = heapq.heappop(self.due)
            if now - when <= LATE and x["contractId"] not in self.ignore:
                self.look(x, now)
        if now - self.checked > MIN:
            self.checked = now
            for key, pos in list(self.book.positions.items()):
                if now >= pos.next_daily:
                    self.leave(key, pos, now)

    def look(self, x: dict, now: int) -> None:
        cid, aid = x["contractId"], x["answerId"]
        if f"{cid}:{aid}" in self.book.positions:
            return
        m = api.get(f"market/{cid}")
        answers = m.get("answers") or []
        if (not m.get("shouldAnswersSumToOne") or len(answers) < MIN_ANSWERS or m.get("token", "MANA") != "MANA" or "--cash" in (m.get("url") or "")
                or m.get("creatorUsername") == "ManifoldSports" or GAME.search(m.get("question") or "")):
            self.ignore.add(cid)
            return
        a = next((a for a in answers if a["id"] == aid), None)
        if a is None or a.get("resolution") or m.get("isResolved") or (m.get("closeTime") or 0) <= now:
            return
        bets, before = [], None
        for _ in range(MAX_PAGES):
            page = api.get("bets", contractId=cid, limit=1000, before=before)
            bets += page
            if len(page) < 1000:
                break
            before = page[-1]["id"]
        else:
            self.ignore.add(cid)  # over 8,000 bets: the backtest has no such markets
            return
        hist = histories(bets)
        if len({b[1] for h in hist.values() for b in h if b[0] <= x["createdTime"]}) < MIN_TRADERS:
            return
        r = features(hist, aid, x["createdTime"], x["userId"], float(a["probability"]), int(m["createdTime"]), len(answers), self.trees.users)
        if r is None:
            return
        want = min(max(r["c"] + self.trees.predict(r["f"]), 0.003), 0.997)
        equity = self.book.equity()
        in_market = sum(p.cost for k, p in self.book.positions.items() if k.startswith(cid + ":"))
        room = min(self.book.cash, max(want - r["c"], 0.0) / (1 - r["c"]) * equity, 0.1 * equity - in_market)
        best, stake = 0.0, 0.0
        for s in STAKES:
            if s > room:
                break
            g = sell(r["rk"], want, buy(r["rk"], r["c"], s)) - s
            if g > best and g >= 0.02 * s:
                best, stake = g, float(s)
        if not stake:
            return
        q = f"{m['question']} | {a.get('text')}"
        self.book.cash -= stake
        self.book.positions[f"{cid}:{aid}"] = Position("NO" if r["up"] else "YES", buy(r["rk"], r["c"], stake), stake, now, r["c"], want - r["c"], q, m.get("url") or "",
                                                       int(m["createdTime"]), x["createdTime"] + DAY, f"onepool {r['rk']:.1f}")
        self.say(f"ONEPOOL paper {'NO' if r['up'] else 'YES'} {stake:.0f} at {r['c']:.3f}, expects {want - r['c']:+.3f} | {q[:70]}")

    def leave(self, key: str, pos: Position, now: int) -> None:
        cid, aid = key.split(":")
        m = api.get(f"market/{cid}")
        a = next((a for a in m.get("answers") or [] if a["id"] == aid), {})
        yes = pos.side == "YES"
        if m.get("resolution") == "CANCEL" or a.get("resolution") == "CANCEL":
            back, p, why = pos.cost, None, "refund"
        elif m.get("isResolved") or a.get("resolution"):
            won = {"YES": 1.0, "NO": 0.0}.get(a.get("resolution"))
            if won is None:
                won = float(a.get("resolutionProbability") if a.get("resolutionProbability") is not None else m.get("resolution") == aid)
            p, why = won if yes else 1 - won, "resolved"
            back = pos.shares * p
        else:
            p, why = float(a["probability"]) if yes else 1 - float(a["probability"]), "sold"
            back = sell(float(pos.source.split()[1]), p, pos.shares)
        pnl = self.book.close(key, back, now, why, p)
        self.say(f"ONEPOOL paper closed {pos.side} {pos.cost:.0f}, {pnl:+.1f} ({why}) | {pos.question[:70]}")

    def save(self, now: int) -> None:
        self.book.log_equity(now)
        self.book.save()
