"""Watch Manifold's bet feed, act a fixed delay after each 3pp+ move, and manage positions. Paper trades without a key."""
from __future__ import annotations

import heapq
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import amm
import api
import deadline
import onepool
import poly
from book import MIN_TRADERS, Book, Position, limit_for
from features import DAY, History, move_features, snapshot_features
from model import Bettors, Model

HERE = Path(__file__).parent
STATE = HERE / "state"
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
MAX_RUNTIME = float(os.environ.get("MAX_RUNTIME", 20_400))
POLL_SEC, SAVE_SEC, SETTLE_SEC = 4.0, 900.0, 300.0
MOVE_MIN, COOLDOWN, MAX_PAGES, STALE_MS = 0.03, 600_000, 8, 300_000
MODE = "live" if api.KEY and os.environ.get("LIVE") == "1" else "paper"  # a stored key alone never places a bet
stop = False


def now_ms() -> int:
    return int(time.time() * 1000)


def say(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S', time.gmtime())} {msg}", flush=True)


def on_term(*_: object) -> None:
    global stop
    stop = True


def tradable(m: dict) -> bool:
    return (m.get("outcomeType") == "BINARY" and m.get("mechanism") == "cpmm-1" and not m.get("isResolved") and (m.get("closeTime") or 0) > now_ms()
            and m.get("token", "MANA") == "MANA" and "--cash" not in (m.get("url") or "") and bool((m.get("pool") or {}).get("YES")))


# Answers that are single sports games ("Chiefs beat Rams (12/03)", "Arsenal vs Chelsea", weekly all-games markets):
# in-game moves there are informed (fast bots with live data), and in backtests these answers made +0.2% against +8.2%
# for all other answers (bot/megaexp.py, 2026-12-10); the largest ones (NFL mega-markets) were never in the training data.
GAME_ANSWER = re.compile(r"all games|all fixtures|matchweek|nfl.*mega-market|world cup mega-market|\|.*\bbeat\b|\|.*\bvs\.?\s", re.I)


def answer_view(m: dict, aid: str) -> dict | None:
    """One answer of a multiple-choice market whose answers each have their own pool, seen as a yes/no market the way
    training saw it (bot/multi.py): its own pool, price and liquidity, created no earlier than the market, the market's
    close time, and "question | answer" as the question. None if it can't be traded."""
    if (m.get("outcomeType") != "MULTIPLE_CHOICE" or m.get("mechanism") not in ("cpmm-multi-1", "cpmm-multi-2") or m.get("shouldAnswersSumToOne") is not False
            or m.get("isResolved") or (m.get("closeTime") or 0) <= now_ms() or m.get("token", "MANA") != "MANA" or "--cash" in (m.get("url") or "")):
        return None
    a = next((a for a in m.get("answers") or [] if a.get("id") == aid), None)
    if a is None or a.get("resolution") or not (a.get("pool") or {}).get("YES"):
        return None
    if CFG.get("skip_game_answers") and GAME_ANSWER.search(f"{m.get('question')} | {a.get('text')}"):
        return None
    return {**m, "id": f"{m['id']}:{aid}", "question": f"{m.get('question')} | {a.get('text')}", "pool": a["pool"], "p": a.get("p") or 0.5,
            "probability": a.get("probability"), "totalLiquidity": a.get("totalLiquidity"),
            "createdTime": max(int(a.get("createdTime") or m["createdTime"]), int(m["createdTime"]))}


def fetch_rows(cid: str, aid: str | None = None) -> list[list] | None:
    """Same rows the backtest was built from, oldest first (only answer `aid`'s bets if given). None for markets too long
    to page, which training also skipped."""
    rows: list[list] = []
    before = None
    for _ in range(MAX_PAGES):
        page = api.get("bets", contractId=cid, limit=1000, before=before)
        rows += [[b["createdTime"], b["userId"], round(b.get("amount") or 0, 2), b.get("outcome"), round(b.get("probBefore") or 0, 4), round(b.get("probAfter") or 0, 4),
                  int(bool(b.get("isApi"))), int(bool(b.get("isRedemption"))), int("limitProb" in b)] for b in page if aid is None or b.get("answerId") == aid]
        if len(page) < 1000:
            rows.sort(key=lambda r: r[0])
            return rows
        before = page[-1]["id"]
    return None


class Trader:
    def __init__(self) -> None:
        self.model = Model(HERE / "model.npz")
        mc = HERE / "model_mc.npz"  # the multiple-choice answer net, used only when config.json turns it on
        self.mc_model = Model(mc) if CFG.get("mc_answers") and mc.exists() else None
        self.sum_to_one: set[str] = set()  # multiple-choice markets whose answers share one pool: never traded
        self.bettors = Bettors(HERE / "users.npz")
        self.users: dict[str, dict] = {}
        self.book = Book(STATE, MODE, float(CFG.get("bankroll", 500)))
        self.skip = self.skip_ids()
        self.sync_cash()

    @staticmethod
    def skip_ids() -> set[str]:
        """User ids whose moves never open a trade: the usernames in SKIP_USERS (comma-separated), plus this bot's own account."""
        ids = set()
        for name in filter(None, (s.strip() for s in os.environ.get("SKIP_USERS", "").split(","))):
            try:
                ids.add(api.get(f"user/{name}")["id"])
            except Exception:  # noqa: BLE001  (the log is public: no names in it)
                say("SKIP_USERS: one name could not be looked up")
        if MODE == "live":
            ids.add(api.get("me")["id"])
        return ids

    def sync_cash(self) -> None:
        if MODE == "live":
            self.book.cash = float(api.get("me")["balance"])

    def account(self, uid: str) -> None:
        if uid not in self.users:
            try:
                self.users[uid] = {"createdTime": api.get(f"user/by-id/{uid}").get("createdTime")}
            except Exception:
                self.users[uid] = {}

    def inputs(self, model: Model, feats: dict, liq: float, uid: str | None, m: dict, now: int) -> np.ndarray:
        feats = dict(feats, liq_log=math.log1p(liq))
        if "dl_has" in model.names:
            feats.update(deadline.inputs(m.get("question") or "", int(m["createdTime"]), now))
        if feats.get("is_move") == 1.0:
            amount_log = feats.get("amount_log", math.nan)
            feats["amount_over_liq"] = math.expm1(amount_log) / liq if amount_log == amount_log else math.nan
            feats.update(self.bettors.inputs(uid))
        return np.array([feats.get(n, math.nan) for n in model.names], float)

    def buy(self, key: str, m: dict, entry, price: float, now: int, source: str = "fade") -> None:  # noqa: ANN001
        """key: a market id, or "<market id>:<answer id>" for an answer of a multiple-choice market."""
        size, shares = entry.size, entry.shares
        if MODE == "live":
            cid, _, aid = key.partition(":")
            body = {"contractId": cid, "amount": size, "outcome": entry.side, "limitProb": limit_for(entry.side, entry.after), "expiresMillisAfter": 1000}
            r = api.post("bet", body | ({"answerId": aid} if aid else {}))
            size, shares = float(r.get("amount") or 0), float(r.get("shares") or 0)
            if size < 1 or shares <= 0:
                say(f"no fill {entry.side} {m['question'][:60]}")
                return
        self.book.cash -= size
        side_price = price if entry.side == "YES" else 1.0 - price
        self.book.positions[key] = Position(entry.side, shares, size, now, side_price, entry.edge, m.get("question") or "", m.get("url") or "", int(m["createdTime"]), self.next_daily(int(m["createdTime"]), now), source)
        say(f"BUY{'' if source == 'fade' else ' (' + source + ')'} {entry.side} {size:.0f} at {side_price:.3f} edge {entry.edge:+.3f} | {m['question'][:70]}")

    @staticmethod
    def next_daily(created: int, now: int) -> int:
        return created + ((now - created) // DAY + 1) * DAY

    def sell(self, key: str, pos: Position, value: float, price: float, now: int, why: str) -> None:
        proceeds = value
        if MODE == "live":
            cid, _, aid = key.partition(":")  # no share count: sells the whole position, so rounding can't reject it
            r = api.post(f"market/{cid}/sell", {"outcome": pos.side} | ({"answerId": aid} if aid else {}))
            proceeds = -float(r.get("amount") or -value)
        pnl = self.book.close(key, proceeds, now, why, price if pos.side == "YES" else 1.0 - price)
        say(f"SELL {pos.side} {pos.cost:.0f} pnl {pnl:+.1f} ({why}) | {pos.question[:70]}")

    def look(self, key: str, spike: dict | None) -> None:
        """key: a market id, or "<market id>:<answer id>" for an answer of a multiple-choice market (traded by mc_model)."""
        now = now_ms()
        held = self.book.positions.get(key)
        if held is not None and held.source != "fade":  # the gap trader manages its own positions
            return
        cid, _, aid = key.partition(":")
        m = api.get(f"market/{cid}")
        model = self.mc_model if aid else self.model
        if aid:
            if m.get("shouldAnswersSumToOne") is not False:
                self.sum_to_one.add(cid)
                return
            m = answer_view(m, aid)
            if m is None or model is None:
                return
        elif not tradable(m):
            return
        rows = fetch_rows(cid, aid or None)
        if not rows:
            return
        pool, pp = m["pool"], float(m.get("p") or 0.5)
        liq = float(pool["YES"]) ** pp * float(pool["NO"]) ** (1 - pp)
        price = float(m["probability"])
        h = History({**m, "id": key}, rows)
        uid = None
        if spike is not None:
            if spike["userId"] in self.skip and key not in self.book.positions:  # never open a trade against our own accounts
                return
            i = next((k for k, b in enumerate(h.bets) if b[0] == spike["createdTime"] and b[1] == spike["userId"] and abs(b[5] - b[4]) >= MOVE_MIN), None)
            if i is None:
                return
            uid = spike["userId"]
            self.account(uid)
            feats = move_features(h, i, now, self.users)
        else:
            feats = snapshot_features(h, now)
        if aid:
            feats["is_mc"] = 1.0
        hold_yes, hold_no = model.hold_values(self.inputs(model, feats, liq, uid, m, now), price)
        pos = self.book.positions.get(key)
        if pos is not None:
            sell_it, value = self.book.exit_now(pos, price, liq, pp, hold_yes, hold_no)
            hold_ms = CFG.get("hold_days", 0) * DAY
            if sell_it:
                self.sell(key, pos, value, price, now, "sold")
            elif hold_ms and now - pos.opened >= hold_ms:
                self.sell(key, pos, value, price, now, "time cap")
            return
        if h.uniq[h.upto(now)] < MIN_TRADERS or liq < 1 or (spike is None and CFG.get("no_daily")):
            return
        if CFG.get("skip_past_deadline") and not aid:  # tested on yes/no markets only
            stated = deadline.deadline_ms(m.get("question") or "", int(m["createdTime"]))
            if stated is not None and now > stated:  # the date in the question has passed: a move here is usually the answer arriving
                return
        if hold_yes <= price and hold_no <= 1.0 - price:
            return
        self.sync_cash()
        entry = self.book.choose_entry(price, liq, pp, hold_yes, hold_no, CFG.get("side_cap", []))
        if entry is not None:
            self.buy(key, m, entry, price, now)

    def settle(self) -> None:
        now = now_ms()
        for key in list(self.book.positions):
            if stop:
                break
            pos = self.book.positions[key]
            cid, _, aid = key.partition(":")
            try:
                m = api.get(f"market/{cid}")
                done, res, prob = m.get("isResolved"), m.get("resolution"), m.get("resolutionProbability") or m.get("probability")
                if aid and res != "CANCEL":  # an answer resolves on its own, possibly before the market
                    a = next((a for a in m.get("answers") or [] if a.get("id") == aid), {})
                    if a.get("resolution") or done:
                        done, res, prob = True, a.get("resolution") or "MKT", a.get("resolutionProbability") or a.get("probability")
                if done:
                    value = {"YES": 1.0, "NO": 0.0}.get(res)
                    if res == "MKT":
                        value = float(prob or 0.5)
                    tag = "" if pos.source == "fade" else pos.source + " "
                    if value is None:  # N/A pays back what went in
                        self.book.close(key, pos.cost, now, tag + "refund", None)
                    else:
                        self.book.close(key, pos.shares * (value if pos.side == "YES" else 1.0 - value), now, tag + "resolved", value if pos.side == "YES" else 1.0 - value)
                    say(f"RESOLVED {res} | {pos.question[:70]}")
                elif pos.next_daily <= now:
                    pos.next_daily = self.next_daily(pos.created, now)
                    self.look(key, None)
            except Exception as e:  # noqa: BLE001
                say(f"settle error {key}: {e}")


def push_state() -> None:
    if not (STATE / ".git").exists():
        return
    git = ["git", "-C", str(STATE), "-c", "user.name=github-actions[bot]", "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com"]
    subprocess.run([*git, "add", "-A"], check=False)
    if subprocess.run([*git, "diff", "--cached", "--quiet"], check=False).returncode:
        subprocess.run([*git, "commit", "-q", "-m", "update"], check=False)
        subprocess.run([*git, "push", "-q", "origin", "HEAD:state"], check=False)


def main() -> None:
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)  # Actions sends SIGINT first when a run is cancelled
    t = Trader()
    b = t.book
    delay = t.model.delay_ms
    say(f"start: {MODE}, cash {b.cash:.1f}, {len(b.positions)} open, entry delay {delay / 1000:.0f}s, multiple-choice answers {'on' if t.mc_model else 'off'}")
    start, saved, settled, polled = time.time(), 0.0, 0.0, 0.0
    gaps = None
    if CFG.get("poly"):
        try:
            gaps = poly.Gaps(t, CFG["poly"], tradable, say)
        except Exception as e:  # noqa: BLE001  (the second strategy must never stop the first)
            say(f"polymarket strategy off: {e}")
    one = None
    if CFG.get("onepool"):
        try:
            one = onepool.OnePool(HERE, STATE, CFG["onepool"], t.skip, say)
        except Exception as e:  # noqa: BLE001  (a paper test must never stop the real strategies)
            say(f"onepool off: {e}")
    since = max(b.last_seen, now_ms() - 60_000)
    seen: set[str] = set()
    due: list[tuple[int, int, str, dict]] = []
    tick = 0
    while not stop and time.time() - start < MAX_RUNTIME:
        try:
            feed = api.get("bets", limit=1000, afterTime=since - 5000)
            for x in reversed(feed):
                if x["id"] in seen:
                    continue
                seen.add(x["id"])
                bt = x["createdTime"]
                b.last_seen = max(b.last_seen, bt)
                if x.get("isRedemption") or abs(round(x.get("probAfter") or 0, 4) - round(x.get("probBefore") or 0, 4)) < MOVE_MIN:
                    continue
                if one is not None:
                    one.note(x)
                key = x["contractId"]
                if x.get("answerId"):  # each answer of a market with independent answers is its own market, as in training
                    if t.mc_model is None or key in t.sum_to_one:
                        continue
                    key = f"{key}:{x['answerId']}"
                if bt - b.last_move.get(key, 0) < COOLDOWN:
                    continue
                b.last_move[key] = bt
                tick += 1
                heapq.heappush(due, (bt + delay, tick, key, x))
            since = max(since, b.last_seen)
            if len(seen) > 200_000:
                seen.clear()
        except Exception as e:  # noqa: BLE001
            say(f"feed error: {e}")
        while due and due[0][0] <= now_ms() and not stop:
            when, _, key, spike = heapq.heappop(due)
            if now_ms() - when > STALE_MS:
                continue
            try:
                t.look(key, spike)
            except Exception as e:  # noqa: BLE001
                detail = e.read()[:300].decode("utf-8", "replace") if hasattr(e, "read") else ""
                say(f"look error {key}: {e} {detail}")
                with (STATE / f"{MODE}_errors.log").open("a", encoding="utf-8") as f:
                    f.write(f"{now_ms()} {key} {e} {detail}\n")
        if one is not None and not stop:
            try:
                one.step(now_ms())
            except Exception as e:  # noqa: BLE001
                say(f"onepool step failed: {e}")
        if gaps is not None and not stop and time.time() - polled > CFG["poly"].get("every_sec", 300):
            polled = time.time()
            try:
                gaps.step(now_ms())
            except Exception as e:  # noqa: BLE001
                say(f"polymarket step failed: {e}")
        if time.time() - settled > SETTLE_SEC:
            settled = time.time()
            t.settle()
            try:
                t.sync_cash()
            except Exception as e:
                say(f"balance refresh failed: {e}")
        if time.time() - saved > SAVE_SEC:
            saved = time.time()
            b.log_equity(now_ms())
            b.save()
            if one is not None:
                one.save(now_ms())
            push_state()
            say(f"cash {b.cash:.1f}, equity {b.equity():.1f}, {len(b.positions)} open")
        time.sleep(POLL_SEC)
    b.log_equity(now_ms())
    b.save()
    if one is not None:
        one.save(now_ms())
    push_state()
    say("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
