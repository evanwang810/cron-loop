"""Shadow logger for live game markets: records Manifold bets and Polymarket's live order book side by side. No trading.

Why (2026-12-09): on @ManifoldSports game markets two bots took about 338k of the 422k mana won in Oct-Nov, nearly all
of it during live games, by keeping the pool at a live fair price (data/sports/sports_who.py, sports_race.py). Polymarket's
1-minute history is too coarse to tell whether its live order book is fast enough to compete, so this records both feeds
with our own receive times. games/shadow.py then replays the log; its pass rule is fixed in that file's docstring.

What is logged, one JSON object per line in data/games/log_YYYYMMDD.jsonl ("t" = our clock in ms when we learned it):
- pair   a Manifold game market matched to a Polymarket moneyline market (answers, tokens, start time, pool snapshot)
- bet    every bet on a matched Manifold market (from the public bet stream)
- book   Polymarket best bid/ask for the first team's token whenever either changes
- trade  Polymarket trades on that token
- res    the Manifold market resolved
- gap    a feed dropped and reconnected, or the logger started (the replay skips the next 30 seconds)

Reads public data only: no API key, no bets, nothing about the user's account.

py -m games.watch            (runs until stopped)

Environment: GAMES_OUT (log folder), GAMES_TAG (put in the file name, e.g. a run id), GAMES_MAX_SEC (stop after this
many seconds), GAMES_BEFORE_H (start following a game this many hours before it begins; default 2).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import websockets

MANIFOLD = "https://api.manifold.markets/v0"
MANIFOLD_WS = "wss://api.manifold.markets/ws"
POLY = "https://gamma-api.polymarket.com/markets/keyset"
POLY_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
SPORTS_USER = "NnVY8olowYMYQGr346dfmHXBSpx2"  # @ManifoldSports
OUT = Path(os.environ.get("GAMES_OUT") or Path(__file__).resolve().parent.parent / "data" / "games")  # GAMES_OUT: another folder, for test runs
HOUR = 3_600_000
BEFORE, AFTER = float(os.environ.get("GAMES_BEFORE_H") or 2) * HOUR, 8 * HOUR  # follow a game from 2h before its start until it resolves (at most 8h after)
DISCOVER_SEC = 300
TAG = f"{os.environ['GAMES_TAG']}_" if os.environ.get("GAMES_TAG") else ""
MAX_SEC = float(os.environ.get("GAMES_MAX_SEC") or 0)


def now_ms() -> int:
    return int(time.time() * 1000)


def norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def fetch(url: str, **params: object) -> object:
    q = f"?{urllib.parse.urlencode(params)}" if params else ""
    req = urllib.request.Request(url + q, headers={"User-Agent": "Mozilla/5.0 research", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def iso_ms(s: str) -> int:
    s = s.replace(" ", "T").replace("Z", "+00:00")
    if re.search(r"[+-]\d\d$", s):
        s += ":00"
    d = datetime.fromisoformat(s)
    return int((d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp() * 1000)


class Log:
    def __init__(self) -> None:
        OUT.mkdir(parents=True, exist_ok=True)
        self.day, self.f = "", None

    def write(self, kind: str, **row: object) -> None:
        t = now_ms()
        day = datetime.fromtimestamp(t / 1000, timezone.utc).strftime("%Y%m%d")
        if day != self.day:
            if self.f:
                self.f.close()
            self.day, self.f = day, (OUT / f"log_{TAG}{day}.jsonl").open("a", encoding="utf-8")
        self.f.write(json.dumps({"k": kind, "t": t, **row}, separators=(",", ":")) + "\n")
        self.f.flush()


class Watch:
    def __init__(self) -> None:
        self.log = Log()
        self.pairs: dict[str, dict] = {}  # Manifold market id -> pair
        self.tokens: dict[str, str] = {}  # Polymarket token -> Manifold market id
        self.books: dict[str, dict] = {}  # token -> {"bids": {price: size}, "asks": {...}, "best": (bid, ask)}
        self.changed = asyncio.Event()  # the set of tokens changed: resubscribe on Polymarket
        self.counts = {"bet": 0, "book": 0, "trade": 0}

    # ---- finding games
    def poly_games(self) -> list[dict]:
        day = datetime.now(timezone.utc)
        window = {"end_date_min": (day - timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z"), "end_date_max": (day + timedelta(days=2)).strftime("%Y-%m-%dT00:00:00Z")}
        games, cursor = [], None
        for _ in range(40):
            r = fetch(POLY, closed="false", sports_market_types="moneyline", limit=100, **window, **({"after_cursor": cursor} if cursor else {}))
            for m in r.get("markets") or []:
                try:
                    outs, tok = json.loads(m["outcomes"]), json.loads(m["clobTokenIds"])
                    start = iso_ms(m["gameStartTime"])
                except (KeyError, ValueError, TypeError):
                    continue
                if len(outs) == 2 and outs != ["Yes", "No"]:
                    games.append({"q": m.get("question") or "", "teams": [norm(o) for o in outs], "tokens": tok, "start": start, "slug": m.get("slug") or ""})
            if not r.get("next_cursor") or r["next_cursor"] == cursor:
                break
            cursor = r["next_cursor"]
        return games

    def discover(self) -> None:
        now = now_ms()
        mine = [m for m in fetch(f"{MANIFOLD}/markets", userId=SPORTS_USER, limit=1000) if m.get("sportsStartTimestamp")]
        soon = [m for m in mine if not m.get("isResolved") and iso_ms(m["sportsStartTimestamp"]) - BEFORE <= now <= iso_ms(m["sportsStartTimestamp"]) + AFTER]
        for m in mine:  # resolved games leave the watch list
            if m.get("isResolved") and m["id"] in self.pairs:
                full = fetch(f"{MANIFOLD}/market/{m['id']}")
                self.log.write("res", mid=m["id"], resolution=full.get("resolution"), time=full.get("resolutionTime"),
                               probs={a["id"]: a.get("resolutionProbability") for a in full.get("answers") or []})
                for tok in self.pairs.pop(m["id"])["tokens"][:1]:
                    self.tokens.pop(tok, None)
                self.changed.set()
        new = [m for m in soon if m["id"] not in self.pairs]
        if not new:
            return
        games = self.poly_games()
        for m in new:
            q, start = norm(m["question"]), iso_ms(m["sportsStartTimestamp"])
            g = next((g for g in games if abs(g["start"] - start) <= HOUR and all(re.search(rf"\b{re.escape(t)}\b", q) for t in g["teams"])), None)
            if g is None:
                continue
            full = fetch(f"{MANIFOLD}/market/{m['id']}")
            answers = full.get("answers") or []
            if len(answers) != 2 or full.get("shouldAnswersSumToOne") is not True:
                continue
            first = next((a for a in answers if re.search(rf"\b{re.escape(g['teams'][0])}\b", norm(a["text"]))), None)
            if first is None:
                continue
            pair = {"mid": m["id"], "question": m["question"], "league": m.get("sportsLeague"), "start": start, "liquidity": full.get("totalLiquidity"),
                    "first": first["id"], "answers": [{"id": a["id"], "text": a["text"], "prob": a.get("probability"), "pool": a.get("pool")} for a in answers],
                    "poly": g["q"], "slug": g["slug"], "teams": g["teams"], "tokens": g["tokens"]}
            self.pairs[m["id"]] = pair
            self.tokens[g["tokens"][0]] = m["id"]
            self.log.write("pair", **pair)
            self.changed.set()

    async def discover_loop(self) -> None:
        while True:
            try:
                await asyncio.to_thread(self.discover)
            except Exception as e:  # noqa: BLE001  (a failed lookup is retried at the next round)
                print(f"discover failed: {e!r}", flush=True)
            live = sum(p["start"] <= now_ms() for p in self.pairs.values())
            print(f"{datetime.now(timezone.utc):%H:%M:%S} watching {len(self.pairs)} games ({live} started); logged so far: {self.counts}", flush=True)
            await asyncio.sleep(DISCOVER_SEC)

    # ---- Manifold bets
    async def manifold_loop(self) -> None:
        async for ws in websockets.connect(MANIFOLD_WS, ping_interval=20):
            try:
                await ws.send(json.dumps({"type": "subscribe", "txid": 1, "topics": ["global/new-bet"]}))
                pinger = asyncio.create_task(self.manifold_ping(ws))
                try:
                    async for raw in ws:
                        d = json.loads(raw)
                        if d.get("type") != "broadcast":
                            continue
                        for b in (d.get("data") or {}).get("bets") or []:
                            if b.get("contractId") in self.pairs:
                                self.counts["bet"] += 1
                                self.log.write("bet", mid=b["contractId"], id=b.get("id"), made=b.get("createdTime"), user=b.get("userId"), answer=b.get("answerId"),
                                               outcome=b.get("outcome"), amount=b.get("amount"), shares=b.get("shares"), before=b.get("probBefore"), after=b.get("probAfter"),
                                               limit=b.get("limitProb"), order=b.get("orderAmount"), api=b.get("isApi"), redemption=b.get("isRedemption"),
                                               fills=[[f.get("amount"), f.get("shares"), f.get("matchedBetId") is None, f.get("timestamp")] for f in b.get("fills") or []])
                finally:
                    pinger.cancel()
            except (websockets.ConnectionClosed, OSError) as e:
                print(f"Manifold stream dropped: {e!r}", flush=True)
            self.log.write("gap", feed="manifold")
            await asyncio.sleep(1)

    @staticmethod
    async def manifold_ping(ws) -> None:  # noqa: ANN001
        n = 1
        while True:
            await asyncio.sleep(30)
            n += 1
            await ws.send(json.dumps({"type": "ping", "txid": n}))

    # ---- Polymarket order book
    def on_poly(self, x: dict) -> None:
        kind = x.get("event_type")
        if kind == "book":
            tok = x.get("asset_id")
            if tok in self.tokens:
                self.books[tok] = {"bids": {float(b["price"]): float(b["size"]) for b in x.get("bids") or []},
                                   "asks": {float(a["price"]): float(a["size"]) for a in x.get("asks") or []}, "best": None}
                self.emit(tok, x.get("timestamp"))
        elif kind == "price_change":
            touched = set()
            for c in x.get("price_changes") or x.get("changes") or []:
                tok = c.get("asset_id") or x.get("asset_id")
                book = self.books.get(tok)
                if book is None:
                    continue
                side = book["bids" if c.get("side") == "BUY" else "asks"]
                price, size = float(c["price"]), float(c["size"])
                if size:
                    side[price] = size
                else:
                    side.pop(price, None)
                touched.add(tok)
            for tok in touched:
                self.emit(tok, x.get("timestamp"))
        elif kind == "last_trade_price" and x.get("asset_id") in self.tokens:
            self.counts["trade"] += 1
            self.log.write("trade", mid=self.tokens[x["asset_id"]], price=float(x["price"]), size=float(x.get("size") or 0), side=x.get("side"), ts=x.get("timestamp"))

    def emit(self, tok: str, ts: object) -> None:
        book = self.books[tok]
        bid = max(book["bids"], default=None)
        ask = min(book["asks"], default=None)
        if (bid, ask) != book["best"]:  # only when a price changes: size-only changes are most of the stream and not needed
            book["best"] = (bid, ask)
            self.counts["book"] += 1
            self.log.write("book", mid=self.tokens[tok], bid=bid, ask=ask, bid_size=book["bids"].get(bid), ask_size=book["asks"].get(ask), ts=ts)

    async def poly_loop(self) -> None:
        while True:
            if not self.tokens:
                self.changed.clear()
                await self.changed.wait()
            self.changed.clear()
            tokens = list(self.tokens)
            try:
                async with websockets.connect(POLY_WS, ping_interval=20) as ws:
                    await ws.send(json.dumps({"assets_ids": tokens, "type": "market"}))
                    pinger = asyncio.create_task(self.poly_ping(ws))
                    waiter = asyncio.create_task(self.changed.wait())
                    try:
                        while not waiter.done():
                            recv = asyncio.create_task(ws.recv())
                            await asyncio.wait({recv, waiter}, return_when=asyncio.FIRST_COMPLETED)
                            if not recv.done():
                                recv.cancel()
                                break
                            raw = recv.result()
                            if raw == "PONG":
                                continue
                            d = json.loads(raw)
                            for x in d if isinstance(d, list) else [d]:
                                self.on_poly(x)
                    finally:
                        pinger.cancel()
                        waiter.cancel()
            except (websockets.ConnectionClosed, OSError, asyncio.TimeoutError) as e:
                print(f"Polymarket stream dropped: {e!r}", flush=True)
                self.changed.set()
                await asyncio.sleep(1)
            self.log.write("gap", feed="polymarket")

    @staticmethod
    async def poly_ping(ws) -> None:  # noqa: ANN001
        while True:
            await asyncio.sleep(10)
            await ws.send("PING")

    async def run(self) -> None:
        self.log.write("gap", feed="start")
        work = asyncio.gather(self.discover_loop(), self.manifold_loop(), self.poly_loop())
        try:
            await asyncio.wait_for(work, MAX_SEC or None)
        except asyncio.TimeoutError:
            print(f"stopping after {MAX_SEC:.0f}s; logged {self.counts}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        asyncio.run(Watch().run())
    except KeyboardInterrupt:
        pass
