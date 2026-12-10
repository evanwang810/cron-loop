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
- score  a score or game-status change from a free live feed (ESPN scoreboards for NBA/NHL/NFL, the NHL's own API)
- pscore a message from Polymarket's live sports stream (push, no key) for the leagues we watch, when it changes
- escore a score or status change from ESPN's own push stream (FastCast, the feed behind espn.com's live scoreboards;
         no key): event id, teams, scores, status, ESPN's server time "ts"
- eraw   the raw score/status operations of each ESPN push message (kept in case the state tracking is wrong)
- gap    a feed dropped and reconnected, or the logger started (the replay skips the next 30 seconds)

Reads public data only: no API key, no bets, nothing about the user's account.

Score feeds (added 2026-12-10, reading fixed before any data): the first three logged games showed the winning bot
moving before Polymarket's book, so the book is not the fastest signal. For every NHL goal and NFL score: the seconds
between Manifold's first 3+ point move toward the scoring team and our receipt of the score change. If the feeds
arrive after that move in most cases, free score feeds cannot beat the bots and only a paid real-time feed could.

py -m games.watch            (runs until stopped)

Environment: GAMES_OUT (log folder), GAMES_TAG (put in the file name, e.g. a run id), GAMES_MAX_SEC (stop after this
many seconds), GAMES_BEFORE_H (start following a game this many hours before it begins; default 2).
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import zlib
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
SCORE_SEC = 3
ESPN = {"NBA": "basketball/nba", "NHL": "hockey/nhl", "NFL": "football/nfl"}
NHL_API = "https://api-web.nhle.com/v1/score/now"
POLY_SPORTS_WS = "wss://sports-api.polymarket.com/ws"
FASTCAST_HOST = "https://fastcast.semfs.engsvc.go.com/public/websockethost"
FASTCAST_TOPICS = ("event-hockey-nhl", "event-basketball-nba", "event-football-nfl")
POLY_LEAGUES = {"nba", "nhl", "nfl", "cs2", "dota2", "cbb", "cfb", "lol", "val"}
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

    # ---- live scores
    @staticmethod
    def espn(league: str) -> list[tuple]:
        out = []
        for e in fetch(f"https://site.api.espn.com/apis/site/v2/sports/{ESPN[league]}/scoreboard").get("events") or []:
            c = {t["homeAway"]: t for t in e["competitions"][0]["competitors"]}
            st = e.get("status") or {}
            out.append(("espn", e["id"], c["away"]["team"]["displayName"], c["home"]["team"]["displayName"], c["away"].get("score"), c["home"].get("score"),
                        (st.get("type") or {}).get("name"), st.get("displayClock"), st.get("period")))
        return out

    @staticmethod
    def nhl() -> list[tuple]:
        return [("nhl", str(g["id"]), g["awayTeam"]["name"]["default"], g["homeTeam"]["name"]["default"], g["awayTeam"].get("score"), g["homeTeam"].get("score"),
                 g.get("gameState"), (g.get("clock") or {}).get("timeRemaining"), g.get("period")) for g in fetch(NHL_API).get("games") or []]

    async def scores_loop(self) -> None:
        last: dict[tuple, tuple] = {}
        while True:
            await asyncio.sleep(SCORE_SEC)
            now = now_ms()
            leagues = {p["league"] for p in self.pairs.values() if p["start"] - 300_000 <= now}
            jobs = [(lg, self.espn, (lg,)) for lg in leagues if lg in ESPN] + ([("NHL", self.nhl, ())] if "NHL" in leagues else [])
            for lg, fn, args in jobs:
                try:
                    rows = await asyncio.to_thread(fn, *args)
                except Exception:  # noqa: BLE001  (a failed poll is simply retried)
                    continue
                for src, gid, away, home, sa, sh, status, clock, period in rows:
                    if last.get((src, gid)) != (sa, sh, status):
                        last[(src, gid)] = (sa, sh, status)
                        self.counts["score"] = self.counts.get("score", 0) + 1
                        self.log.write("score", src=src, league=lg, gid=gid, away=away, home=home, away_score=sa, home_score=sh, status=status, clock=clock, period=period)

    # ---- ESPN FastCast (push)
    @staticmethod
    def _patch(doc: object, ops: list) -> object:
        """Apply JSON-patch operations (add/replace/remove) to doc in place; returns the (possibly new) root."""
        for op in ops:
            parts = [x.replace("~1", "/").replace("~0", "~") for x in op.get("path", "").split("/")[1:]]
            if not parts:
                doc = op.get("value")
                continue
            parent = doc
            for x in parts[:-1]:
                parent = parent[int(x)] if isinstance(parent, list) else parent[x]
            key = parts[-1]
            if isinstance(parent, list):
                i = len(parent) if key == "-" else int(key)
                if op["op"] == "add":
                    parent.insert(i, op["value"])
                elif op["op"] == "replace":
                    parent[i] = op["value"]
                elif op["op"] == "remove":
                    parent.pop(i)
            else:
                if op["op"] in ("add", "replace"):
                    parent[key] = op["value"]
                elif op["op"] == "remove":
                    parent.pop(key, None)
        return doc

    def _espn_scan(self, topic: str, doc: dict, last: dict, ts: object) -> None:
        for sp in doc.get("sports") or []:
            for lg in sp.get("leagues") or []:
                for ev in lg.get("events") or []:
                    comp = {c.get("homeAway"): c for c in ev.get("competitors") or []}
                    st = ((ev.get("fullStatus") or {}).get("type") or {})
                    state = ((comp.get("away") or {}).get("score"), (comp.get("home") or {}).get("score"), st.get("name"), (ev.get("fullStatus") or {}).get("period"))
                    if last.get(ev.get("id")) != state:
                        last[ev.get("id")] = state
                        self.counts["escore"] = self.counts.get("escore", 0) + 1
                        self.log.write("escore", topic=topic, eid=ev.get("id"), name=ev.get("name"), away_score=state[0], home_score=state[1],
                                       status=state[2], period=state[3], clock=(ev.get("fullStatus") or {}).get("displayClock"), ts=ts)

    async def espn_loop(self) -> None:
        while True:
            try:
                h = await asyncio.to_thread(fetch, FASTCAST_HOST)
                url = f"wss://{h['ip']}:{h['securePort']}/FastcastService/pubsub/profiles/12000?TrafficManager-Token={h['token']}"
                async with websockets.connect(url, ping_interval=20, open_timeout=15) as ws:
                    await ws.send(json.dumps({"op": "C"}))
                    sid = json.loads(await ws.recv())["sid"]
                    for tc in FASTCAST_TOPICS:
                        await ws.send(json.dumps({"op": "S", "sid": sid, "tc": tc}))
                    docs: dict[str, dict] = {}
                    last: dict = {}
                    async for raw in ws:
                        d = json.loads(raw)
                        tc, op = d.get("tc"), d.get("op")
                        if op == "H" and isinstance(d.get("pl"), str) and d["pl"].startswith("http"):
                            docs[tc] = await asyncio.to_thread(fetch, d["pl"])
                            self._espn_scan(tc, docs[tc], last, None)
                            continue
                        if op not in ("P", "R") or not d.get("pl"):
                            continue
                        body = json.loads(d["pl"]) if isinstance(d["pl"], str) else d["pl"]
                        pl, ts = body.get("pl"), body.get("ts")
                        if body.get("~c") and isinstance(pl, str):
                            pl = zlib.decompress(base64.b64decode(pl)).decode("utf-8")
                        ops = json.loads(pl) if isinstance(pl, str) else pl
                        if isinstance(ops, dict):
                            docs[tc] = ops
                        elif isinstance(ops, list):
                            keep = [o for o in ops if re.search(r"score|status|period", o.get("path", ""))]
                            if keep:
                                self.log.write("eraw", topic=tc, ts=ts, ops=keep[:50])
                            if tc in docs:
                                try:
                                    docs[tc] = self._patch(docs[tc], ops)
                                except (KeyError, IndexError, ValueError, TypeError):
                                    docs.pop(tc, None)  # out of step: wait for the next checkpoint (eraw keeps the raw data)
                                    continue
                        if tc in docs:
                            self._espn_scan(tc, docs[tc], last, ts)
            except Exception as e:  # noqa: BLE001  (any failure: reconnect)
                print(f"ESPN stream dropped: {e!r}", flush=True)
            self.log.write("gap", feed="espn")
            await asyncio.sleep(2)

    async def poly_sports_loop(self) -> None:
        last: dict[str, tuple] = {}
        async for ws in websockets.connect(POLY_SPORTS_WS, ping_interval=20):
            try:
                async for raw in ws:
                    try:
                        d = json.loads(raw)
                    except ValueError:
                        continue
                    for x in d if isinstance(d, list) else [d]:
                        if not isinstance(x, dict) or x.get("leagueAbbreviation") not in POLY_LEAGUES:
                            continue
                        key = str(x.get("gameId") or x.get("slug"))
                        state = (x.get("score"), x.get("period"), x.get("status"), x.get("live"), x.get("ended"))
                        if last.get(key) != state:
                            last[key] = state
                            self.counts["pscore"] = self.counts.get("pscore", 0) + 1
                            self.log.write("pscore", **{k: x.get(k) for k in ("gameId", "slug", "leagueAbbreviation", "homeTeam", "awayTeam", "score", "period",
                                                                              "elapsed", "status", "live", "ended", "finishedTimestamp")})
            except (websockets.ConnectionClosed, OSError) as e:
                print(f"Polymarket sports stream dropped: {e!r}", flush=True)
            self.log.write("gap", feed="poly_sports")
            await asyncio.sleep(1)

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
        work = asyncio.gather(self.discover_loop(), self.manifold_loop(), self.poly_loop(), self.scores_loop(), self.poly_sports_loop(), self.espn_loop())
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
