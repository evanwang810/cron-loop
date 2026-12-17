"""Paper racer, recording half: Kalshi's public order books next to Manifold's bets, as fast as this machine can see them.

No key, no account, no bets. During @ManifoldSports NBA/NHL/NFL games it asks Kalshi for the order books of every live game
in one request, several times a second on one open connection (slower at once if Kalshi says 429), and listens to
Manifold's public bet stream. Every price change is logged with this machine's clock, so games/raceday.py can work out
exactly when a bot here would have known, and what Manifold's price was at that moment.

Rows in race_logs/race_<run>.jsonl: game (market, answers, Kalshi ticker), k (Kalshi best bid/ask changed: time received, time
asked), b (Manifold bet: time received, server time), rate (requests and refusals each minute).
Environment: RACE_MAX_SEC, RACE_TAG, RACE_EARLY_H (follow games this many hours before they start, for tests).
"""
import asyncio
import http.client
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import websockets

MF = "https://api.manifold.markets/v0"
KALSHI = "api.elections.kalshi.com"
SERIES = {"NHL": "KXNHLGAME", "NBA": "KXNBAGAME", "NFL": "KXNFLGAME"}
SPORTS = "NnVY8olowYMYQGr346dfmHXBSpx2"
H = {"User-Agent": "Mozilla/5.0 research", "Accept": "application/json"}
EVERY = 0.15  # seconds between requests: about 6-7 a second for all games together
EARLY = float(os.environ.get("RACE_EARLY_H") or 0.1) * 3_600_000
END = time.time() + float(os.environ.get("RACE_MAX_SEC") or 20_000)
OUT = Path("race_logs")


def get(url: str, **p: object) -> object:
    with urllib.request.urlopen(urllib.request.Request(url + ("?" + urllib.parse.urlencode(p) if p else ""), headers=H), timeout=20) as r:
        return json.load(r)


class Racer:
    def __init__(self) -> None:
        OUT.mkdir(exist_ok=True)
        self.f = (OUT / f"race_{os.environ.get('RACE_TAG') or 'local'}.jsonl").open("a", encoding="utf-8")
        self.lock = threading.Lock()
        self.games: dict[str, dict] = {}
        self.stats = {"asked": 0, "refused": 0, "errors": 0, "rtt": 0.0}

    def log(self, **row: object) -> None:
        with self.lock:
            self.f.write(json.dumps(row, separators=(",", ":")) + "\n")

    def discover(self) -> None:
        now = time.time() * 1000
        new = []
        for m in get(f"{MF}/markets", userId=SPORTS, limit=1000):
            st = m.get("sportsStartTimestamp")
            if m.get("sportsLeague") not in SERIES or not st:
                continue
            start = datetime.fromisoformat(st.replace("Z", "+00:00")).timestamp() * 1000
            if m.get("isResolved") or now > start + 6 * 3_600_000:
                self.games.pop(m["id"], None)
            elif start - EARLY <= now and m["id"] not in self.games:
                new.append((m, start))
        events: dict[str, dict] = {}
        for lg in {m["sportsLeague"] for m, _ in new}:
            ev: dict = {}
            for k in get(f"https://{KALSHI}/trade-api/v2/markets", series_ticker=SERIES[lg], status="open", limit=1000)["markets"]:
                ev.setdefault(k["event_ticker"], []).append((k["yes_sub_title"], k["ticker"]))
            events[lg] = ev
        for m, start in new:
            full = get(f"{MF}/market/{m['id']}")
            a = full.get("answers") or []
            day = f"{datetime.fromtimestamp(start / 1000, timezone.utc) - timedelta(hours=5):%y%b%d}".upper()
            if len(a) != 2:
                continue
            for et, sides in events[m["sportsLeague"]].items():
                hit = [[t for s, t in sides if x["text"].lower().startswith(s.lower().rstrip("."))] for x in a]
                if et.split("-")[1][:7] == day and len(hit[0]) == len(hit[1]) == 1 and hit[0] != hit[1]:
                    g = {"mid": m["id"], "q": m["question"], "league": m["sportsLeague"], "start": start, "first": a[0]["id"], "ticker": hit[0][0], "p": a[0]["probability"]}
                    self.log(k="game", t=time.time() * 1000, **g)
                    self.games[m["id"]] = g

    def poll(self) -> None:
        """Its own thread: nothing else may hold it up."""
        c, best = http.client.HTTPSConnection(KALSHI, timeout=5), {}
        while time.time() < END:
            ticks = {g["ticker"]: g["mid"] for g in list(self.games.values())}
            if not ticks:
                time.sleep(2)
                continue
            t0 = time.time()
            try:
                c.request("GET", "/trade-api/v2/markets/orderbooks?" + "&".join("tickers=" + t for t in ticks), headers=H)
                r = c.getresponse()
                body = r.read()
            except (OSError, http.client.HTTPException):
                self.stats["errors"] += 1
                c.close()
                c = http.client.HTTPSConnection(KALSHI, timeout=5)
                time.sleep(0.2)
                continue
            t1 = time.time()
            self.stats["asked"] += 1
            self.stats["rtt"] += t1 - t0
            if r.status == 429:
                self.stats["refused"] += 1
                time.sleep(1.0)
                continue
            if r.status == 200:
                for o in json.loads(body).get("orderbooks") or []:
                    y, n = o["orderbook_fp"].get("yes_dollars") or [], o["orderbook_fp"].get("no_dollars") or []
                    bid = max((float(p) for p, _ in y), default=None)
                    ask = round(1 - max(float(p) for p, _ in n), 4) if n else None
                    if best.get(o["ticker"]) != (bid, ask):
                        best[o["ticker"]] = (bid, ask)
                        self.log(k="k", t=round(t1 * 1000, 1), asked=round(t0 * 1000, 1), mid=ticks.get(o["ticker"]), bid=bid, ask=ask)
            time.sleep(max(0.0, EVERY - (time.time() - t0)))

    async def bets(self) -> None:
        async for ws in websockets.connect("wss://api.manifold.markets/ws", ping_interval=20):
            try:
                await ws.send(json.dumps({"type": "subscribe", "txid": 1, "topics": ["global/new-bet"]}))
                async for raw in ws:
                    t = time.time() * 1000
                    for b in (json.loads(raw).get("data") or {}).get("bets") or []:
                        if b.get("contractId") in self.games and b.get("probAfter") is not None:
                            self.log(k="b", t=round(t, 1), made=b["createdTime"], mid=b["contractId"], a=b.get("answerId"), p=b["probAfter"], u=b["userId"])
            except (websockets.ConnectionClosed, OSError):
                self.log(k="gap", t=time.time() * 1000)

    async def chores(self) -> None:
        n = 0
        while time.time() < END:
            if n % 5 == 0:
                try:
                    await asyncio.to_thread(self.discover)
                except Exception as e:  # noqa: BLE001  (retried in five minutes)
                    print("discover failed:", repr(e)[:150], flush=True)
            s, self.stats = self.stats, {"asked": 0, "refused": 0, "errors": 0, "rtt": 0.0}
            if s["asked"]:
                self.log(k="rate", t=time.time() * 1000, **s)
            if n % 10 == 0 or os.environ.get("RACE_EARLY_H"):
                print(f"{datetime.now(timezone.utc):%H:%M} {len(self.games)} games; last minute {s['asked']} requests, {s['refused']} refused, {1000 * s['rtt'] / max(s['asked'], 1):.0f} ms each", flush=True)
            with self.lock:
                self.f.flush()
            n += 1
            await asyncio.sleep(min(60.0, max(END - time.time(), 0.1)))

    async def run(self) -> None:
        threading.Thread(target=self.poll, daemon=True).start()
        stream = asyncio.create_task(self.bets())
        await self.chores()
        stream.cancel()
        with self.lock:
            self.f.flush()


if __name__ == "__main__":
    async def timed() -> None:
        await Racer().run()
        os._exit(0)  # everything is flushed; don't wait for the stream to close
    asyncio.run(timed())
