"""How fast can this machine hear about a Kalshi trade, and reach Manifold? Public reads only: no key, no bets.

For about 100 seconds it asks Kalshi's public trade list (all markets, one request covers everything) 5 times a second on
one open connection, and notes how long after each trade's own time it first showed up here. Then it times Manifold's API,
and how late Manifold's public bet stream is.   python speed_probe.py
"""
import asyncio
import http.client
import json
import time
from datetime import datetime

import websockets

H = {"User-Agent": "Mozilla/5.0 research", "Accept": "application/json"}


def q(v: list[float]) -> str:
    v = sorted(v)
    return "  ".join(f"{n} {v[min(int(len(v) * p), len(v) - 1)]:.0f}" for n, p in (("10th", .1), ("median", .5), ("90th", .9))) + f" ms (n={len(v)})" if v else "none"


def kalshi(host: str, seconds: float, every: float) -> None:
    c = http.client.HTTPSConnection(host, timeout=10)
    seen, rtt, late, codes, first = set(), [], [], {}, True
    end = time.time() + seconds
    while time.time() < end:
        t0 = time.time()
        try:
            c.request("GET", "/trade-api/v2/markets/trades?limit=200", headers=H)
            r = c.getresponse()
            body = r.read()
        except (OSError, http.client.HTTPException):
            c = http.client.HTTPSConnection(host, timeout=10)
            continue
        t1 = time.time()
        codes[r.status] = codes.get(r.status, 0) + 1
        if r.status == 200:
            rtt.append((t1 - t0) * 1000)
            for x in json.loads(body)["trades"]:
                if x["trade_id"] not in seen:
                    seen.add(x["trade_id"])
                    if not first:
                        late.append((t1 - datetime.fromisoformat(x["created_time"].replace("Z", "+00:00")).timestamp()) * 1000)
            first = False
        elif r.status == 429:
            time.sleep(2)
        time.sleep(max(0.0, every - (time.time() - t0)))
    print(f"{host}\n  request time: {q(rtt)}  answers {codes}\n  trade known here after it happened: {q(late)}", flush=True)


def manifold() -> None:
    c = http.client.HTTPSConnection("api.manifold.markets", timeout=10)
    v = []
    for _ in range(25):
        t = time.time()
        c.request("GET", "/v0/bets?limit=1", headers=H)
        c.getresponse().read()
        v.append((time.time() - t) * 1000)
        time.sleep(0.2)
    print(f"api.manifold.markets\n  read request time: {q(v[1:])}", flush=True)
    c.request("POST", "/v0/bet", body=b"{}", headers={**H, "Content-Type": "application/json"})  # no key: refused, only timed
    c.getresponse().read()
    v = []
    for _ in range(10):
        t = time.time()
        c.request("POST", "/v0/bet", body=b"{}", headers={**H, "Content-Type": "application/json"})
        r = c.getresponse()
        r.read()
        v.append((time.time() - t) * 1000)
        time.sleep(0.3)
    print(f"  refused bet request (HTTP {r.status}): {q(v)}", flush=True)


async def stream() -> None:
    late = []
    async with websockets.connect("wss://api.manifold.markets/ws") as ws:
        await ws.send(json.dumps({"type": "subscribe", "txid": 1, "topics": ["global/new-bet"]}))
        end = time.time() + 25
        while time.time() < end:
            try:
                d = json.loads(await asyncio.wait_for(ws.recv(), 5))
            except asyncio.TimeoutError:
                continue
            late += [time.time() * 1000 - b["createdTime"] for b in (d.get("data") or {}).get("bets") or []]
    print(f"  bet stream behind the bet: {q(late)}", flush=True)


for h in ("api.elections.kalshi.com", "external-api.kalshi.com"):
    kalshi(h, 50, 0.2)
manifold()
asyncio.run(stream())
