"""Second strategy: when Polymarket and Manifold price the same question far apart, buy Manifold toward Polymarket.

Backtest (May to Oct 2026, 82 hand-matched markets): 10 mana at gaps of 8+ points, sold once the gap is under 1 point,
made +18% on stake. Pairs come from pairs.json (reviewed by hand) plus automatic matches of near-identical titles with
the same stated deadline. Only reads Polymarket's public data; every order is on Manifold.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

import amm
import api
import deadline
from book import MIN_TRADERS, Entry, limit_for

GAMMA = "https://gamma-api.polymarket.com/markets"
MIN_VOLUME, MAX_PAGES, MAX_SPREAD = 100_000, 120, 0.06
JUNK = re.compile(r"up or down|\bvs\.?\b|o/u|spread:|price of (bitcoin|ethereum|solana|xrp)|(bitcoin|ethereum|solana|xrp|btc|eth) (above|below|reach|dip|hit|price)|highest temperature|tweets? ", re.I)
STOP = set("the a an of in on by to be is will and or for at with from as it this that than before after end any have has does do not no yes his her its".split())
TAG = re.compile(r"\[[^\]]*\]")
DAY = 86_400_000


def fetch(url: str, **params: object) -> object:
    req = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params, doseq=True)}", headers={"User-Agent": "Mozilla/5.0 loop", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def key(question: str) -> str:
    """A title with tags, years, punctuation and filler words removed, so only near-identical questions share a key."""
    words = re.findall(r"[a-z0-9$%.]+", TAG.sub(" ", question.lower()))
    return " ".join(w.strip(".") for w in words if w.strip(".") and w not in STOP and not re.fullmatch(r"20\d\d", w))


def stamp(iso: str | None) -> int | None:
    return int(np.datetime64(iso[:19], "ms").astype(np.int64)) if iso else None


def polymarket_open() -> list[dict]:
    out, cursor = [], None
    for _ in range(MAX_PAGES):
        params = {"closed": "false", "volume_num_min": MIN_VOLUME, "limit": 100} | ({"after_cursor": cursor} if cursor else {})
        r = fetch(GAMMA + "/keyset", **params)
        page = r.get("markets") or []
        out += [m for m in page if m.get("outcomes") == '["Yes", "No"]' and not m.get("gameStartTime") and not m.get("sportsMarketType")
                and not JUNK.search(m.get("question") or "")]
        if not page or not r.get("next_cursor") or r["next_cursor"] == cursor:
            break
        cursor = r["next_cursor"]
        time.sleep(0.1)
    return out


def auto_pairs(now: int) -> list[dict]:
    """Open Manifold yes/no markets whose title matches an open Polymarket market and whose stated deadline agrees."""
    by_key: dict[str, list[dict]] = {}
    for m in polymarket_open():
        by_key.setdefault(key(m["question"]), []).append(m)
    out, seen = [], set()
    for sort in ("most-popular", "liquidity", "24-hour-vol", "newest"):  # the search refuses to page past 1,000, so take four views
        page = api.get("search-markets", term="", filter="open", contractType="BINARY", sort=sort, limit=1000)
        for m in page:
            if m["id"] in seen:
                continue
            seen.add(m["id"])
            q = m["question"]
            tags = [t.lower() for t in TAG.findall(q)]
            if (m.get("uniqueBettorCount") or 0) < MIN_TRADERS or any("polymarket" not in t or "not" in t for t in tags):
                continue
            mine = deadline.deadline_ms(q, int(m["createdTime"]))
            years = set(re.findall(r"20\d\d", q))
            for p in by_key.get(key(q), []):
                if years and years != set(re.findall(r"20\d\d", p["question"])):
                    continue  # "2026-2027" is not "2026"
                theirs = deadline.deadline_ms(p["question"], stamp(p.get("createdAt")) or now) or stamp(p.get("endDate"))
                if mine is None and deadline.deadline_ms(p["question"], now) is not None:
                    continue  # they state a date and we do not: not the same question
                if mine is not None and (theirs is None or abs(mine - theirs) > 3 * DAY):
                    continue
                out.append({"poly": p["id"], "cid": m["id"], "flip": False, "q": q[:80]})
    return out


class Gaps:
    def __init__(self, trader, cfg: dict, tradable, say) -> None:  # noqa: ANN001
        self.t, self.cfg, self.tradable, self.say = trader, cfg, tradable, say
        path = Path(__file__).parent / "pairs.json"
        self.pairs = {p["cid"]: p for p in (json.loads(path.read_text(encoding="utf-8")) if path.exists() else [])}
        reviewed = len(self.pairs)
        try:
            for p in auto_pairs(int(time.time() * 1000)):
                self.pairs.setdefault(p["cid"], p)
        except Exception as e:  # noqa: BLE001
            say(f"polymarket matching failed, using the reviewed pairs only: {e}")
        say(f"polymarket pairs: {reviewed} reviewed + {len(self.pairs) - reviewed} matched by title")

    def prices(self) -> dict[str, float]:
        """Polymarket Yes price per market id: the middle of a tight bid and ask, live markets only."""
        ids = sorted({p["poly"] for p in self.pairs.values()})
        out = {}
        for a in range(0, len(ids), 40):
            for m in fetch(GAMMA, id=ids[a:a + 40], limit=100):
                bid, ask = m.get("bestBid"), m.get("bestAsk")
                if m.get("closed") or not m.get("acceptingOrders") or bid is None or ask is None or ask - bid > MAX_SPREAD or ask <= bid:
                    continue
                out[m["id"]] = (float(bid) + float(ask)) / 2
        return out

    def step(self, now: int) -> None:
        book, cfg = self.t.book, self.cfg
        prices = self.prices()
        for cid, pair in self.pairs.items():
            q = prices.get(pair["poly"])
            pos = book.positions.get(cid)
            if q is None or (pos is not None and pos.source != "poly"):
                continue
            target = 1.0 - q if pair["flip"] else q
            try:
                gap = target - float(api.get(f"market/{cid}/prob")["prob"])
                done = pos is not None and (abs(gap) < cfg["exit"] or (gap > 0) != (pos.side == "YES"))
                if not done and (pos is not None or abs(gap) < cfg["gap"]):
                    continue
                m = api.get(f"market/{cid}")
                if not self.tradable(m) or (m.get("uniqueBettorCount") or 0) < MIN_TRADERS:
                    continue
                pp, price = float(m.get("p") or 0.5), float(m["probability"])
                liq = float(m["pool"]["YES"]) ** pp * float(m["pool"]["NO"]) ** (1 - pp)
                gap = target - price
                if pos is not None:
                    if abs(gap) < cfg["exit"] or (gap > 0) != (pos.side == "YES"):
                        self.t.sell(cid, pos, float(amm.sell_value(price, liq, pp, pos.side == "YES", pos.shares)[0]), price, now, "poly sold")
                    continue
                yes = gap > 0
                shares, after = amm.buy_shares(price, liq, pp, yes, np.array([float(cfg["stake"])]))
                if abs(gap) < cfg["gap"] or liq < 1 or book.cash < cfg["stake"] or abs(target - float(after[0])) < abs(gap) / 2:
                    continue  # the gap went away, or our own stake would close most of it
                side = "YES" if yes else "NO"
                self.t.buy(cid, m, Entry(side, float(cfg["stake"]), float(shares[0]), float(after[0]), abs(gap)), price, now, "poly")
            except Exception as e:  # noqa: BLE001
                self.say(f"polymarket step error {cid}: {e}")
