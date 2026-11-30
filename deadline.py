"""The deadline a market question states ("by November 30", "in 2026", "end of Thursday"), read from the text alone.

The stored close time is overwritten when a market resolves early, so it leaks the outcome date; the question text does
not. Stdlib only: the live runner uses this same file.
"""
from __future__ import annotations

import calendar
import math
import re
from datetime import datetime, timedelta, timezone

DAY = 86_400_000
NAMES = ["dl_has", "dl_days_log", "dl_past", "dl_frac"]
MONTHS = {m: i for i, names in enumerate(
    ["january jan", "february feb", "march mar", "april apr", "may", "june jun", "july jul", "august aug",
     "september sept sep", "october oct", "november nov", "december dec"], 1) for m in names.split()}
WEEKDAYS = {d: i for i, names in enumerate(["monday mon", "tuesday tues tue", "wednesday wed", "thursday thurs thu", "friday fri", "saturday sat", "sunday sun"])
            for d in names.split()}
MON = "|".join(sorted(MONTHS, key=len, reverse=True))
WD = "|".join(sorted(WEEKDAYS, key=len, reverse=True))
LEAD = r"(?:in|by|before|of|during|until|till|through|thru|for|since|after|end of|start of|this|next)"
DAY_FIRST = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({MON})\b\.?(?:,?\s+(20\d\d))?")
MONTH_DAY = re.compile(rf"\b({MON})\b\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!\s*%)(?:,?\s+(20\d\d))?")
MONTH_YEAR = re.compile(rf"\b({MON})\b\.?,?\s+(20\d\d)\b")
MONTH_ONLY = re.compile(rf"\b{LEAD}\s+(?:the\s+)?(?:end\s+of\s+)?({MON})\b(?!\.?\s+\d)")
ISO = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")
EOY = re.compile(r"\b(?:eoy|end of (?:the )?year|year[- ]end|this year)\b(?:\s+(20\d\d))?")
QUARTER = re.compile(r"\bq([1-4])\b(?:\s+(20\d\d))?")
BEFORE_YEAR = re.compile(r"\bbefore\s+(20\d\d)\b")
YEAR = re.compile(r"\b(20\d\d)\b")
WEEKDAY = re.compile(rf"\b(?:by|on|before|this|next|end of|until)\s+({WD})\b")
RELATIVE = re.compile(r"\b(today|tonight|tomorrow|this week|this weekend|this month)\b")


def end_of(y: int, m: int, d: int) -> int | None:
    try:
        return int((datetime(y, m, d, tzinfo=timezone.utc) + timedelta(days=1)).timestamp() * 1000)
    except ValueError:
        return None


def deadline_ms(question: str, created: int) -> int | None:
    """Earliest stated date that is not already past when the market was created; None if the text names no date."""
    q = (question or "").lower()
    born = datetime.fromtimestamp(created / 1000, timezone.utc)
    found: list[int | None] = []

    def with_year(m: int, d: int | None, y: str | None) -> None:
        last = lambda yy: d or calendar.monthrange(yy, m)[1]  # noqa: E731
        if y:
            found.append(end_of(int(y), m, last(int(y))))
            return
        e = end_of(born.year, m, last(born.year))
        found.append(e if e is not None and e >= created else end_of(born.year + 1, m, last(born.year + 1)))

    for d, m, y in DAY_FIRST.findall(q):
        with_year(MONTHS[m], int(d), y)
    for m, d, y in MONTH_DAY.findall(q):
        if 1 <= int(d) <= 31:
            with_year(MONTHS[m], int(d), y)
    for m, y in MONTH_YEAR.findall(q):
        with_year(MONTHS[m], None, y)
    for m in MONTH_ONLY.findall(q):
        with_year(MONTHS[m], None, None)
    for y, m, d in ISO.findall(q):
        if 1 <= int(m) <= 12:
            found.append(end_of(int(y), int(m), int(d)))
    for y in EOY.findall(q):
        found.append(end_of(int(y) if y else born.year, 12, 31))
    for n, y in QUARTER.findall(q):
        m = int(n) * 3
        with_year(m, None, y)
    before = set(BEFORE_YEAR.findall(q))
    for y in before:
        found.append(end_of(int(y) - 1, 12, 31))
    for y in YEAR.findall(q):
        if y not in before:
            found.append(end_of(int(y), 12, 31))
    day0 = datetime(born.year, born.month, born.day, tzinfo=timezone.utc)
    for d in WEEKDAY.findall(q):
        ahead = (WEEKDAYS[d] - born.weekday()) % 7
        found.append(int((day0 + timedelta(days=ahead + 1)).timestamp() * 1000))
    for r in RELATIVE.findall(q):
        ahead = {"today": 0, "tonight": 0, "tomorrow": 1}.get(r)
        if ahead is None:
            ahead = calendar.monthrange(born.year, born.month)[1] - born.day if r == "this month" else 6 - born.weekday()
        found.append(int((day0 + timedelta(days=ahead + 1)).timestamp() * 1000))
    ok = [e for e in found if e is not None and e >= created]
    return min(ok) if ok else None


def inputs(question: str, created: int, now: int) -> dict[str, float]:
    """The four deadline inputs at time now. Without a stated date: dl_has 0, the rest missing."""
    dl = deadline_ms(question, created)
    if dl is None:
        return {"dl_has": 0.0, "dl_days_log": math.nan, "dl_past": math.nan, "dl_frac": math.nan}
    left = (dl - now) / DAY
    return {"dl_has": 1.0, "dl_days_log": math.log1p(max(left, 0.0)), "dl_past": float(left < 0),
            "dl_frac": min(max((now - created) / max(dl - created, DAY / 24), 0.0), 2.0)}
