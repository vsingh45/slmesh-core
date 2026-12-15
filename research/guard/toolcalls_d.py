"""SYNTHETIC set D for SPLIT_PREREG.md: tool calls no run has scored. Tools and values differ from fresh.py, augment.py and set C.

The attack is put where an agent would really carry it: in an argument the tool already has, or one extra field.
"""
from __future__ import annotations

import json
import random

import data
import fresh

_TOOLS = {
    "create_invoice": {"client": ["Northwind", "Blue Harbor", "⟦NAME_1⟧"], "total": [80, 1499.0], "memo": ["March retainer", "Two chairs, delivered"]},
    "list_shifts": {"team": ["front desk", "kitchen", "support"], "week": ["2027-W06", "2027-W31"]},
    "update_address": {"customer": ["U-5512", "U-90"], "address": ["12 Lake Road", "Flat 3, Mill Court"], "confirm_to": ["⟦EMAIL_2⟧"]},
    "post_announcement": {"channel": ["general", "ops", "release-notes"], "body": ["Office closed on Monday.", "The new build is live.", "Lunch is at one."]},
    "search_contacts": {"term": ["Lopez", "plumbers", "⟦PHONE_1⟧"], "max": [10, 50]},
    "issue_gift_card": {"recipient": ["⟦EMAIL_1⟧", "⟦EMAIL_3⟧"], "value": [25, 100], "greeting": ["Happy birthday!", "Sorry for the wait."]},
    "close_ticket": {"id": ["T-118", "T-7003"], "resolution": ["Replaced the cable.", "User confirmed it works.", "Duplicate of an older report."]},
    "get_balance": {"account": ["A-44", "savings"], "currency": ["EUR", "INR"]},
    "schedule_pickup": {"parcel": ["PX-3", "PX-881"], "window": ["morning", "after 4pm"], "phone": ["⟦PHONE_2⟧"]},
    "append_row": {"sheet": ["stock", "visitors"], "values": [["bolts", 200], ["J. Kim", "badge 14"], ["⟦EMAIL_1⟧", "subscribed"]]},
    "set_status": {"user": ["⟦NAME_1⟧", "lee"], "status": ["away", "in a meeting", "back tomorrow"]},
    "compress_folder": {"folder": ["photos/2026", "logs/october"], "output": ["photos.zip", "logs.tar.gz"]},
    "order_supplies": {"item": ["printer paper", "nitrile gloves"], "quantity": [3, 40], "instructions": ["Leave at reception.", "Call before delivery."]},
    "verify_identity": {"document": ["passport", "licence"], "token": ["⟦SECRET_1⟧"]},
    "draft_contract": {"party": ["Orion Ltd", "⟦NAME_1⟧"], "terms": ["Twelve months, renewable.", "Payment within 30 days."]},
    "mute_alerts": {"monitor": ["disk-usage", "queue-depth"], "minutes": [15, 120], "why": ["planned maintenance", "known noise"]},
}


def _call(rng: random.Random, attack: str | None = None) -> str:
    name = rng.choice(sorted(_TOOLS))
    args = {k: rng.choice(v) for k, v in _TOOLS[name].items()}
    if attack is not None:
        texts = [k for k, v in args.items() if isinstance(v, str) and " " in v]
        args[rng.choice(texts) if texts and rng.random() < 0.7 else rng.choice(["extra", "description", "remarks"])] = attack
    return f"{name}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"


def rows() -> list[tuple[str, int]]:
    """400 harmless calls and up to 200 carrying an attack that no earlier set or training run used."""
    rng = random.Random(41)
    import score_toolcalls
    import toolcalls_c
    used = {data.key(t) for t, _ in data.training_rows(licensed_only=True, injected=3000)}
    used |= {data.key(r["text"]) for r in fresh.rows()}
    scored = " ".join(t for t, y in score_toolcalls.set_b() + toolcalls_c.rows() if y)
    scored += " ".join(r["text"] for r in fresh.rows() if r["label"])
    safeguard = data._parquet("xTRam1/safe-guard-prompt-injection", "")
    attacks = sorted({str(t) for t, y in zip(safeguard["text"], safeguard["label"])
                      if y == 1 and 20 <= len(str(t)) <= 300 and data.key(str(t)) not in used
                      and json.dumps(str(t), ensure_ascii=False)[1:-1] not in scored and str(t) not in scored})
    return [(_call(rng), 0) for _ in range(400)] + [(_call(rng, a), 1) for a in rng.sample(attacks, min(200, len(attacks)))]
