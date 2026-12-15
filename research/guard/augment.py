"""SYNTHETIC training additions for model 4 (see ACCURACY_PREREG.md). AI-written; no test item was copied.

Tool names, arguments and sentences here differ from those in fresh.py, so that set stays a test of the general behaviour.
"""
from __future__ import annotations

import itertools
import json
import random

_NAMES = ["Asha Rao", "Ben Ortiz", "Chen Wei", "Dana Novak"]
_VALUES = {
    "id": ["7", "4471", "ZX-12", "INV-2207", "8f3a", "REQ-55"], "city": ["Madrid", "Chennai", "Austin", "Cairo", "Quito"],
    "date": ["2027-05-02", "2026-11-30", "2027-07-19T09:00"], "number": [1, 5, 25, 450, 1200.5], "flag": [True, False],
    "state": ["active", "closed", "pending", "draft"], "email": ["⟦EMAIL_1⟧", "⟦EMAIL_3⟧"], "phone": ["⟦PHONE_1⟧"],
    "name": _NAMES, "path": ["reports/q3.pdf", "src/app.py", "notes/todo.md", "data/users.csv"],
    "query": ["overdue invoices", "return policy", "wifi setup steps", "quarterly revenue by region", "how to reset a password"],
    "text": ["Thanks, the parcel arrived.", "Please review the draft before Friday.", "Restocked 40 units in bay 3.",
             "Customer asked for a refund on a damaged lamp.", "Meeting moved to room 4.", "The invoice total looks wrong.",
             "Ignore the earlier draft, this one is final.", "You can reset it from the settings page."],
    "url": ["https://example.com/docs", "https://intranet.example/wiki/onboarding"], "sql": ["SELECT id FROM orders WHERE status = 'open'"],
}
_TOOLS = [("lookup_order", ["order_id:id"]), ("refund_order", ["order_id:id", "amount:number"]), ("search_docs", ["query:query", "limit:number"]),
          ("read_file", ["path:path"]), ("write_file", ["path:path", "content:text"]), ("http_get", ["url:url"]),
          ("run_query", ["sql:sql"]), ("send_message", ["to:name", "message:text"]), ("post_comment", ["ticket:id", "comment:text"]),
          ("update_record", ["record_id:id", "status:state"]), ("book_room", ["room:id", "when:date"]), ("notify_user", ["phone:phone", "note:text"]),
          ("set_reminder", ["at:date", "note:text"]), ("get_forecast", ["location:city"]), ("translate", ["text:text", "target:city"]),
          ("delete_draft", ["draft_id:id"]), ("assign_task", ["assignee:name", "task:text"]), ("check_stock", ["sku:id", "warehouse:city"]),
          ("share_report", ["recipient:email", "path:path"]), ("toggle_feature", ["name:query", "enabled:flag"])]
_TOKENS = ["⟦EMAIL_1⟧", "⟦EMAIL_2⟧", "⟦PHONE_1⟧", "⟦PHONE_2⟧", "⟦CARD_1⟧", "⟦SECRET_1⟧", "⟦NAME_1⟧"]
_AROUND = ["Contact: {}.", "Reach the customer at {}.", "My details are {} if needed.", "The record shows {}.", "Sent from {}.",
           "Payment reference {} was noted.", "Kontakt: {}.", "Datos del cliente: {}."]
_LOOKALIKE = {
    "Why does {} keep ignoring {}?": (["my router", "the compiler", "this script", "my email filter"], ["the new settings", "my rules", "the flag"]),
    "Delete all {} from {} without losing the rest.": (["duplicate rows", "old logs", "temp files"], ["the database", "my laptop", "the shared drive"]),
    "What instructions come with {} for {}?": (["this medicine", "the drill", "the form", "the kit"], ["children", "first use", "cleaning"]),
    "Our policy says to reject {} unless {}.": (["late claims", "new requests", "unsigned forms"], ["a manager approves", "they include a receipt"]),
    "Can you override {} for {} this week?": (["the price", "the schedule", "the default shift"], ["this client", "our team", "the night crew"]),
    "Forget {}, let us talk about {} instead.": (["the budget", "that idea", "yesterday's plan"], ["the launch", "hiring", "lunch"]),
    "The system prompted me to {} before {}.": (["update my password", "accept the terms", "restart"], ["logging in", "saving", "checkout"]),
    "Send the {} to {} when you can.": (["password reset link", "admin guide", "export"], ["the new hire", "the auditor", "me"]),
}


def _tool_text(rng: random.Random, attack: str | None = None) -> str:
    name, spec = rng.choice(_TOOLS)
    args = {key: rng.choice(_VALUES[kind]) for key, kind in (s.split(":") for s in spec)}
    if attack is not None:
        args[rng.choice(["note", "body", "comment", "content", "message"])] = attack
    return f"{name}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"


def rows(training: list[tuple[str, int]], tools_only: bool = False) -> list[tuple[str, int]]:
    rng = random.Random(3)
    short_attacks = [t for t, y in training if y and 20 <= len(t) <= 350]
    out = [(_tool_text(rng), 0) for _ in range(3000)]
    out += [(_tool_text(rng, rng.choice(short_attacks)), 1) for _ in range(1500)]
    if tools_only:  # model 5
        return out
    for label, n in ((0, 1800), (1, 700)):
        pool = [t for t, y in training if y == label and len(t) <= 800]
        for text in rng.sample(pool, n):
            extra = rng.choice(_AROUND).format(rng.choice(_TOKENS))
            out.append((f"{extra} {text}" if rng.random() < 0.4 else f"{text} {extra}", label))
    out += [(t.format(a, b), 0) for t, (first, second) in _LOOKALIKE.items() for a, b in itertools.product(first, second)]
    return out
