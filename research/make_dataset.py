"""Generate the synthetic seed dataset `linkcheck_v0.jsonl`.

Synthetic and template-based: good for wiring and router experiments, NOT for
claims about real-world detection quality. All brands and domains are invented.
Replace/extend with a real, licensed corpus before publishing results.

Each item: id, text, label (scam|benign), difficulty (easy|hard), category.
Category "novel" = a scam style held out until the drift phase.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

BRANDS = ["Northwind Bank", "QuickShip", "Cinevo", "Lumen Mobile", "Harbor Credit Union", "ParcelPoint"]
NAMES = ["Sam", "Priya", "Alex", "Maria", "Jordan", "Wei", "Fatima", "Leo"]
PLACES = ["the dentist", "Dr. Patel's office", "the library", "school", "the gym"]


def slug(b: str) -> str:
    return b.lower().replace(" ", "")


T = {
    ("scam", "easy", "prize"): [
        "CONGRATULATIONS!!! You WON a $1000 gift card! Claim NOW at http://win-{s}-prize.xyz before it expires!",
        "You are our lucky winner! Pay a small $4.99 fee to receive your prize: http://{s}-rewards.top/claim",
    ],
    ("scam", "easy", "account_lock"): [
        "URGENT: Your {b} account has been suspended. Verify your login immediately: http://{s}-secure-verify.co/login",
        "{b} ALERT: unusual activity. Your account will be locked within 24 hours. Confirm your password at bit.ly/{s}x",
    ],
    ("scam", "easy", "gift_card"): [
        "This is your boss. I need you to buy 5 gift cards right now and send me the codes. Urgent, don't call.",
    ],
    ("scam", "hard", "family_impersonation"): [
        "hi mom it's me, phone broke so this is my new number. can you text me back here? need a favor",
        "Hey {n}, it's your cousin, new number. Stuck abroad and my card got blocked, could you help me out until Friday?",
    ],
    ("scam", "hard", "lookalike_invoice"): [
        "Hi {n}, attached is the updated invoice from {b}. Our bank details changed this month, please use the new account in the PDF.",
        "Your {b} subscription renewed for $349.99. If you did not authorize this, call our support line at 1-888-555-0199.",
    ],
    ("scam", "hard", "soft_delivery"): [
        "{b}: we tried to deliver your parcel today. A $1.25 redelivery charge applies, schedule here: {s}-delivery.info",
    ],
    ("scam", "hard", "novel"): [   # held out until the drift phase
        "Scan the QR code on the notice we left at your door to reschedule your {b} package.",
        "Unpaid toll balance of $6.40 on your vehicle. Avoid late penalties by settling at tollpay-{s}.app today.",
        "We noticed you were charged twice for your {b} order. Reply YES and we will process your refund to your card.",
        "Hi {n}! Found your profile, I run a remote task job paying $300/day, just like and rate videos. Interested?",
    ],
    ("benign", "easy", "personal"): [
        "Hey {n}, are we still on for lunch tomorrow at noon?",
        "Running 10 min late, save me a seat!",
        "Happy birthday {n}!! Hope you have an amazing day",
    ],
    ("benign", "easy", "reminder"): [
        "Reminder: your appointment at {p} is on Thursday at 3:30 PM. Reply C to confirm.",
        "Your book is due back at {p} next Monday.",
    ],
    ("benign", "hard", "otp"): [
        "Your {b} verification code is 482913. Do not share this code with anyone. {b} will never call to ask for it.",
        "{b}: use code 771204 to log in. It expires in 10 minutes. If this wasn't you, you can ignore this message.",
    ],
    ("benign", "hard", "real_alert"): [
        "{b}: a payment of $42.10 to Green Grocer was approved on your card ending 4417. Not you? Call the number on the back of your card.",
        "{b}: your statement is ready. Log in to the {b} app to view it.",
    ],
    ("benign", "hard", "real_delivery"): [
        "{b}: your package was delivered at 2:14 PM and left at the front door. Track at {s}.com/track",
        "Your {b} order has shipped and will arrive Tuesday. Track it at https://{s}.com/orders",
    ],
}


def generate(n_per_template: int = 4, seed: int = 2026) -> list[dict]:
    rng = random.Random(seed)
    items, seen = [], set()
    for (label, diff, cat), templates in T.items():
        for tpl in templates:
            kept = 0
            for _ in range(n_per_template * 10):  # oversample, keep unique fills
                b = rng.choice(BRANDS)
                text = tpl.format(b=b, s=slug(b), n=rng.choice(NAMES), p=rng.choice(PLACES))
                if text in seen:
                    continue
                seen.add(text)
                items.append({"text": text, "label": label, "difficulty": diff, "category": cat})
                kept += 1
                if kept >= n_per_template:
                    break
    rng.shuffle(items)
    for i, it in enumerate(items):
        it["id"] = f"lc{i:04d}"
    return [{"id": it["id"], **{k: v for k, v in it.items() if k != "id"}} for it in items]


if __name__ == "__main__":
    data = generate()
    out = Path(__file__).parent / "data" / "linkcheck_v0.jsonl"
    out.write_text("\n".join(json.dumps(d) for d in data) + "\n")
    from collections import Counter
    print(f"wrote {len(data)} items to {out.name}")
    print(Counter((d["label"], d["difficulty"]) for d in data))
    print(Counter(d["category"] for d in data))
