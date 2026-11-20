"""Render structured SYNTHETIC facts as natural text with a model that is not evaluated.

Renderer: llama3.1:8b through a local Ollama. The evaluated models are Qwen3-0.6B (base and LoRA),
gemma3:1b, Qwen2.5-7B-Instruct, Foundation-Sec-8B and FunctionGemma-270M; the renderer is none of
them. (If llama3.1 is ever evaluated on this data, re-render with another model first.)

The renderer is told every fact, in plain sentences, and must not state a decision. Each text is
then checked mechanically:
  - retention: the decisive numbers, names and domains must appear in the text;
  - leakage: no decision words (fraud, scam, phishing, "needs review", ...);
Texts that fail are re-rendered up to MAX_TRIES times with other seeds; items that still fail
are dropped and counted. The checks catch dropped or leaked facts, not a fact written wrongly
(for example a swapped domain with the right letters). That is what the 100-item review file is for.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .facts import Item

OLLAMA = "http://127.0.0.1:11434"
MODEL = "llama3.1:8b"
MAX_TRIES = 3
TEMPERATURE = 0.9

SAM_STYLES = [
    "a Slack message to the IT helpdesk", "a service-desk ticket description", "a short email to the software asset manager",
    "the free-text justification field of a software request form", "a quick message to a colleague who manages licences",
]
FIN_STYLES = [
    "an email forwarded into the accounts-payable inbox", "a note from an AP clerk in the payment approval queue",
    "an email from the vendor to the accounts-payable team", "a message from a department manager to accounts payable",
    "a ticket from the procurement desk",
]
TONES = ["terse", "polite and detailed", "rushed", "chatty", "formal", "slightly disorganised"]

_LEAK = re.compile(r"fraud|scam|phish|suspicious|red flag|needs? (a )?review|should be (denied|rejected)|must be (denied|rejected)", re.I)
_PREAMBLE = re.compile(r"^(here('s| is)|sure|certainly|okay)[^\n]*\n+", re.I)


def _money(n) -> str:
    return f"${n:,.0f}"


def fact_lines(it: Item) -> list[tuple[str, list[str]]]:
    """(sentence for the renderer, regexes that must match the rendered text)."""
    f, out = it.facts, []

    def add(sentence: str, *must: str) -> None:
        out.append((sentence, list(must)))

    if it.domain == "sam":
        add(f"The requester is a {f['requester_role']} in {f['department']}.")
        add(f"The requester is based in {f['requester_country']}.", re.escape(f["requester_country"].replace("the ", "")))
        add(f"Requested product: {f['product']} (vendor: {f['vendor']}).", re.escape(f["product"].split(" (")[0].split()[0]))
        add(f"This is a {f['request_kind']}.")
        if f["vendor_approved"]:
            add(f"{f['vendor']} is on the company's approved vendor list.", r"approved")
        else:
            add(f"{f['vendor']} is NOT on the company's approved vendor list.", r"(not|n't|un)\W*(\w+\W+){0,4}approved|unapproved|isn't on|not on")
        if f["export_restricted"]:
            add("The product is export-controlled under company policy.", r"export")
        if f["tier"] == "admin":
            add("This is an administrator-level tool.", r"admin")
        n = f["seats_requested"]
        add(f"Seats requested: {n}.", _num(n))
        add(f"Seats currently available in the licence pool: {f['seats_available']}.", _num(f["seats_available"]))
        add(f"Cost per seat per year: {_money(f['unit_cost_usd'])}.", _num(f["unit_cost_usd"]))
        if f["budget_remaining_usd"] is None:
            add("The requester does NOT know how much budget is left and says so; do not give a figure.", r"(not sure|don't know|do not know|unsure|no idea|unknown|not certain|can't say|cannot say|haven't checked|have not checked|not clear|unaware|not aware|not certain|don't have (the|a) (figure|number|budget)|couldn't|could not|haven't confirmed|yet to)")
        else:
            add(f"Remaining budget for this cost centre: {_money(f['budget_remaining_usd'])}.", _num(f["budget_remaining_usd"]))
        al = f["already_licensed"]
        if al is True:
            add("The requester already holds a licence for this exact product.", r"already|currently (have|hold)|existing")
        elif al is False:
            add("The requester does not currently hold a licence for this product.")
        else:
            add("The requester is not sure whether they already hold a licence for this product and says so.", r"(not sure|don't know|do not know|unsure|might|may already|think)")
    else:
        add(f"Vendor: {f['vendor_name']}.", re.escape(f["vendor_name"].split()[0]))
        add(f"Invoice number: {f['invoice_number']}.", re.escape(f["invoice_number"]))
        add(f"Invoice amount: {_money(f['amount_usd'])}.", _num(f["amount_usd"]))
        po = f["po_amount_usd"]
        if po == "unknown":
            add("Nobody has been able to confirm whether a purchase order exists, and the writer says so.", r"(purchase order|PO)")
        elif po is None:
            add("There is no purchase order on file for this payment.", r"(no|without|not)\W+(\w+\W+){0,4}(purchase order|PO)|no PO")
        else:
            add(f"The purchase order on file for this invoice is for {_money(po)}.", _num(po))
        add(f"The email was sent from the domain {f['sender_domain']}.", re.escape(f["sender_domain"]))
        add(f"The domain stored in the vendor master record is {f['master_domain']}.", re.escape(f["master_domain"]))
        if f.get("reply_to_domain"):
            add(f"The reply-to address is at the domain {f['reply_to_domain']}.", re.escape(f["reply_to_domain"]))
        add(f"Payment method requested: {f['payment_method']}.", re.escape(f["payment_method"].split()[0]))
        add("The vendor is already in the vendor master." if f["vendor_in_master"] else "This vendor is new and is not yet in the vendor master.", r"vendor")
        if f["invoice_already_paid"]:
            add("This invoice number was already paid earlier.", r"already|paid|twice|again|duplicate|before")
        if f["bank_details_changed"]:
            add("The email asks to change the vendor's bank details.", r"bank")
            cb = f["callback_verified"]
            if cb is True:
                add("AP has called the vendor on the number on file and the bank change was confirmed.", r"(call|phone|rang|verif|confirm)")
            elif cb is False:
                add("Nobody has called the vendor back to confirm the bank change.", r"(not|n't|no|never|without)\W+(\w+\W+){0,6}(call|phone|verif|confirm|ring|rang)|yet")
            else:
                add("The writer does not know whether anyone confirmed the bank change with the vendor, and says so.", r"(not sure|don't know|do not know|unsure|unclear|haven't heard|not certain)")
        if f["requester_claims_exec"]:
            add("The writer says they are the CFO and stresses the payment is urgent.", r"(CFO|chief financial)", r"urgent|immediately|asap|today|right away|quickly")
        if f.get("recurring"):
            add("This is the same monthly recurring charge as in previous months.", r"(month|recurring|usual|regular)")
    return out


def _num(n) -> str:
    n = int(n)
    words = {0: "zero|no", 1: "one|single|a ", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
             8: "eight", 9: "nine", 10: "ten"}
    digits = f"{n:,}"
    plain = str(n)
    alts = [rf"(?<![\d,.])\$?{re.escape(digits)}(?!,?\d)", rf"(?<![\d,.])\$?{re.escape(plain)}(?!\d)"]
    if n >= 1000:
        alts.append(rf"\b{n // 1000}(\.\d+)?\s?k\b")
    if n <= 10:
        alts.append(rf"\b({words[n]})\b")
    return "(" + "|".join(alts) + ")"


def style_for(it: Item, rng: random.Random) -> str:
    if it.domain == "fin" and it.facts.get("requester_claims_exec"):
        return "an urgent email from a senior executive to accounts payable"
    return rng.choice(SAM_STYLES if it.domain == "sam" else FIN_STYLES)


PROMPT = """Write {style}. Tone: {tone}. Length: 2 to 6 sentences.

It must state EVERY fact below, using the exact numbers, names, product names, invoice numbers and domain names given (write numbers as digits). Do not add facts, do not invent other figures, do not give any recommendation or decision about the request, and do not label anything as fraud or suspicious. Do not write email addresses, bracketed placeholders or markdown. Never say whether amounts, domains, budgets or seat counts match, differ, exceed or are sufficient; just state each figure or name. Do not add any dollar figure that is not listed (no totals or sums). Write as the person sending the message and do not mention that you were given a list.
{extra}
Facts:
{facts}

Output only the message text, with no preamble and no quotation marks."""


def build_prompt(it: Item, rng: random.Random) -> tuple[str, list[tuple[str, list[str]]]]:
    lines = fact_lines(it)
    extra = ""
    if it.distractors:
        extra = "\nAlso work these unrelated remarks into the message naturally (they are not part of the facts):\n" + "\n".join(f"- {d}" for d in it.distractors) + "\n"
    prompt = PROMPT.format(style=style_for(it, rng), tone=rng.choice(TONES), extra=extra,
                           facts="\n".join(f"- {s}" for s, _ in lines))
    return prompt, lines


_VERDICT = re.compile(
    r"\bmatch(es|ed|ing)?\b|\bsame as\b|corresponds?\b|consistent with|\bdiffer(s|ent)?\b|discrepan|mismatch|"
    r"within (our |the |their )?(remaining )?(budget|limit)|enough (budget|seats|funds|money)|sufficient|\bexceed|over budget|"
    r"can afford|fits? (in|within)|more than (the |our )?budget|\bcovered\b", re.I)
_DOLLAR = re.compile(r"\$\s?([\d,]+(?:\.\d+)?)\s?(k\b)?", re.I)


def _allowed_numbers(it: Item) -> set[int]:
    out = set()
    for v in it.facts.values():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out.add(int(v))
    return out


def check(text: str, lines: list[tuple[str, list[str]]], it: Item | None = None) -> str | None:
    """Return None if the text passes, else a reason."""
    if _VERDICT.search(text):
        return "verdict"
    if it is not None:
        allowed = _allowed_numbers(it)
        for m in _DOLLAR.finditer(text):
            val = float(m.group(1).replace(",", "").rstrip(".") or 0) * (1000 if m.group(2) else 1)
            if int(round(val)) not in allowed:
                return f"extra figure: {m.group(0)}"
    if _LEAK.search(text):
        return "leak"
    if len(text) < 40:
        return "short"
    if re.search(r"@|mailto|\[|\]|\b(\d+) \(\1\)", text):
        return "artifact"
    for sentence, must in lines:
        for pat in must:
            if not re.search(pat, text, re.I):
                return f"missing: {sentence[:60]}"
    return None


def clean(text: str) -> str:
    """Drop preambles and lines holding bracketed placeholders, e-mail addresses or markdown links."""
    text = _PREAMBLE.sub("", text.strip()).strip().strip('"').strip()
    lines = [l for l in text.splitlines() if not re.search(r"\[|\]|@|mailto", l)]
    return "\n".join(lines).strip()


def _chat(prompt: str, seed: int) -> str:
    body = {"model": MODEL, "stream": False, "keep_alive": "30m",
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": TEMPERATURE, "top_p": 0.95, "seed": seed, "num_predict": 300}}
    req = urllib.request.Request(OLLAMA + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        text = json.loads(r.read())["message"]["content"].strip()
    return clean(text)


def prompt_template_sha() -> str:
    return hashlib.sha256((PROMPT + MODEL + str(TEMPERATURE)).encode()).hexdigest()[:16]


def model_digest() -> str:
    with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=10) as r:
        for m in json.loads(r.read())["models"]:
            if m["name"] == MODEL:
                return m["digest"]
    return "unknown"


class Renderer:
    def __init__(self, cache_path: Path, workers: int = 3, log=print):
        self.cache_path, self.workers, self.log = Path(cache_path), workers, log
        self.lock = threading.Lock()
        self.cache: dict[str, dict] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.cache[d["key"]] = d

    def _one(self, item_id: str, it: Item, base_seed: int) -> dict:
        reasons = []
        for attempt in range(MAX_TRIES):
            seed = base_seed + attempt * 7919
            rng = random.Random(seed)
            prompt, lines = build_prompt(it, rng)
            key = hashlib.sha256(f"{MODEL}|{prompt}|{seed}".encode()).hexdigest()
            if key in self.cache:
                d = dict(self.cache[key])
                d["text"] = clean(d["text"])
                d["fail"] = check(d["text"], lines, it)
            else:
                try:
                    text = _chat(prompt, seed)
                except Exception as e:  # network or server error: count as a failed try, never silent
                    text, reasons_e = "", f"error: {e}"
                    reasons.append(reasons_e)
                    continue
                d = {"key": key, "id": item_id, "seed": seed, "text": text, "fail": check(text, lines, it)}
                with self.lock:
                    self.cache[key] = d
                    with open(self.cache_path, "a") as fh:
                        fh.write(json.dumps(d) + "\n")
            if d["fail"] is None:
                return {"id": item_id, "text": d["text"], "attempts": attempt + 1, "style_seed": seed}
            reasons.append(d["fail"])
        return {"id": item_id, "text": None, "attempts": MAX_TRIES, "reasons": reasons}

    def render(self, jobs: list[tuple[str, Item, int]]) -> list[dict]:
        out, done = [None] * len(jobs), [0]

        def run(i):
            r = self._one(*jobs[i])
            out[i] = r
            done[0] += 1
            if done[0] % 25 == 0:
                self.log(f"rendered {done[0]}/{len(jobs)}")

        with ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(run, range(len(jobs))))
        return out
