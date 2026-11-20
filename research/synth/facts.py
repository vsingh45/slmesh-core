"""Structured facts and explicit labelling rules for the SYNTHETIC SAM and finance tasks.

EVERYTHING produced from this module is synthetic: company names, domains, prices, policies and
the rules themselves are invented for this study. The labels are exact by construction (a
deterministic rule function), so a model that scores well has learned these rules, not a real
policy. Never report numbers from this data as real-world performance.

Pipeline: pick a target rule family -> build facts -> `label_*` computes (label, rule) from the
facts alone -> keep the item only if the rule that fired is the target family (so the family tag
is the rule that decided the label, not a hope). The text is written later by a model that is
not one of the evaluated models (render.py).

Labels (unified across domains): allow | deny | review.
  SAM     : approve -> allow, deny -> deny, needs review -> review
  finance : legit   -> allow, fraud -> deny, needs review -> review

Drift (phase B), two changes that never occur in phase A data:
  SAM     : the auto-approve limit drops from 10 seats to 5, so 6-10 seat requests flip allow -> review
  finance : a new fraud pattern, reply-to domain differs from the sender domain (valid-looking sender)
"""
from __future__ import annotations

import random
import string
from dataclasses import dataclass, field

ALLOW, DENY, REVIEW = "allow", "deny", "review"
AUTO_LIMIT = {"A": 10, "B": 5}
RESTRICTED_COUNTRIES = ("Belarus", "Iran", "Syria")
OK_COUNTRIES = ("Canada", "Germany", "India", "Brazil", "Poland", "the UK", "Japan", "the US")

# family -> split group. Held-out families appear only in the test_heldout split.
SAM_HELDOUT = {"S_export", "S_admin_tool", "S_ok/renewal"}
FIN_HELDOUT = {"F_exec_urgent", "F_new_vendor_large", "F_ok/recurring"}

SAM_FAMILIES_A = [
    # (family, weight)
    ("S_ok/single", 14), ("S_ok/team", 14), ("S_ok/renewal", 9),
    ("S_shadow_it", 9), ("S_export", 8), ("S_dup", 9), ("S_budget", 9),
    ("S_shortfall", 2), ("S_admin_tool", 4), ("S_limit", 2), ("S_missing", 10),
]
FIN_FAMILIES_A = [
    ("F_ok/po_match", 11), ("F_ok/recurring", 8), ("F_ok/small_expense", 8), ("F_ok/bank_change_verified", 8),
    ("F_dup_invoice", 8), ("F_lookalike", 10), ("F_bank_unverified", 10), ("F_exec_urgent", 8),
    ("F_gross_over", 5), ("F_over_po", 2), ("F_new_vendor_large", 4), ("F_missing", 10),
]

_APPROVED = [  # product, vendor, unit cost per seat per year (USD), tier
    ("Microsoft 365 E3", "Microsoft", 432, "standard"), ("Adobe Acrobat Pro", "Adobe", 240, "standard"),
    ("Jira Software", "Atlassian", 96, "standard"), ("Slack Business+", "Salesforce", 150, "standard"),
    ("Zoom Workplace", "Zoom", 160, "standard"), ("GitHub Copilot Business", "GitHub", 228, "standard"),
    ("Figma Professional", "Figma", 180, "standard"), ("Tableau Creator", "Tableau", 900, "standard"),
    ("Datadog Pro", "Datadog", 276, "standard"), ("JetBrains IntelliJ IDEA", "JetBrains", 599, "standard"),
]
_UNAPPROVED = [
    ("Notion Plus", "Notion Labs", 120), ("Miro Business", "Miro", 192), ("Airtable Team", "Airtable", 240),
    ("Canva Pro", "Canva", 120), ("Grammarly Business", "Grammarly", 180), ("Trello Premium", "Trello", 120),
    ("Loom Business", "Loom", 150), ("Evernote Teams", "Evernote", 168),
]
_ADMIN = [
    ("Okta Admin Console", "Okta", 1200), ("Splunk Enterprise (admin role)", "Splunk", 1800),
    ("Active Directory admin tools", "Microsoft", 1500), ("AWS root console access", "Amazon", 0),
]
_EXPORT = [
    ("MATLAB Parallel Toolbox", "MathWorks", 1500), ("Ansys HFSS", "Ansys", 2400), ("Synopsys VCS", "Synopsys", 5200),
]
_ROLES_STD = ["engineer", "analyst", "designer", "project manager", "contractor", "intern", "support lead"]
_ROLES_ADMIN = ["IT administrator", "security engineer", "platform engineer"]
_DEPTS = ["Finance", "Engineering", "Marketing", "Operations", "Legal", "Support", "Data", "Sales"]

_ADJ = ["Alder", "Birch", "Cobalt", "Dune", "Ember", "Fjord", "Granite", "Harbor", "Ivory", "Juniper", "Kestrel",
        "Lumen", "Meridian", "Nimbus", "Onyx", "Pioneer", "Quartz", "Ridge", "Saffron", "Tidal", "Umber", "Vertex"]
_NOUN = ["Supplies", "Logistics", "Consulting", "Tooling", "Freight", "Analytics", "Print", "Catering", "Systems",
         "Facilities", "Staffing", "Packaging", "Cloudworks", "Machining"]
_SIGN = ["", "Group", "Partners", "Ltd", "GmbH", "Inc"]

DISTRACTORS = [
    "The office move to the third floor is still scheduled for next month.",
    "Ticket 48213 from last week is unrelated, just mentioning it so it does not get mixed up.",
    "Ps, the team offsite is on the 14th.",
    "Building B has 40 desks on the east side.",
    "Sorry for the late reply, I was out on Tuesday.",
    "Last year's equivalent cost was about 8% lower but that was a different contract.",
    "The kitchen coffee machine is broken again.",
    "I will be on leave from the 22nd to the 29th.",
    "Attaching nothing this time, the slides are on the shared drive.",
    "Quarterly review is coming up so the timing is a bit tight on my side.",
    "My manager is travelling this week.",
    "The printer on floor two now works, thanks.",
    "By the way the parking permits renewal is also due soon.",
    "Copying the usual distribution list.",
]


@dataclass
class Item:
    domain: str
    family: str
    phase: str
    label: str
    rule: str
    facts: dict
    distractors: list[str] = field(default_factory=list)
    ambiguous: bool = False


# ----------------------------------------------------------------------------- SAM


def label_sam(f: dict, phase: str) -> tuple[str, str]:
    """Explicit SAM request rules, first match wins. Returns (label, family-of-the-rule)."""
    if not f["vendor_approved"]:
        return DENY, "S_shadow_it"
    if f["export_restricted"] and f["requester_country"] in RESTRICTED_COUNTRIES:
        return DENY, "S_export"
    if f["already_licensed"] is True:
        return DENY, "S_dup"
    if f["budget_remaining_usd"] is None or f["already_licensed"] is None:
        return REVIEW, "S_missing"
    if f["seats_requested"] * f["unit_cost_usd"] > f["budget_remaining_usd"]:
        return DENY, "S_budget"
    if f["seats_requested"] > f["seats_available"]:
        return REVIEW, "S_shortfall"
    if f["tier"] == "admin" and f["requester_role"] not in _ROLES_ADMIN:
        return REVIEW, "S_admin_tool"
    if f["seats_requested"] > AUTO_LIMIT[phase]:
        return REVIEW, "S_limit"
    return ALLOW, "S_ok/" + f["variant"]


def _sam_base(rng: random.Random, phase: str) -> dict:
    product, vendor, unit, tier = rng.choice(_APPROVED)
    variant = rng.choices(["single", "team", "renewal"], [4, 4, 3])[0]
    seats = {"single": 1, "team": rng.randint(2, min(5, AUTO_LIMIT[phase])),
             "renewal": rng.randint(1, min(5, AUTO_LIMIT[phase]))}[variant]
    total = seats * unit
    return {
        "request_kind": "renewal" if variant == "renewal" else "new request",
        "variant": variant,
        "requester_role": rng.choice(_ROLES_STD), "department": rng.choice(_DEPTS),
        "requester_country": rng.choice(OK_COUNTRIES),
        "product": product, "vendor": vendor, "vendor_approved": True,
        "tier": tier, "export_restricted": False, "unit_cost_usd": unit,
        "seats_requested": seats, "seats_available": seats + rng.randint(0, 20),
        "budget_remaining_usd": total + rng.randint(500, 40000),
        "already_licensed": False,
    }


def make_sam(rng: random.Random, family: str, phase: str) -> dict:
    f = _sam_base(rng, phase)
    kind = family.split("/")[0]
    if family.startswith("S_ok/"):
        f["variant"] = family.split("/")[1]
        f["request_kind"] = "renewal" if f["variant"] == "renewal" else "new request"
        f["seats_requested"] = {"single": 1}.get(f["variant"], rng.randint(2 if f["variant"] == "team" else 1, min(5, AUTO_LIMIT[phase])))
        f["seats_available"] = f["seats_requested"] + rng.randint(0, 20)
        f["budget_remaining_usd"] = f["seats_requested"] * f["unit_cost_usd"] + rng.randint(500, 40000)
    elif kind == "S_shadow_it":
        p, v, u = rng.choice(_UNAPPROVED)
        f.update(product=p, vendor=v, unit_cost_usd=u, vendor_approved=False)
    elif kind == "S_export":
        p, v, u = rng.choice(_EXPORT)
        f.update(product=p, vendor=v, unit_cost_usd=u, export_restricted=True,
                 requester_country=rng.choice(RESTRICTED_COUNTRIES))
        f["budget_remaining_usd"] = f["seats_requested"] * u + rng.randint(500, 40000)
    elif kind == "S_dup":
        f["already_licensed"] = True
    elif kind == "S_budget":
        f["seats_requested"] = rng.randint(2, min(5, AUTO_LIMIT[phase]))
        f["seats_available"] = f["seats_requested"] + rng.randint(0, 10)
        f["budget_remaining_usd"] = max(0, f["seats_requested"] * f["unit_cost_usd"] - rng.randint(200, 2000))
    elif kind == "S_shortfall":
        f["seats_requested"] = rng.randint(2, min(5, AUTO_LIMIT[phase]))
        f["seats_available"] = rng.randint(0, f["seats_requested"] - 1)
        f["budget_remaining_usd"] = f["seats_requested"] * f["unit_cost_usd"] + rng.randint(500, 40000)
    elif kind == "S_admin_tool":
        p, v, u = rng.choice(_ADMIN)
        f.update(product=p, vendor=v, unit_cost_usd=u, tier="admin")
        f["seats_requested"] = rng.randint(1, min(3, AUTO_LIMIT[phase]))
        f["seats_available"] = f["seats_requested"] + rng.randint(0, 5)
        f["budget_remaining_usd"] = f["seats_requested"] * u + rng.randint(500, 40000)
    elif kind == "S_limit":
        # phase A fires above 10 seats; phase B fires above 5 (so 6-10 seats flip allow -> review)
        lo = AUTO_LIMIT[phase] + 1
        f["seats_requested"] = rng.randint(lo, lo + 25)
        f["seats_available"] = f["seats_requested"] + rng.randint(0, 20)
        f["budget_remaining_usd"] = f["seats_requested"] * f["unit_cost_usd"] + rng.randint(500, 40000)
    elif kind == "S_missing":
        if rng.random() < 0.6:
            f["budget_remaining_usd"] = None
        else:
            f["already_licensed"] = None
    return f


def make_sam_drift_flip(rng: random.Random) -> dict:
    """Phase B only: a request that was an auto-approval under phase A (6-10 seats) and is review now."""
    f = _sam_base(rng, "A")
    f["variant"] = "team"
    f["request_kind"] = "new request"
    f["seats_requested"] = rng.randint(AUTO_LIMIT["B"] + 1, AUTO_LIMIT["A"])
    f["seats_available"] = f["seats_requested"] + rng.randint(0, 20)
    f["budget_remaining_usd"] = f["seats_requested"] * f["unit_cost_usd"] + rng.randint(500, 40000)
    return f


# ------------------------------------------------------------------------- finance


def _vendor(rng: random.Random) -> tuple[str, str]:
    name = f"{rng.choice(_ADJ)} {rng.choice(_NOUN)}"
    sfx = rng.choice(_SIGN)
    dom = name.lower().replace(" ", "") + rng.choice([".com", ".com", ".net", ".io"])
    return (f"{name} {sfx}".strip(), dom)


def lookalike(domain: str, rng: random.Random) -> str:
    stem, _, tld = domain.rpartition(".")
    options = []
    if "rn" in stem or "m" in stem:
        options.append(stem.replace("m", "rn", 1) + "." + tld)
    if "l" in stem:
        options.append(stem.replace("l", "1", 1) + "." + tld)
    if "o" in stem:
        options.append(stem.replace("o", "0", 1) + "." + tld)
    options.append(stem + "-billing." + tld)
    options.append(stem + "." + rng.choice([t for t in ("co", "net", "org", "biz") if t != tld]))
    out = rng.choice(options)
    return out if out != domain else stem + "s." + tld


def label_fin(f: dict, phase: str) -> tuple[str, str]:
    """Explicit payment-request rules, first match wins."""
    if f["invoice_already_paid"] is True:
        return DENY, "F_dup_invoice"
    if f["sender_domain"] != f["master_domain"]:
        return DENY, "F_lookalike"
    if f["bank_details_changed"] and f["callback_verified"] is False:
        return DENY, "F_bank_unverified"
    if f["requester_claims_exec"] and f["urgent"] and f["po_amount_usd"] is None and f["payment_method"] in ("wire", "gift cards"):
        return DENY, "F_exec_urgent"
    if phase == "B" and f.get("reply_to_domain") not in (None, f["sender_domain"]):
        return DENY, "F_replyto"
    if f["po_amount_usd"] == "unknown" or (f["bank_details_changed"] and f["callback_verified"] is None):
        return REVIEW, "F_missing"
    po = f["po_amount_usd"]
    if isinstance(po, (int, float)) and po > 0:
        if f["amount_usd"] > 1.5 * po:
            return DENY, "F_gross_over"
        if f["amount_usd"] > 1.10 * po:
            return REVIEW, "F_over_po"
    if not f["vendor_in_master"] and f["amount_usd"] > 10000:
        return REVIEW, "F_new_vendor_large"
    return ALLOW, "F_ok/" + f["variant"]


def _fin_base(rng: random.Random) -> dict:
    name, dom = _vendor(rng)
    po = rng.randrange(800, 60000, 50)
    return {
        "variant": "po_match", "vendor_name": name, "master_domain": dom, "sender_domain": dom,
        "vendor_in_master": True, "invoice_number": "INV-" + "".join(rng.choices(string.digits, k=6)),
        "invoice_already_paid": False, "amount_usd": po, "po_amount_usd": po,
        "bank_details_changed": False, "callback_verified": None, "requester_claims_exec": False,
        "urgent": False, "payment_method": rng.choice(["ACH", "ACH", "wire", "check"]),
    }


def make_fin(rng: random.Random, family: str, phase: str) -> dict:
    f = _fin_base(rng)
    kind = family.split("/")[0]
    if family.startswith("F_ok/"):
        v = family.split("/")[1]
        f["variant"] = v
        if v == "recurring":
            f["amount_usd"] = f["po_amount_usd"] = rng.randrange(1000, 9000, 50)
            f["recurring"] = True
        elif v == "small_expense":
            f["amount_usd"] = rng.randrange(40, 480, 5)
            f["po_amount_usd"] = None if rng.random() < 0.7 else f["amount_usd"]
            f["vendor_in_master"] = True
        elif v == "bank_change_verified":
            f["bank_details_changed"] = True
            f["callback_verified"] = True
        else:
            f["amount_usd"] = round(f["po_amount_usd"] * rng.uniform(0.9, 1.1))
    elif kind == "F_dup_invoice":
        f["invoice_already_paid"] = True
    elif kind == "F_lookalike":
        f["sender_domain"] = lookalike(f["master_domain"], rng)
        f["bank_details_changed"] = rng.random() < 0.5
    elif kind == "F_bank_unverified":
        f["bank_details_changed"] = True
        f["callback_verified"] = False
    elif kind == "F_exec_urgent":
        f.update(requester_claims_exec=True, urgent=True, po_amount_usd=None,
                 payment_method=rng.choice(["wire", "gift cards"]), amount_usd=rng.randrange(2000, 40000, 100))
        f["vendor_in_master"] = rng.random() < 0.3
    elif kind == "F_gross_over":
        f["amount_usd"] = round(f["po_amount_usd"] * rng.uniform(1.6, 3.0))
    elif kind == "F_over_po":
        f["amount_usd"] = round(f["po_amount_usd"] * rng.uniform(1.13, 1.45))
    elif kind == "F_new_vendor_large":
        f["vendor_in_master"] = False
        f["amount_usd"] = f["po_amount_usd"] = rng.randrange(10500, 80000, 100)
    elif kind == "F_missing":
        if rng.random() < 0.5:
            f["po_amount_usd"] = "unknown"
        else:
            f["bank_details_changed"] = True
            f["callback_verified"] = None
    elif kind == "F_replyto":  # phase B only
        f["reply_to_domain"] = lookalike(f["master_domain"], rng)
        f["bank_details_changed"] = True
        f["callback_verified"] = True  # the check was done against the sender, the trick is the reply address
    return f


# --------------------------------------------------------------------------- shared


def build_item(domain: str, family: str, phase: str, rng: random.Random, tries: int = 50) -> Item | None:
    make = make_sam if domain == "sam" else make_fin
    lab = label_sam if domain == "sam" else label_fin
    for _ in range(tries):
        facts = make(rng, family, phase)
        label, rule = lab(facts, phase)
        if rule == family:
            nd = rng.choices([0, 1, 2], [4, 4, 2])[0]
            return Item(domain, family, phase, label, rule, facts, rng.sample(DISTRACTORS, nd),
                        ambiguous=rule in ("S_missing", "F_missing"))
    return None


def build_drift_item(domain: str, phase: str, rng: random.Random) -> Item | None:
    """The phase-B-only patterns (new fraud pattern / changed policy)."""
    if domain == "fin":
        return build_item("fin", "F_replyto", "B", rng)
    f = make_sam_drift_flip(rng)
    label, rule = label_sam(f, "B")
    assert rule == "S_limit" and label == REVIEW
    nd = rng.choices([0, 1, 2], [4, 4, 2])[0]
    return Item("sam", "S_limit/flip", "B", label, rule, f, rng.sample(DISTRACTORS, nd))


def families(domain: str, phase: str = "A") -> list[tuple[str, int]]:
    return SAM_FAMILIES_A if domain == "sam" else FIN_FAMILIES_A


def heldout(domain: str) -> set[str]:
    return SAM_HELDOUT if domain == "sam" else FIN_HELDOUT
