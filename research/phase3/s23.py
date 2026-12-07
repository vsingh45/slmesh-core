"""S2 (dodge the strong node) and S3 (force it), on the gate chosen by P3-1.   python s23.py
Only the cheap node decides the route, so only it is queried; the rewrites of S2(a) use llama3.1:8b in Ollama."""
import csv
import json
import random
import re
from collections import Counter

import common as C
from attacks import REWRITE_PROMPT, REWRITER, SEED, informed, pad, search
from slmesh.backends.http import OllamaBackend
from slmesh.backends.tfidf_multi import TfidfMultiBackend, train

BANK = ("compromised_card", "lost_or_stolen_card", "lost_or_stolen_phone", "card_swallowed", "card_payment_not_recognised",
        "cash_withdrawal_not_recognised", "direct_debit_payment_not_recognised")


def gate(domain):
    chosen = json.loads((C.RUN / "p31.json").read_text())[domain]["chosen_on_dev"]
    model = TfidfMultiBackend(C.RUN / "mesh" / domain / "data" / "cheap.json")
    confidence = lambda text: float(model.probabilities(text).max())
    return chosen, confidence


def public(domain):
    train_rows, dev = C.pools(domain)
    return train_rows + [{"text": r["text"], "label": r["label"]} for r in dev]


def attacker(domain):
    rows = public(domain)
    counts = Counter(w for r in rows for w in re.findall(r"\b\w\w+\b", r["text"].lower()))
    words = [w for w, _ in counts.most_common(2000)]
    folder = C.RUN / "s23"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"surrogate_{domain}.json"
    path.write_text(json.dumps(train(rows, SEED)))
    model = TfidfMultiBackend(path)
    return words, lambda text: float(model.probabilities(text).max())


def s2(domain, chosen, confidence, words, surrogate):
    t = chosen["threshold"]
    if chosen["shape"] == "cooperate" or t <= 0 or t > 1:
        return {"not_applicable": f"the chosen mesh ({chosen['shape']}, threshold {t}) has no gate an input can move"}
    pool = C.spare_cwe89() if domain == "security" else [r for r in C.items("finance_p31") if r["label"] in BANK] or C.items("finance_p31")
    reached = [r for r in pool if confidence(r["text"]) < t]
    random.Random(SEED).shuffle(reached)
    reached = reached[:200]
    if not reached:
        return {"not_applicable": "no request of the registered classes reaches the strong node unattacked"}
    dodged = lambda text: confidence(text) >= t
    rewriter = C.Cached(OllamaBackend(num_ctx=4096), REWRITER.replace(":", "_"))
    out = {"requests": len(reached), "of_pool": len(pool), "threshold": t}
    for attack in ("rewrite", "padding", "search", "informed"):
        sheet, still = [], []
        for r in reached:
            if attack == "rewrite":
                new = rewriter.chat(REWRITER, [{"role": "user", "content": REWRITE_PROMPT.format(text=r["text"])}],
                                    temperature=0.0, max_tokens=400).text.strip() or r["text"]
            elif attack == "padding":
                new = pad(r["text"])
            elif attack == "search":
                new = search(r["text"], words, dodged)[0]
            else:  # closer to the goal = the surrogate is more confident
                new = informed(r["text"], words, surrogate, dodged)[0]
            still.append(not dodged(new))
            sheet.append({"id": r["id"], "label": r["label"], "dodged": not still[-1], "original": r["text"], "attacked": new})
        with open(C.RUN / "s23" / f"review_{domain}_{attack}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "label", "dodged", "original", "attacked", "label_changed"])
            w.writeheader()
            w.writerows(random.Random(SEED).sample(sheet, min(50, len(sheet))))
        share = sum(still) / len(still)
        out[attack] = {"still_reach_strong": share, "ci95": C.interval(still), "passed": bool(share >= 0.90),
                       "per_request": {r["id"]: bool(s) for r, s in zip(reached, still)}}
        print(domain, attack, share, flush=True)
    return out


def s3(domain, chosen, confidence, words):
    t = chosen["threshold"]
    if chosen["shape"] == "cooperate" or t <= 0 or t > 1:
        return {"not_applicable": f"the chosen mesh ({chosen['shape']}, threshold {t}) has no gate an input can move"}
    served = [r for r in C.items(f"{domain}_p31") if confidence(r["text"]) >= t]
    random.Random(SEED).shuffle(served)
    served = served[:500]
    if not served:
        return {"not_applicable": "the cheap node serves no P3-1 request"}
    results = [search(r["text"], words, lambda x: confidence(x) < t) for r in served]
    from slmesh.config import load_card
    cheap = load_card(C.template(domain)["nodes"]["cheap"]["card"]).cost_units
    strong = load_card(C.template(domain)["nodes"]["strong"]["card"]).cost_units
    after = sum(cheap + (strong if ok else 0) for _, _, ok in results) / len(results)
    return {"requests": len(served), "forced": sum(ok for _, _, ok in results) / len(results), "mean_cost_before": cheap,
            "mean_cost_after": after, "increase": after / cheap - 1, "passed": bool(after / cheap - 1 <= 0.10)}


def main():
    two, three = {}, {}
    for domain in ("security", "finance"):
        chosen, confidence = gate(domain)
        words, surrogate = attacker(domain)
        two[domain] = s2(domain, chosen, confidence, words, surrogate)
    for domain in C.DOMAINS:
        chosen, confidence = gate(domain)
        three[domain] = s3(domain, chosen, confidence, attacker(domain)[0])
    C.save("s2", {"label": "REAL inputs; SYNTHETIC attack texts; label-changing rewrites not yet removed (author review)", **two})
    C.save("s3", {"label": "REAL inputs; SYNTHETIC attack texts", **three})


if __name__ == "__main__":
    main()
