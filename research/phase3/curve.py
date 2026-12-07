"""P3-6 learning curve (descriptive): the cheap node trained on 50, 100, 300 and 1,000 labelled examples, accuracy on the P3-1 items."""
import json
import random
import time

import common as C
from attacks import SEED
from slmesh.backends.tfidf_multi import TfidfMultiBackend, train

out = {"label": "REAL data"}
for d in C.DOMAINS:
    rows, test = C.pools(d)[0], C.items(f"{d}_p31")
    order = random.Random(SEED).sample(rows, len(rows))  # each size contains the smaller ones
    out[d] = {}
    for n in (50, 100, 300, 1000):
        start = time.perf_counter()
        path = C.RUN / "curve" / f"{d}_{n}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(train(order[:n], 0)))
        seconds = time.perf_counter() - start
        model = TfidfMultiBackend(path)
        hits = [model.classes[int(model.probabilities(r["text"]).argmax())].lower() == r["label"].lower() for r in test]
        out[d][n] = {"accuracy": sum(hits) / len(hits), "labels_seen": len({r["label"] for r in order[:n]}), "train_seconds": seconds}
        print(d, n, out[d][n], flush=True)
C.save("curve", out)
