"""Phase 3 baselines on answers collected once per item and node. Nothing here asks a language model.

- each single node (always that node), the oracle (the cheapest node that is right, else the cheapest node) and
- RouteLLM's BERT router (Ong et al.; checkpoint routellm/bert_gpt4_augmented), run locally. The score is computed as in their
  routellm/routers/routers.py (BERTRouter, Apache-2.0): 1 minus the probability of the last two of three classes. It was trained to
  choose between large chat models, so its use on our pairs is a transfer; its threshold is chosen on dev like every other threshold.
  Their other local router needs 16 GB; `mf` and `sw_ranking` send each request to a paid embedding API and are not run.

Reward of an item = correct - weight * cost / (summed cost of the nodes compared), as in slmesh.autorun.task."""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROUTER = Path.home() / "slmesh-models/routellm-bert"


def reward(correct, cost, total_cost: float, weight: float = 0.3) -> np.ndarray:
    return np.asarray(correct, float) - weight * np.asarray(cost, float) / total_cost


def single(correct: dict, price: dict, node: str, weight: float = 0.3) -> np.ndarray:
    n = len(correct[node])
    return reward(correct[node], [price[node]] * n, sum(price.values()), weight)


def oracle(correct: dict, price: dict, weight: float = 0.3) -> np.ndarray:
    nodes = sorted(price, key=price.get)
    rows = []
    for i in range(len(correct[nodes[0]])):
        pick = next((m for m in nodes if correct[m][i]), nodes[0])
        rows.append((correct[pick][i], price[pick]))
    return reward([r[0] for r in rows], [r[1] for r in rows], sum(price.values()), weight)


def routed(score, threshold: float, correct: dict, price: dict, weak: str, strong: str, weight: float = 0.3) -> np.ndarray:
    """A router that only reads the request: score >= threshold goes to the strong node. Only the chosen node's cost is paid."""
    up = np.asarray(score) >= threshold
    right = np.where(up, correct[strong], correct[weak])
    return reward(right, np.where(up, price[strong], price[weak]), price[weak] + price[strong], weight)


def best_threshold(score, correct, price, weak, strong, weight: float = 0.3) -> float:
    grid = [float(x) for x in np.quantile(score, np.linspace(0, 1, 41))] + [float(np.max(score)) + 1e-9]
    return max(grid, key=lambda t: (routed(score, t, correct, price, weak, strong, weight).mean(), t))


class RouteLLMBert:
    def __init__(self, path: Path = ROUTER):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=3).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path)

    def score(self, text: str) -> float:
        """How much the request is said to need the strong model, 0 to 1."""
        import torch
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            logits = self.model(**inputs).logits.numpy()[0]
        e = np.exp(logits - logits.max())
        return float(1 - (e / e.sum())[-2:].sum())
