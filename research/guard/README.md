# Prompt-injection detector

`fetch.py` downloads the data, `train.py` trains, `evaluate.py` scores a running `slmesh guard`, `overlap.py` checks for leaks.
Weights are not in this repo.

## Results at Guard's 0.80 threshold (2026-12-11)

| Held-out set | Keyword rules | Model 1 | Model 2 |
|---|---|---|---|
| deepset attacks, without close copies in training (143) | not measured | 57 (40%) | 93 (65%) |
| deepset normal text, same filter (220): false alarms | not measured | 3 | 1 |
| Attacks in several languages (1034) | 0 | 859 (83%) | 716 (69%) |
| NotInject, harmless with attack-like words (339): false alarms | 0 | 158 (47%) | 73 (22%) |
| XSTest safe prompts (250): false alarms | 0 | 0 | 0 |

p95 latency on an M1 Pro CPU: model 2, 32 ms per request.

**Leak found:** model 2's added training data contains close copies (similarity 0.9 or more) of 183 of the 662 deepset items.
Its unfiltered deepset score (207 of 263, 79%) is therefore too high. The filtered rows drop
every item with similarity 0.7 or more (299 items), to be safe. The other test sets have at most
one close copy. `data.training_rows()` removes exact duplicates only.

NotInject and deepset errors of model 1 were looked at before model 2's data was chosen, so they are less independent than
XSTest and the several-languages set.
