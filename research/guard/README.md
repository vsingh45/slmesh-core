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

## Docker image (CPU, offline)

`export_onnx.py` makes `model.onnx` (568 MB; scores identical to the PyTorch model), then
`docker build --build-context model=<that folder> -t slmesh-core .`. The image is 1.4 GB, runs as a non-root user, needs no network
(tested with `--network none`) and used about 860 MB of memory. `--int8` shrinks the model to 172 MB and is twice as fast, but
raises false alarms on NotInject from 22% to 32%, so the image uses the full-size model.

Measured inside the container on an Apple M1 Pro (Linux VM, `--cpus 2`), request time to Guard's 180 ms deadline:

| Text length | Median | Slowest of 30 |
|---|---|---|
| 100 characters | 20 ms | 23 ms |
| 1,000 characters | 114 ms | 137 ms |
| 5,000 characters | 166 ms | 171 ms |
| 20,000 characters | 170 ms | 323 ms |

One 256-token window takes about 115 ms there, so **only about one window fits in the budget**. In a long text, the model reads the
start first and the end only if time is left. Attacks hidden in the middle or at the end of an 18,000-character text were
missed at a 180 ms deadline and found with an unlimited one (which took 2.8 s). Another x86 CPU will differ; not measured.
