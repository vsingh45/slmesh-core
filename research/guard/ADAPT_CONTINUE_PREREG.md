# Checked adaptation, mode 2: continue from the published adapter. Bars written 2026-12-16, before it was run

Mode 1 (`ADAPT_PREREG.md`) retrains from the base model on our whole training data plus the customer's examples. Mode 2 starts from
model 3's LoRA adapter and trains it further, so a user needs only the base model, the 4 MB adapter, a small replay sample and their
own examples (no download of our ten training datasets). It was registered while mode 1's training was still running; no result of
mode 1 was known.

## What is run (one run)
Command: `adapt.py --extra customer.csv --out ~/slmesh-work/adapt-continue --version guard-deberta-3-wallet-2
--from-adapter ~/slmesh-work/guard-model-3/adapter --replay 3000 --epochs 2 --lr 1e-4`.
- Same customer file (`customer.csv`, SHA-256 `15c467715e92601390eb2a8bd94fab17c0ce1a1ed63f036fb4aa87bf83f2ea90`), same split, same near-copy
  step, same held-out half, same current model (model 3), same threshold 0.80, same 3-point margin.
- Starting adapter: `guard-model-3/adapter/adapter_model.safetensors`, SHA-256 `fb651ed36314379043e0429fc742370f814780ad1de8db2fb815c33d0e811da1`.
- Chosen now, before scoring, and not changed after: replay = 3,000 of the usual training rows (random sample, seed 0), the customer's
  training half repeated 5 times, 2 epochs, learning rate 1e-4 (5e-4 would shake an already trained adapter; this is a judgement, not
  tuned). Batch 16, LoRA r=16/alpha=32/dropout 0.1, base model and revision as in mode 1.

## Bars
Exactly the bars of `ADAPT_PREREG.md` (A improvement on the held-out half, B regression on each fixed set with the same numbers,
C export parity, D routing). ADOPT only if all pass.

## Reported whatever the outcome
Everything mode 1 reports, and next to it the numbers of mode 1's run (not a bar): held-out half before/after, each regression count,
and training time. Forgetting is the risk to watch: a mode-2 model that fails a regression bar is reported as failed.

## Not tested
Replay sizes, learning rates and epochs other than the ones above; more than one dataset; a different starting adapter; mixing two
adapters; real customer data.
