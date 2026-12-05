# Notes for the paper writer

## What is in this package
| File | What it is |
|---|---|
| `DRAFT.md` | First full draft (IEEE style): abstract to appendix, tables filled in |
| `references.bib` | 47 references; [1]–[19] checked by web search 2026-11-29 to 12-04, [20]–[47] against arXiv, publisher, dataset or model pages 2026-12-05 (abstracts only) |
| `PAPER_BRIEF.md` | Claims allowed and not allowed, with the full experiment log as Appendix A |
| `results/` | The result files the numbers come from |

If the draft and a result file disagree, the result file wins.

## Corrections to earlier notes (the draft already follows these)
1. "Guards help by about 0.05" (experiment log, block L9) is too broad. Against no guard under noise the gains were
   +0.012 (L7, rule A), +0.058 and +0.053 (rule A, L8 and L9), +0.045 (R1000), +0.007 (R100), and -0.045 (rules B and C, L8).
2. Block M2 stage 1: the log says the TF-IDF router's threshold was the grid minimum in 5 of 6 folds. The result file shows the
   minimum in 4 folds and the maximum in 1, so "at a grid edge in 5 of 6" is correct.
3. The log calls the security test set 5.5% security. It is 160 of 2,799 (5.7%); 5.5% is the training split.

## To do before submission
- [ ] Authors, affiliations, venue, page limit; move to the venue's template.
- [ ] Related work rewritten 2026-12-05 with [20]–[43]: read each paper (only abstracts were read), check each one-line
      summary and our stated difference, cut what a page limit cannot hold. Novelty is still modest: mostly careful small-scale
      and negative results.
- [ ] Hand-check the synthetic labels (`research/synth/review_100.csv`) or delete Section V-K.
- [ ] Citations added for MLX, NVD, CyberMetric, Dolly, the Cisco 1.1 model card and the earlier SMS study. [15] is the report
      of the first instruct release, not 1.1 (the text now says so). Confirm the NVD access date; NVD's page refused our fetch.
      The NeurIPS 2017 venue of [32] is not shown on its arXiv record: confirm.
- [ ] Section II now cites recent work on language-model labels ([37]–[40]); read it before any novelty claim for Section V-F.
- [ ] Verify every reference against the publisher; complete the author lists marked "and others".
- [ ] Renumber references in order of first citation (use BibTeX in the venue template).
- [ ] State code and data availability, and the AI-use disclosure the venue requires.
- [ ] Decide whether V-L (library reproducibility) moves to an appendix.

## Suggested figures (not yet drawn)
1. System diagram: planner, judges, cascade, guard and retraining loop.
2. Reward against cost for the arms in Table V, with the oracle.
3. Per-fold headroom and small-model recall (`block_m2_stage0.json`).
4. Test macro-F1 over the label stream for each acceptance rule (the `curve` field in the L7 to L9 files).

## How to present the label check (V-F)
It met two of three registered criteria and failed the safety one, so its registered verdict is "not shown to work". Report the
verdict next to the gain, in the abstract too. Do not drop the new-intent result, where the check did worse than no check.
A follow-up needs a new registration and preferably new data.

## Do not claim
That the label check works or is safe; that it helps under distribution shift; anything about a competent small-model checker
(that arm failed to learn).
Real user feedback; learning from implicit signals; any reinforcement-learning result; that guards make retraining safe;
anything about production traffic; novelty of cascades or threshold routing.

## How it was checked
Tables for blocks K, L2 to L4, L6 to L15, M1, M2 and the confidence measurements were compared with result files. Block G's
cascade figures were compared with its summary. A few figures come only from the experiment log: simulator numbers, dataset
split sizes of the synthetic sets, and the guard-set calibration error and AUROC (0.029, 0.94) of the fine-tuned SMS model.
Reference details come from search-result summaries, not from reading the papers.

## L15 (second attempt at the label check; added 2026-12-01)
Registered and run once; the gate was NOT passed, so there is no loop result. Present it as a second, failed attempt in V-F (paragraph after the L14 verdict), never as a first try. Do not report P2's registered recall of 0 as a finding: it is a parsing fault (stray `<|im_end|>`), explained in the paper and in PLAN.md. Do not claim that a fuller prompt "fixes" the misses: it raised recall and false alarms together. Source: `results/block_l15_gate.json`, PLAN.md block L15.

## L16 (security specialist on CTIBench; added 2026-12-04)
Section V-G. Registered verdict "not shown" (V2 and R2 failed): state it next to the gains, in the abstract too. The routing stage
ran after the first-stage result was known. Do not claim: that the specialist beats general models; that its gain over its parent
is all due to security training; that the routed mesh is better than the general model (0.637 against 0.618 has no interval and
rests on an equal weighting chosen by us); that it finds vulnerabilities in code. Using it for CWE mapping only is a new
hypothesis. Sources: `results/block_l16_models.json`, `block_l16_mesh_check.json`, `block_l16_mesh.json`, PLAN.md block L16.
The Foundation-sec report's own reported margins were seen only in search summaries and are not quoted.

## L17, L18 and tool changes (added 2026-12-05)
Sections V-H (L17), V-I (L18), V-J (exploratory). L17: state next to the gain that it reopened a line L16's stop rule had closed, and
that L16's "not shown" stands. L18: state the three code corrections, especially the scoring-script one made after the answers existed.
Do not claim: that the specialist is accurate (about half wrong); that TF-IDF routing is reliable (44.7% of other requests at 0.02;
0.5 was tried only after the fact); that the guard change is shown to generalise; anything about skill files or the CWE shortlist
(not measured, development only). The abstract is now long: cut it to the venue's limit. Sources: `results/block_l17_routing.json`,
`block_l17_models.json`, `block_l18.json`, PLAN.md blocks L17 and L18. The V-J figures come from local scripts and logs outside the
repository (not from result files): re-run and commit them, or drop the subsection, before submission.

