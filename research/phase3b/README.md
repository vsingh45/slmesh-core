# After Phase 3: a better "when to ask" signal? (EXPLORATORY, 2026-12-10)

Not part of the registered study. 300 development rows per domain, saved Phase 3 answers, 10-fold cross-validation; no test item read, no model called.
Script: `explore_gate.py`; numbers: `explore_gate.json`.

- **Cheap, then the 7B/8B model:** no signal helped. Learned gates (confidence, text length, predicted label) almost never asked; using agreement with the tuned
  0.6B cost more than it gained. A perfect gate would gain +0.030 to +0.068 reward, so there is something to find, but these features do not find it.
- **Cheap, then the tuned 0.6B (cheaper second model):** one hint. In finance the plain confidence threshold took accuracy from 0.883 to 0.907
  (reward +0.016, 95% interval -0.010 to +0.043). The interval includes zero and it is one of many comparisons, so it is not a finding.
  In security and SAM nothing clearly helped.

To claim anything, the finance idea would need a new registration and new test data.
