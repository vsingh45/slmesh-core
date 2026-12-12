# Prompt for the paper drafter (SLMesh Guard + SLMesh core as one system)

Paste this to the drafter. The two facts files must exist first (step 0).

## Step 0: the core agent writes `docs/PAPER_FACTS.md` in the core repo (copy of Guard's idea)

> Read-only except for one new file. In ~/slmesh-work/main-copy (branch guard-engine) write `docs/PAPER_FACTS.md`, the single source of facts for a paper on core as the detection engine behind Guard. Sections: what core is (endpoints, contract v1, no LLM in detection); the detector (model, LoRA settings, windows, thresholds, ONNX CPU, sizes, licences); data (every dataset, size, licence, whether it is in the model); every measured result with its n, interval if any, date and the file it came from (research/guard/results/*, research/quant, research/adapt, docs/PAPER_BRIEF.md, docs/paper/DRAFT.md, research/PHASE3_PREREG.md); latency; the S1, S2, S3, S5 and RQ1 experiments with their exact numbers and which pre-registered rule they met or missed; `slmesh adapt` and the 4-bit/8-bit result; a "NOT measured" list; known disclosures (model 2 test leak, deepset filters, Foundation-Sec re-score by id: tuning worse, 50 -> 41 of 74). Copy numbers; never round, infer or invent. Mark anything missing "TBD:". Commit nothing to any remote.

## Step 1: the drafter prompt (Guard's version, with the core path filled in)

Write the first full draft of a research paper on SLMesh Guard (a wrapper) and SLMesh core (a small-model detector service) as one system. Save it as paper.md.

SOURCES (read all completely before writing)
1. Guard facts: /Users/vivekkumarsingh/Documents/All-Proj/slmesh-guard/docs/PAPER_FACTS.md (GitHub: https://github.com/vsingh45/slmesh-guard/blob/wrapper-v0.2/docs/PAPER_FACTS.md)
2. Core facts: /Users/vivekkumarsingh/slmesh-work/main-copy/docs/PAPER_FACTS.md (written in step 0). Core repo: https://github.com/vsingh45/slmesh-core (branch guard-engine is NOT pushed yet; use the local copy).
3. Core's existing draft for wording and tables: /Users/vivekkumarsingh/Documents/All-Proj/security-paper-draft.md
4. Repos, read only: Guard (branch wrapper-v0.2): CONTRACT.md, policies/default.yaml, guard/pipeline.py, guard/policy.py, guard/masking.py. Core: slmesh/guardcheck/, research/guard/, docs/REPO_GUIDE.md.

VENUE AND FORMAT: [VENUE, PAGE LIMIT, TEMPLATE]

THE PAPER
Working claim: a security gateway for AI agents can run on small local models, if detection sits behind a narrow contract and the customer's own policy decides every action.
Outline: abstract; introduction; threat model; system design (wrapper, contract, detector); policy and human-in-the-loop controls; evaluation; limitations; related work; conclusion. Change it if the evidence points elsewhere.

HARD RULES
- Use only numbers in the two facts files. Never invent or round a result, dataset, citation or benchmark. Missing items: "TBD:" plus what is needed; list every TBD at the end.
- Guard's results so far come from a keyword stand-in detector. They show the wrapper works (latency overhead, fail modes, policy), not detection quality. Detection claims come only from the core file.
- Keep measured and not-measured apart. Copy the "NOT measured" items from both files into limitations.
- Where Guard's file quotes core experiments (S1, S3, S5, RQ1), take the numbers from core's file. If they disagree, stop and tell me. KNOWN MISMATCH TO REPORT FIRST: Guard's file calls RQ1 "verbalised confidence near chance". In core, RQ1 is "does a mesh beat the best single node" (it FAILED in all 3 domains; docs/paper/PHASE3_NOTES.md in the mesh repository), and the verbalised-confidence finding is a separate result (docs/paper/DRAFT.md there). CHECKED AND CONSISTENT: S3 +704% is the finance domain (security +128%); S5 "84 of 84" is names without a cue leaked in inputs and log (80 of 84 in stored data). S1 targeted poisoning: finance primary cell FAILED; security attack did not work. These experiments belong to the mesh study (repository slmesh-mesh-study, tag mesh-phase3-final), not to the detector.
- Cite only papers you can verify. Mark uncertain ones "[CITE?]". Do not copy text from other papers.
- The whole system uses no LLM for detection; the only LLM is the customer's own, which Guard proxies. Say so precisely.
- Plain prose, no hype words unless a result earns them.
- Do not commit or push to either repo.

PROCESS
1. First reply: a short plan (outline, main claims, evidence for each, contradictions and gaps between the two files). Wait for my OK.
2. Then draft section by section into paper.md.
3. End with a checklist: every number in the paper, with source file and section.
