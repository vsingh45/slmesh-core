# Phase 3 data: sources and terms (pages opened by a reading agent on 2026-12-07; re-check before submission)

| set | domain | terms as stated | size | labels | dates | texts |
|---|---|---|---|---|---|---|
| CFPB Consumer Complaint Database (consumerfinance.gov/data-research/consumer-complaints) | finance | no licence named; page says the data is "freely available for anyone to use, analyze, and build on" | not stated; full CSV at files.consumerfinance.gov/ccdb/complaints.csv.zip | Product, Issue | Date received | real, personal details removed by CFPB; "not a statistical sample" |
| Banking77 (PolyAI-LDN/task-specific-datasets) | finance | CC BY 4.0 | 10,003 train, 3,080 test | 77 intents | none found | not stated |
| SMS smishing (Mishra & Soni) | finance | CC BY 4.0 (research/data README) | 5,971 | smishing etc. | none | real |
| NVD CVEs with official CWE | security | US government data (as used since L16) | in hand | CWE | published | real |
| CTIBench (huggingface AI4Sec/cti-bench) | security | cc-by-nc-sa-4.0 (non-commercial) | 5,610 rows | per task | none found | not stated |
| Medical Abstracts TC Corpus (sebischair) | third (health) | CC BY-SA 3.0 | 11,550 train, 2,888 test | 5 classes | none found | abstracts |
| MASSIVE (alexa/massive) | third (alternative) | CC BY 4.0 | >1M utterances, 52 languages | 60 intents | none found | crowd-written |
| Bitext customer support | not proposed | cdla-sharing-1.0 | 26,872 | 27 intents | none found | synthetic (hybrid) |

Not verified: the CFPB API filter parameters (the documentation page did not render them); the number of CFPB classes; any other healthcare set.
**Open conflict:** the Phase 3 rule "test newer than training, split by date" can only be met for NVD and CFPB. The others have no dates.

## Update 2026-12-07
- **CFPB narratives are gone.** The API release notes (cfpb.github.io/api/ccdb/release-notes.html), "Release 24 - September 2026": "Consumers' complaint narratives and
  complaint data visualizations have been removed from the database." Our API probes returned no narrative field, also for 2024-2026 dates. CFPB therefore cannot give
  finance texts from this source; the decision on a replacement is the user's. Only probe responses were downloaded (not used).
- Medical Abstracts TC downloaded (train 14.3 MB, test 3.6 MB, labels) to `~/slmesh-work/phase3/raw/medical`; the test file has not been read.
- Templates `examples/{finance,health,security}`: built by `research/phase3/build_templates.py` from training rows only. They run with `slmesh run`; `slmesh auto` task mode (added 2026-12-07)
  trains them.
- **Finance (decided by the user 2026-12-07):** CFPB is dropped; finance is Banking77 and the SMS set, with fixed unused test splits.
- **Third domain (decided by the user 2026-12-07): software asset management, replacing the medical abstracts.** ScanCode LicenseDB, data CC BY 4.0 (its NOTICE: some licence
  texts are subject to their own terms; texts are therefore not committed here). Downloaded as the repository zip (36 MB) from github.com/aboutcode-org/scancode-licensedb, 2026-12-07.
  Task: licence text -> category (12). The .LICENSE header states the category and is removed; first 300 words; split by licence family. No dates. No public software
  inventory or entitlement data with such labels was found, so the claim is licence classification only.
  Checked: no header field survives (11 texts start with decorative dashes); 199 of 2,574 usable texts contain their category words as ordinary licence wording.

## Baseline models
- RouteLLM BERT router: huggingface.co/routellm/bert_gpt4_augmented, 1.1 GB (weights and tokenizer only), downloaded 2026-12-07 to `~/slmesh-models/routellm-bert`.
  The code repository is Apache-2.0; the model card states **no licence**. `mf` and `sw_ranking` need OpenAI embeddings (paid, requests leave the machine); `causal_llm` is 16 GB.
