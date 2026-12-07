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
