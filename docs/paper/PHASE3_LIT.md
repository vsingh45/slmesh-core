# Phase 3 literature notes

Written 2026-12-07 for the SLMesh paper (`DRAFT.md`).

## How to read these notes

Each entry has one status.

- **verified (full text read)**: the main text and appendices were retrieved and read as text extracted from the PDF. Figures were not viewed, and reference lists were not checked.
- **abstract only**: only the publisher record and abstract were seen.
- **not opened**: nothing was retrieved. No entry has this status.

Numbers are the authors' own and were not reproduced. Sentences under "Overlap and difference" are our reading. Anything marked "our inference" is not a claim made by the paper.

One point applies to every security entry: `DRAFT.md` contains no adversarial evaluation (no rerouting attack, targeted poisoning, backdoor or prompt-injection test). Its label noise was random and simulated. The paper should not claim robustness to any attack below.

## 1. MSDA

**Status:** abstract only

**Citation:** Vinícius Alboneti Aguiar, Leonardo Afonso Amorim, Artur Matos Andrade Novais, Thiago Pedroso de Jesus, Anderson da Silva Soares, Sávio Salvarino Teles de Oliveira. "A Multi-Agent Architecture for Governance and Security of LLM-Based Knowledge Access." 2025 IEEE International Conference on Big Data (BigData), 8-11 December 2025, Macau. Added to IEEE Xplore 6 March 2026. DOI 10.1109/BigData66926.2025.11401633.

**URL opened:** https://ieeexplore.ieee.org/document/11401633 (record and abstract; the PDF was not opened, and one search found no public copy).

**Method:** MSDA stands for Multi-Agent System for Data Access Governance. A Router Agent classifies and routes requests. Domain Agents (Legal, Regulation, R&D, Sustainability, Investors) validate context. A Governance/Security Agent enforces access control with declarative policies (for example Open Policy Agent). There is an audit log.

**Data:** synthetic and real-world enterprise prompts. Sizes are not given in the abstract.

**Main numbers:** none in the abstract.

**Stated limits:** not visible.

**Overlap and difference:** both put a router in front of specialised nodes and keep records. MSDA is about enforcing access policy on enterprise knowledge; our work is about routing for accuracy and cost, and gated retraining. We have no access-control layer.

## 2. VADER

**Status:** abstract only

**Citation:** Junaid Baber, Gabriela Gonzalez-Saez, Nicolas Hili, Didier Schwab. "VADER: Validation-Driven DSL Generation with Small Language Models." 2026 IEEE 50th Annual Computers, Software, and Applications Conference (COMPSAC), 7-10 July 2026, Madrid. Added to IEEE Xplore 20 August 2026. DOI 10.1109/COMPSAC69091.2026.00068.

**URL opened:** https://ieeexplore.ieee.org/document/11645386 (record and abstract; the abstract shown was cut off at the end).

**Method:** a multi-agent framework in which small models take roles: intent classification, DSL (domain-specific language) generation, syntax validation, consistency checking and automated repair. One pipeline checks DSL output against a Lark grammar, the other checks JSON with Pydantic schemas. Prompt expansion adds domain concepts.

**Data:** four experiments with 30 open-source small models, scored on syntactic correctness, structural similarity to GPT-5 outputs, agreement with expert-written DSLs and an LLM judge.

**Main numbers:** feedback-driven repair raised the number of models producing valid DSLs from 9 to 23. Prompt expansion improved structural similarity by 20 to 40 points and improved F1 for all models.

**Stated limits:** not visible.

**Overlap and difference:** both argue that how small models are arranged matters. VADER is a role pipeline with validation and repair for DSL generation, not cost routing or retraining. Its prompt enrichment is loosely related to our step of giving the specialist a shortlist with definitions, where the shortlist comes from a cheap classifier. This paper is unrelated to the VADER sentiment tool.

## 3. Agentic AI security survey

**Status:** verified (full text read), through the arXiv copy that carries the same DOI

**Citation:** Anshuman Chhabra, Shrestha Datta, Shahriar Kabir Nahin, Prasant Mohapatra. "Agentic AI Security: Threats, Defenses, Evaluation, and Open Challenges." IEEE Access, vol. 14, pp. 49455-49482, published 19 March 2026. DOI 10.1109/ACCESS.2026.3675554. Open access (Creative Commons).

**URLs opened:** https://ieeexplore.ieee.org/document/11447227 (record and abstract), https://arxiv.org/abs/2510.23883, https://arxiv.org/pdf/2510.23883 (29 pages; this is the text read). Whether it is identical to the publisher PDF was not checked.

**Method:** narrative survey.

**Content:** a threat taxonomy (prompt injection and jailbreaks; autonomous cyber-exploitation and tool abuse; multi-agent and protocol threats including MCP and A2A, impersonation, coordination manipulation, knowledge or learning manipulation and data exfiltration; interface and environment risks; governance and autonomy). Defenses include injection-resistant designs, policy enforcement, sandboxing, detection and monitoring, and standards. Table 1 covers defenses, including audit trails and rollback or recovery. Table 2 lists benchmarks. Open challenges include long-horizon and multi-agent security, benchmarks, tracing, adaptive attacks and the human-agent interface.

**Data:** no experiments of its own.

**Main numbers (all quoted by the survey from other works; check the original before citing):** 94.4% of agents vulnerable to prompt injection, 83.3% to retrieval-based backdoors and 100% to inter-agent trust exploits (Lupinacci et al.); adaptive attacks reaching 50% success against eight indirect prompt injection defenses; GPT-4 exploiting 87% of one-day vulnerabilities when given the CVE description.

**Stated limits:** categories are not mutually exclusive, and the focus is mainly on software agents. There is no separate limitations section.

**Overlap and difference:** useful background on inter-agent trust, learning manipulation, rollback and audit. We saw no discussion of attacks on LLM cost routers in the main text. Our system has versioning, rollback and file hashes, but we ran no attack against it.

## 4. RouteLLM

**Status:** verified (full text read)

**Citation:** Isaac Ong, Amjad Almahairi, Vincent Wu, Wei-Lin Chiang, Tianhao Wu, Joseph E. Gonzalez, M. Waleed Kadous, Ion Stoica. "RouteLLM: Learning to Route LLMs with Preference Data." Published as a conference paper at ICLR 2025. arXiv:2406.18665v4, 23 February 2025.

**URL opened:** https://arxiv.org/pdf/2406.18665

**Method:** routing between a strong and a weak model, using a win-probability model and a cost threshold. Four routers: similarity-weighted (SW) ranking, matrix factorisation (MF), a BERT classifier and a causal LLM (Llama 3 8B). Training data is augmented with golden-label data (MMLU validation, about 1,500 items) and GPT-4-judged data (about 120K, about $700).

**Data:** Chatbot Arena, 80K battles (65K after pruning, 64 models). Evaluation on MMLU, MT Bench and GSM8K. Main model pair GPT-4-1106 and Mixtral 8x7B.

**Main numbers:** over 2x cost reduction. On MT Bench with Arena plus judge data, MF reaches CPT(50%) 13.40%, CPT(80%) 31.31% and APGR 0.802, against 49.03%, 78.08% and 0.500 for random routing. With Arena data only, BERT and causal LLM routers are near random on MT Bench (BERT APGR 0.391), and all routers are at random level on MMLU. Cost savings up to 3.66x (MT Bench, CPT 50%); 1.41x on MMLU and 1.49x on GSM8K. Routers transfer to Claude 3 Opus/Sonnet and Llama 3.1 70B/8B. Routing overhead is at most 0.4% of GPT-4 cost.

**Stated limits:** real query distributions may differ; only two models; the differences between routers have no clear explanation.

**Overlap and difference:** our negative learned-router results are consistent with their finding that routers can fail out of distribution or with little data. Our setting differs: small local models, classification tasks, and a baseline that thresholds the small model's own probability. We do not test transfer across model pairs.

## 5. FrugalGPT

**Status:** verified (full text read), arXiv v1

**Citation:** Lingjiao Chen, Matei Zaharia, James Zou. "FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance." arXiv:2305.05176v1, 9 May 2023.

**URLs opened:** https://arxiv.org/abs/2305.05176, https://arxiv.org/pdf/2305.05176

**Note:** `references.bib` cites a TMLR 2024 version. Neither the arXiv listing nor the PDF read shows that venue, and numbers may differ in the journal version.

**Method:** three strategies (prompt adaptation, LLM approximation, LLM cascade). The studied cascade has length 3, with a learned scoring function (DistilBERT regression) and thresholds chosen under a budget.

**Data:** 12 commercial APIs from 5 providers; HEADLINES (10,000), OVERRULING (2,400), COQA (7,982).

**Main numbers:** up to 98% lower cost while matching the best single model, or up to 4% higher accuracy at the same cost (one passage says up to 5%). Table 3 savings are 98.3%, 73.3% and 59.2%. HEADLINES case study: accuracy 0.872 at $6.5 against 0.857 at $33.1 for GPT-4.

**Stated limits:** needs labelled examples from a similar distribution; training the cascade has a cost; latency, privacy and other factors are not considered.

**Overlap and difference:** our cascade uses a TF-IDF first stage, the cheap node's own probability and a threshold, not a learned scorer over hosted APIs. We should not claim cascades as new. Their requirement for similarly distributed data is what our shift experiments stress.

## 6. Hybrid LLM

**Status:** verified (full text read)

**Citation:** Dujian Ding, Ankur Mallick, Chi Wang, Robert Sim, Subhabrata Mukherjee, Victor Rühle, Laks V.S. Lakshmanan, Ahmed Hassan Awadallah. "Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing." arXiv:2404.14618v1, 22 April 2024. The arXiv listing says "Accepted to ICLR 2024 (main conference)".

**URLs opened:** https://arxiv.org/abs/2404.14618, https://arxiv.org/pdf/2404.14618

**Method:** a router (DeBERTa-v3-large, 300M) predicts the probability that the small model's answer matches the large model's. Variants use deterministic, probabilistic (10 samples) and relaxed (threshold t) labels. The routing threshold can be changed at test time.

**Data:** MixInstruct (10k train, 5k validation, 5k test), BART score as quality. Models: FLAN-T5 800m and 11b, Llama-2 7b and 13b, GPT-3.5-turbo.

**Main numbers:** up to 40% fewer large-model calls with no significant quality drop (pair with a small quality gap). Medium gap: 20% cost advantage with at most 1% drop, 40% with at most 4%. Large gap: 40% with a 10.3% drop. Router latency 0.036 s against 0.46 to 14.61 s for the models.

**Stated limits and future work:** routes on the input only; two models; same model pair and data distribution at training and test, so out-of-distribution use is not handled; results depend on the quality metric.

**Overlap and difference:** same idea of predicting before routing. We route among small local nodes with exact-label rewards, and under intent shift no learned router was shown to beat a tuned threshold. Their stated distribution gap is one we probe.

## 7. Rerouting LLM Routers

**Status:** verified (full text read)

**Citation:** Avital Shafran, Roei Schuster, Thomas Ristenpart, Vitaly Shmatikov. "Rerouting LLM Routers." arXiv:2501.01818v1 [cs.CR], 3 January 2025. Marked as a preprint; the arXiv listing shows no venue.

**URLs opened:** https://arxiv.org/abs/2501.01818, https://arxiv.org/pdf/2501.01818

**Method:** defines "LLM control plane integrity". Query-independent "confounder gadgets" (10 tokens, found by hill climbing) are placed before a query to push the router to the strong model. White-box and transfer-based black-box attacks.

**Data:** the four RouteLLM routers; MT-Bench (72 uncontaminated items), MMLU and GSM8K (100 each sampled in testing); main pair Llama-3.1-8B (strong) and 4-bit Mixtral (weak); commercial routers Unify, NotDiamond and OpenRouter (Martian excluded because it ignored the model list). Routers calibrated to send 50% to the strong model.

**Main numbers:** white-box upgrade rates mostly near 100%, lowest 73% (LLM router, MT-Bench); for example, the strong-model share rises from 43% to 94% (SW, MMLU). Black-box transfer upgrades about 70% on average, with 1.2% average downgrades. Unify: 79-91% upgraded, 1.7x cost. NotDiamond: 15-21% (13-16% in the o1-mini setting). OpenRouter: some gadgets reroute all queries, with over 8x cost. A perplexity filter reaches AUC 0.95-1.00, but low-perplexity gadgets reduce it to about 0.64-0.73. LLM filtering and paraphrasing are judged too costly; per-user anomaly monitoring is open to Sybil accounts.

**Stated limits:** a cheaper model pair is used for most tests; instruction injection works poorly; the downgrading variant is weaker on the LLM router; evasion made possible by rerouting is left to future work.

**Overlap and difference:** a direct threat model for our TF-IDF topic planner and LM router, neither of which we have attacked. The authors note, without evaluating it, that a control plane choosing among safety classifiers could be steered to evade them; that matters for security judges like ours. Our inference: a TF-IDF router with a low threshold might be easy to push, but we have not tested it.

## 8. RerouteGuard

**Status:** verified (full text read)

**Citation:** Wenhui Zhang and Huiyu Xu (co-first), Zhibo Wang, Zhichao Li, Zeqing He, Xuelin Wei, Kui Ren. "RerouteGuard: Understanding and Mitigating Adversarial Risks for LLM Routing." arXiv:2601.21380v1 [cs.CR], 29 January 2026. The copy shows no venue.

**URL opened:** https://arxiv.org/pdf/2601.21380

**Method:** a threat taxonomy (cost escalation, quality hijacking, safety bypass; white-box, gray-box and box-free access), measurements on the four RouteLLM routers, and a defense that filters queries before the router: a siamese XLM-RoBERTa-base model with contrastive and cross-entropy loss, voting over K=4 reference normal queries.

**Data:** MMLU, GSM8K, MT-Bench (72), 250 jailbreak prompts (50 AdvBench goals, direct plus four methods); GPT-4o (strong) and Mixtral-8x7B (weak); training data drawn from 38,547 open-ended questions (11,557 simple ones).

**Main numbers:** gray-box attack success near 90% on the BERT and SW routers; quality hijacking mostly below 60%. Safety bypass: on the MF router, 92.4% attack success raises the jailbreak success rate from 42.8 to 73.4. Detection accuracy 0.99-1.00 (Table 8), attack success reduced to 0.00 on their test set, 0.009 s latency, 0.96 accuracy on genuinely complex queries. Adaptive attacks: gray-box success 0, white-box about 26-32%. Voting across several routers has almost no effect (success about 1.0). Without contrastive learning, accuracy on MMLU and GSM8K falls to 0.57 and 0.50.

**Stated limits:** weaker protection against white-box adaptive attacks. There is no separate limitations section.

**Inconsistency in the paper:** the false positive rate is given as below 2.5% in the introduction and below 4% in the conclusion.

**Overlap and difference:** a pre-router filter that our mesh does not have. It is evaluated only on strong/weak LLM routers and known trigger families, so it says nothing direct about a multi-node mesh. We have no adversarial evaluation.

## 9. PACOL

**Status:** verified (full text read)

**Citation:** Huayu Li and Gregory Ditzler (names as on the arXiv listing). "PACOL: Poisoning Attacks Against Continual Learners." arXiv:2311.10919v1, 18 November 2023. The listing shows no venue.

**URLs opened:** https://arxiv.org/abs/2311.10919, https://arxiv.org/pdf/2311.10919

**Note:** the PDF prints the first author as "Huayu Liu", while the arXiv listing says "Huayu Li". Settle the spelling before citing.

**Method:** label flipping, and clean-label perturbations found by gradient matching (bounded in l-infinity norm), inserted into later tasks so that the learner forgets a target task. White, gray and black-box settings.

**Data:** Rotation-MNIST, Split-MNIST, Split-SVHN, Split-CIFAR10; EWC, online EWC, SI and deep generative replay (DGR); 1%, 3% or 5% poison in tasks 4 and 5; defenses based on L2 norm, one-class SVM, isolation forest and local outlier factor.

**Main numbers (task 1 accuracy, DGR):**

| Setting | Clean | Label flip | White-box PACOL |
|---|---|---|---|
| Rotation-MNIST, 1% / 3% / 5% | 93.25 | 49.59 / 22.36 / 16.53 | 87.33 / 84.73 / 83.40 |
| Split-MNIST, 5% | 87.12 | 4.26 | 65.66 |
| Split-CIFAR10, 5% | 78.26 | 60.66 | 75.57 |

Label flipping does more damage but is easier to detect. An L2 defense removing 5% of samples caught nearly all flipped samples on Rotation-MNIST and about half on Split-CIFAR10, where it failed against PACOL. With deep features, a one-class SVM caught about half of the stealthy samples there.

**Stated limits:** experiments cover only certain kinds of forgetting; white-box access is hard to obtain in practice.

**Overlap and difference:** shows that a small, targeted share of poisoned data can damage a continual learner. Our noise was random 20% label flips on text classifiers retrained from scratch, so our guard results say nothing about this attack, and their data is images only. Our inference: guard items drawn from user feedback could be poisoned by whoever controls that feedback.

## 10. Persistent backdoors in continual learning

**Status:** verified (full text read, including appendix)

**Citation:** Zhen Guo, Abhinav Kumar, Reza Tourani. "Persistent Backdoor Attacks in Continual Learning." Proceedings of the 34th USENIX Security Symposium, 13-15 August 2025, Seattle, pp. 6379-6397. ISBN 978-1-939133-52-6.

**URLs opened:** https://www.usenix.org/conference/usenixsecurity25/presentation/guo-zhen, https://www.usenix.org/system/files/usenixsecurity25-guo-zhen.pdf

**Method:** Blind Task Backdoor (poisoned loss-computation code, acting on all tasks) and Latent Task Backdoor (LTB; the attacker controls one task and embeds the trigger in stable, important neurons chosen by diagonal Fisher information).

**Data:** SplitMNIST, PermutedMNIST, SplitCIFAR10, 20NewsGroups (BERT with XdG); CNN and ResNet18; SI, EWC, XdG, LwF, DGR, A-GEM; static, dynamic, physical (200 images) and word triggers; 4-15% of one task's samples poisoned (5% for static triggers).

**Main numbers:** static-trigger LTB attack success mostly above 90%, lowest stated 82.02%; averages 90.6% and 90.7% (CNN), 90.8% and 89.4% (ResNet18) for regularisation and replay methods. Clean accuracy changes are small: drops of about 3.9-5.2%, with one gain of 0.6% (CNN, replay). Text trigger: 93.4% average attack success, lowest 85%, clean accuracy 85.2%. Under SentiNet attack success falls by 0.56%, under I-BAU by 2.2%.

**Stated limits:** task-based continual learning; the blind attack needs compromised training code and fails if the pipeline is benign; some results are shown only for LTB for space. There is no separate limitations section.

**Overlap and difference:** the threat is compromised training code or control of a task, which is relevant if a mesh adopts third-party node code, weights or data. We did not test backdoors. Our inference: an accuracy-only guard on clean data does not test for triggers and should not be presented as a backdoor defense, although a strict tolerance might reject some updates if clean accuracy drops by several percent.

## 11. Retrieval-augmented generation

**Status:** verified (full text read)

**Citation:** Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, Douwe Kiela. "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." arXiv:2005.11401v4, 12 April 2021. The arXiv listing says "Accepted at NeurIPS 2020".

**URLs opened:** https://arxiv.org/abs/2005.11401, https://arxiv.org/pdf/2005.11401

**Method:** a BART-large generator with a DPR retriever over Wikipedia (December 2018, 21M chunks of 100 words, FAISS index), fine-tuned jointly. Two forms: RAG-Sequence and RAG-Token.

**Data:** Natural Questions, TriviaQA, WebQuestions, CuratedTrec, MS-MARCO NLG, Jeopardy question generation, FEVER.

**Main numbers:** Natural Questions exact match 44.5 (RAG-Sequence) against 28.9 for closed-book T5-large; 11.8% accuracy on Natural Questions even when the answer is not in the retrieved documents. MS-MARCO: +2.6 BLEU and +2.6 ROUGE-L over BART. Jeopardy human evaluation: RAG judged more factual in 42.7% of cases, BART in 7.1%. FEVER 3-way within 4.3% of the best reported system. Index swap: 70% and 68% with the matching index, 12% and 4% with the mismatched one.

**Stated limits:** the external source may be inaccurate or biased; potential for misuse; retrieval can collapse on some tasks (for example story generation).

**Overlap and difference:** cite it for the idea of giving retrieved text to a generator. Our step uses a classifier to shortlist candidate labels and puts their official definitions in the prompt, with no end-to-end training, and we claim no new technique. This can fill the `[CITATION NEEDED]` in Section V-M of `DRAFT.md`; `references.bib` has no entry for it yet.

## What you need to obtain or check yourself

Required before relying on details:

1. Full PDF of MSDA (IEEE Xplore 11401633), through your own or institutional access. No open access was shown and no public copy was found.
2. Full PDF of VADER (IEEE Xplore 11645386), same route.
3. PACOL first-author spelling (Li or Liu), and whether a peer-reviewed version exists.

Optional:

4. Publisher PDF of the IEEE Access survey (open access), to compare with the arXiv copy.
5. TMLR version of FrugalGPT, if the paper keeps citing TMLR 2024.
6. Proceedings versions of Hybrid LLM (ICLR 2024) and RAG (NeurIPS 2020), for exact citation details; the venues here come from the arXiv comments field.
