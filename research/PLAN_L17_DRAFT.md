# L17 DRAFT (not registered, nothing run): Cisco for weakness mapping only, with a router built for that task

## Why, and what must be disclosed
L16 gave "not shown": Cisco did not beat Qwen2.5-7B on CTI multiple choice (V2), and the topic router sent 6.5% of held-out
non-security items to Cisco (R2, cap 2%). L17 is a **follow-up suggested by those results**: Cisco led Qwen by about 0.10 on CVE-to-CWE
mapping, and an after-the-fact look showed 74 of 500 MMLU questions misrouted with the exam wording against 24 without it.
**L16 section 10 said that after "not shown" the Cisco line stops. L17 reopens it with a narrower claim.** Any report must say so.
L16's verdict stands.

## Claim
Routing CVE-to-weakness (CWE) requests to Foundation-sec 1.1 8B, and everything else to Qwen2.5-7B, maps weaknesses more accurately
than Qwen alone without sending other requests to the specialist.

## Data (all local; no download)
| set | items | note |
|---|---|---|
| New 2026 CVEs from the 5,418 NVD candidates not used in L16 (not in CTIBench or LoRA training), weekly draw, seed 1 | 2,000 test + 500 router dev | same publication window as L16's fresh set |
| MMLU test questions not among L16's 1,500, computer_security excluded (12,442 left) | 2,000 training, 500 dev, 1,000 test | |
| CTI-MCQ | 2,500 | now a negative: it should go to Qwen; already seen in L16 |
| Dolly, Banking77, ham SMS rows not used in L16's router pool | counted when built | |

## Models and prompts
As in L16 (same quantised files, runtimes, temperature 0, 512 tokens). CWE test items are asked two ways, fixed in advance: half in the
CTI-RCM prompt, half as a plain question with the description ("Which CWE does this vulnerability belong to? ..."), so the router
cannot pass on the benchmark's wording alone.

## Router
Positive class: CWE-mapping requests (L16's 3,000 training CVE descriptions, in the same two forms in equal numbers). Negative class:
everything else, with the exam layout used only on negatives and CVE layouts balanced against non-CWE CVE questions if such rows are
written before registration. TF-IDF + logistic regression. The threshold is the lowest value with at most 1% false routing on the **dev**
set; then frozen. The L16 held-out items are not used to tune anything.

## Criteria (all required)
- A: on the 2,000 new CVEs, Cisco minus Qwen CWE accuracy: paired bootstrap 95% interval above 0 and gain at least 0.02.
  (Power: about 1.0 for a true gain of 0.06; 0.6 to 0.8 for 0.03.)
- R1: at least 0.95 of the CWE test requests routed to Cisco, in each of the two prompt forms.
- R2: at most 0.02 of the non-CWE test items (MMLU, CTI-MCQ, Dolly, Banking77, ham) routed to Cisco, and at most 0.05 in each source.
One run. If any fails: not shown, and the Cisco line stops for good.

## Cost
Local only. Cisco 2,000 items about 4 to 5 hours, Qwen about 2 to 3 hours at normal speed; **on the charger throughout**.

## Open points for the author before registration
1. Accept reopening the line after L16's stop rule.
2. Is a weakness-mapping-only claim worth a day of runs?
3. Should the negatives include CVE-text requests that are not weakness mapping (severity, summary)? That makes R2 much harder and the
   result more useful; the rows would have to be written first.

## Limits that will remain
NVD labels are noisy; negatives and positives still come from different sources; no real user traffic; knowledge of vulnerabilities, not
finding bugs in code.
