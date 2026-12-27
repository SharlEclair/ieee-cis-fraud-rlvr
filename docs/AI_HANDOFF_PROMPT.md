# Cold-Start Handoff Prompt for a New AI Session

Copy and paste the prompt below into a fresh AI coding agent session on your new laptop after unzipping the project and opening `llm-project-lab` as your workspace:

---

```text
We are continuing work on **Adaptive Fraud Sentinel** (`adaptive-fraud-sentinel`, currently at verified v5 SOTA on `master` with 51/51 passing tests).

First, read these 3 project docs in parallel to get 100% up to speed:
1. `docs/ONBOARDING.md` (environment setup, directory map, and hard-won gotchas)
2. `docs/V5_ROADMAP.md` (v5 roadmap, completed Tier 1/Tier 2 items, and empirically refuted approaches to avoid)
3. `GLOSSARY.md` (ubiquitous domain language)

Current state:
- Completed & verified in v5: smooth non-negative logit-stacked Stage-1 ensemble (`test_id` PR-AUC `0.5610`, ROC-AUC `0.9166`), ACI ORCA with `method="higher"` (`0.00501` FPR on `0.005` target, `$130,148` net saved), `Qwen/Qwen3.5-9B` 3-stage post-training with `merge_and_unload()` between stages (`$4,546` net saved vs `$3,282` Stage-1 on `test_id[:500]`), and Exp 4 Ridge residual probe beating Stage-1 across all 6 metrics on `W25` drift (`n=758`).
- Remaining optional upgrades are listed in `docs/V5_ROADMAP.md` (`D1_origin` floor, `uid_full_floor_email`, `device_age_secs`, `has_identity_record`, checkout-only Exp 1 AFA prior, serving vLLM parity).
```
