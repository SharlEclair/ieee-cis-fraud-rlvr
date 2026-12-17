# 05 — Experimental Cross-Disciplinary Ideas for IEEE-CIS Fraud RLVR

**Locked-In Baseline:** **IEEE-CIS Fraud Detection** (590k real e-commerce transactions with timestamps, dollar amounts, card/device/email/address signals) + **Coinbase++ RLVR** (`Qwen/Qwen3.5-4B` / `Qwen/Qwen3.5-9B`, optional `Qwen/Qwen4-35B-A3B` MoE GSPO) with strict temporal splits, GBDT stage-1 cascade, and 4-way GRPO / Dr. GRPO / DAPO / GSPO ablation.

Below are **6 experimental techniques imported from other ML subfields** (healthcare/active sensing, tabular foundation models, forecasting/conformal statistics, mechanistic interpretability, game-theoretic debate, and information theory) that have rarely or never been combined on IEEE-CIS fraud RLVR—each designed as a clean **A/B experiment** against the baseline.

---

## Experiment 1: Active Feature Acquisition (AFA) — "Pay-to-Query" Multi-Turn Fraud Agent
- **Cross-Field Origin:** Medical diagnosis & robotics active sensing (*TAFA / Information Templates*, Aug 2025 / Feb 2026; *Learning-to-Measure: In-Context AFA*, Oct 2025 / May 2026; *Non-myopic AFA*, May 2026).
- **The Problem It Solves:** Real production fraud engines don't get every enrichment feature for free—3rd-party device fingerprinting, email-graph lookups, and historical velocity queries cost real money and add latency.
- **How It Works on IEEE-CIS:**
  - Start the LLM with **only the raw checkout payload** (`TransactionAmt`, `ProductCD`, `card4`, `card6`, `P_emaildomain`).
  - Expose enrichment signals (`C1–C14` velocity counts, `D1–D15` time deltas, `id_*` device/browser identity, `V*` engineered features) behind **3–4 paid lookup tools** (`check_device_identity()`, `check_email_domain_graph()`, `check_card_velocity()`), each with a simulated **$ cost + ms latency**.
  - **Verifiable Reward:** `Net Dollar Saved − Tool API Cost − Latency Penalty`.
- **A/B Test vs. Baseline:** Can an RLVR-trained 9B agent match the full-feature F1/dollar-recall while skipping 60–70% of expensive enrichment calls on clear-cut transactions?
- **Estimated Extra Colab Cost:** ~$3–$6.

---

## Experiment 2: Tabular Foundation Model (`TabICL` / `TabPFN-2.5`) + RLVR-LLM Residual Auditor
- **Cross-Field Origin:** Gradient-free Tabular In-Context Learning (*TabICL*, ICML 2025 `arXiv:2502.05564`; *TabPFN-2.5 / 3*, 2025–2026) + Retrieval-Augmented Fraud (*FinFRE-RAG*, ACL 2026 `arXiv:2512.13040`).
- **The Problem It Solves:** LLMs are mediocre at raw floating-point interactions across 400+ sparse columns, whereas tabular foundation models (`TabICL` scales to 500k rows) excel at numerical densities—but cannot reason over semantic metadata (`DeviceInfo`, email/domain patterns, temporal narrative).
- **How It Works on IEEE-CIS:**
  - Run **TabICL** (or `TabPFN-2.5`) + LightGBM on the numerical/categorical matrix to produce a prior probability + top-k nearest historical fraud/legit exemplars (*FinFRE-RAG* style).
  - Feed `(Tabular Prior + Exemplar Context + Semantic Metadata)` to the RLVR-trained LLM, which is trained to **audit and override** the tabular prior *only when semantic/graph evidence justifies it*.
- **A/B Test vs. Baseline:** TabICL-only vs. LightGBM-only vs. RLVR-9B-only vs. **TabICL + RLVR-9B Residual Auditor**.
- **Estimated Extra Colab Cost:** ~$2–$4.

---

## Experiment 3: Proper Scoring Rules (`RLCR` / *Rewarding Doubt*) + Online Conformal Risk Control (`ORCA`)
- **Cross-Field Origin:** Superforecasting & statistical distribution-free uncertainty (*RLCR: Reinforcement Learning with Calibration Rewards*, MIT 2025–2026; *Rewarding Doubt*, `arXiv:2503.02623`; *ORCA: Online Reasoning Calibration*, Aug 2026; *Conformal Policy Control*, Mar 2026).
- **The Problem It Solves:** Binary RLVR makes LLMs overconfident (predicting 0.99 or 0.01), which destroys downstream `APPROVE / REVIEW / BLOCK` decision thresholds when fraud patterns shift week-to-week.
- **How It Works on IEEE-CIS:**
  - Replace/augment binary accuracy inside **DAPO / GSPO** with a **strictly proper scoring rule** (bounded **Brier score** or **log-score**) on the model's emitted `risk_score ∈ [0, 1]`.
  - Wrap the live serving endpoint in **Online Conformal Risk Control** over a sliding validation window so the system outputs **finite-sample false-positive / dollar-loss guarantees** even under temporal drift.
- **A/B Test vs. Baseline:** Measure **Expected Calibration Error (ECE)**, **Brier Score**, and **net dollar loss under simulated Week 20–24 drift** (vanilla RLVR vs. RLCR+ORCA).
- **Estimated Extra Colab Cost:** ~$0–$2 (same training run, different reward + post-hoc calibration).

---

## Experiment 4: Zero-Retrain Drift Correction via Inference-Time Activation Steering / Conceptors
- **Cross-Field Origin:** Mechanistic Interpretability & Representation Engineering (*No Training Wheels: Steering Vectors for Bias Correction*, June 2025; *Closing the Context Gap: Activation Alignment for Tabular ICL*, Oct 2026; *Conceptors: Compositional Affine Activation Steering*, NeurIPS 2026).
- **The Problem It Solves:** Fraudsters adapt faster than weekly LoRA retraining cycles; retraining a 9B model every time a new device/merchant attack emerges is slow and expensive.
- **How It Works on IEEE-CIS:**
  - Hold out the final temporal weeks as a **distribution-shift stress test**.
  - Using just ~50–100 recent misclassified transactions (false negatives vs. false positives), compute a **contrastive residual-stream steering vector** (or affine Conceptor projection) at middle-to-late transformer layers.
  - Apply the steering vector at inference time to shift the model's decision boundary **with zero gradient updates**.
- **A/B Test vs. Baseline:** Compare **Unsteered RLVR-9B** vs. **Activation-Steered RLVR-9B** vs. **Full LoRA Retrain** on shifted weeks (measuring recovery F1, dollar-recall, and adaptation time in seconds vs. hours).
- **Estimated Extra Colab Cost:** ~$1–$2.

---

## Experiment 5: Adversarial Self-Play & Prosecutor-vs-Defense Micro-Debate
- **Cross-Field Origin:** AI Safety & Multi-Agent Game Theory (*Debate Training Reduces Reward Hacking*, Aug 2026; *MAD: Multi-Agent Debating for Tabular Anomaly Detection*, Feb 2026; *Beyond Pass@1: Self-Play with Variational Problem Synthesis*, Aug 2025).
- **The Problem It Solves:** Single-pass classifiers miss subtle multi-factor fraud and can overfit to superficial heuristics.
- **How It Works on IEEE-CIS:**
  - **Test-Time Grey-Zone Debate:** Only on the top ~5–10% uncertain transactions, run a **token-budgeted 2-role micro-debate** (Prosecutor argues fraud signals; Defense argues benign explanations; Judge outputs final calibrated verdict).
  - **Optional Adversarial Self-Play:** Mutate real fraud dossiers (e.g., disguising amount/device/email patterns) to synthesize harder training cases when $\sigma = 0$ groups saturate.
- **A/B Test vs. Baseline:** Single-pass RLVR-9B vs. **Grey-Zone Micro-Debate** on borderline dollar-weighted recall and robustness to camouflaged fraud.
- **Estimated Extra Colab Cost:** ~$3–$5.

---

## Experiment 6: Weighted Mutual-Information Curriculum (`InSight`) + Causal Counterfactual Monotonicity
- **Cross-Field Origin:** Information Theory & Causal Process Supervision (*InSight: Weighted Mutual Information Data Selection for RLVR*, Mar 2026; *CoLD: Counterfactually-Guided Length Debiasing*, Jul 2025; *Executable Counterfactuals*, Late 2025).
- **The Problem It Solves:** IEEE-CIS has ~96.5% legitimate vs. ~3.5% fraud—uniform RLVR sampling wastes massive GPU hours on trivial $\sigma = 0$ legitimate batches, and models can latch onto spurious correlations.
- **How It Works on IEEE-CIS:**
  - **Curriculum (`InSight`):** Prioritize training prompts with maximum **weighted mutual information / outcome entropy** across rollouts rather than uniform sampling.
  - **Causal Counterfactual Eval:** Take held-out test cases and programmatically flip key causal features (e.g., `TransactionAmt` 10×, new unseen `DeviceInfo`, mismatched billing/shipping address) to verify **causal monotonicity** (`risk_score` must move in the economically rational direction).
- **A/B Test vs. Baseline:** Training steps-to-target-F1 (uniform vs. `InSight` curriculum) + **Counterfactual Consistency Score (%)** vs. frontier APIs.
- **Estimated Extra Colab Cost:** ~$1–$3.

---

## Recommended Combination Strategy (Fits in ~$18–$30 Total)

To avoid spreading yourself too thin while maximizing "nobody has tried this" research novelty, pair the **IEEE-CIS Coinbase++ Baseline** with **2–3 of these experiments**:

| Combo Tier | Experiments Included | Why This Combo Is Lethal for Interviews | Extra Cost |
|---|---|---|---:|
| **Core Baseline** | IEEE-CIS temporal split + LightGBM cascade + 4-way RLVR ablation (`GRPO`/`Dr.GRPO`/`DAPO`/`GSPO`) + Prompt-Injection Red-Team | Proves full Coinbase-parity engineering + 2026 RLVR mastery | ~$12–$16 |
| **+ Recommended Experimental Stack (Pick 2–3)** | **Exp 3 (`RLCR` Brier + `ORCA` Conformal)** + **Exp 1 (AFA "Pay-to-Query" Tool RLVR)** + **Exp 4 (Zero-Retrain Activation Steering)** | Zero-retrain drift adaptation + provable conformal guarantees + cost-aware tool-calling agent—**no other candidate has all three** | **+$5–$10** |
| **+ Optional Research Bonus** | **Exp 2 (`TabICL` Prior Fusion)** or **Exp 6 (`InSight` + Counterfactual Monotonicity)** | Turns the repo into an arXiv-grade empirical benchmark | +$2–$4 |
