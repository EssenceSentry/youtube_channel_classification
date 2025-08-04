# YouTube Channel Classification from Thumbnails

## A modular, cost‑aware architecture with hybrid evidence aggregation

---

## 1. Problem framing

### Task

Predict a hierarchical, multi‑label tag set for a YouTube channel using only its thumbnails. Each channel is a variable‑size bag of images; labels form a DAG (categories → subcategories), with some mutual‑exclusion families and soft co‑occurrence priors.

### Signals present

* **Visual style/genre cues** (layout tropes, color palettes).
* **Objects/faces/UI elements** (e.g., FPS HUDs, makeup palettes).
* **Embedded text** (titles, memes, acronyms; often multilingual).
* **Temporal drift** (channels evolve; new series/themes).

### Constraints/goals

* No full fine‑tuning of large vision backbones; prefer frozen encoders + small trainable heads.
* High accuracy and calibrated probabilities.
* Interpretability at the thumbnail (and ideally “concept”) level.
* Modular & extensible, with predictable inference cost.

---

## 2. Data & label ontology

### Ontology

A Directed Acyclic Graph (DAG) with:

* **Parent/child (hard):** if a child is active, the parent should be active.
* **Exclusivity groups (hard):** e.g., “primary genre” top‑1 (or top‑m).
* **Correlation edges (soft):** tags that often co‑occur.

### Dataset construction

* Cap thumbnails per channel at N (e.g., 64–128..
* Persist content hashes, precomputed embeddings, OCR text + confidence + language.

### Evaluation splits

* **Channel‑wise** (no channel leakage).
* **Temporal** (train ≤ T, test > T) to quantify drift.

---

## 3. High‑level architecture (two paths)

### Rationale

Spend most cycles on a fast path that solves the majority of cases; escalate to a heavier path only for low‑confidence channels.

* **Path A (default, fast):**
    Frozen `CLIP` image encoder (+ optional OCR) → Hybrid MIL (global channel context + label‑wise evidence) → compact shared head → constraint projection (hierarchy/exclusivity) → post‑hoc calibration.

* **Path B (escalation, heavy):**
    Path‑A backbone plus `BLIP‑2 ViT` + `Q‑Former` tokens (no captions) in the projector → same Hybrid MIL → GNN tag decoder over the label DAG → post‑GNN calibration.

> **Important discipline:** Use constraint projection only in Path A; use the GNN only in Path B (avoid redundant priors).

---

## 4. Representation layer

### Encoders (frozen)

* **`CLIP` image** (e.g., `ViT‑B/16` or stronger) for thumbnail embeddings.
  * *Alternatives:* `SigLIP`, `EVA‑CLIP`; trade‑off accuracy vs speed/cost.
* **OCR** for text‑driven classes (GRWM, “Lecture 1”, game names).
  * *Alternatives:* Tesseract (+ LM), `TrOCR`, `Donut`. Gate by confidence & language.
* **`BLIP‑2 Q‑Former` tokens** (`Path B` only) for compact “concept” tokens without invoking a caption LLM.
  * *Alternative (de‑prioritized):* `BLIP‑2` captions re‑embedded by `CLIP` text; can help some classes but adds cost and hallucination risk—use only with strict agreement gating if ever tried.

### Per‑thumbnail projection (label‑agnostic)

A small MLP that fuses available modalities into a fixed‑dim vector $v_i$. For `Q‑Former` tokens (`Path B`), use label‑agnostic attentive pooling before fusion. Keep this block small and regularized.

---

## 5. Aggregation & evidence (Hybrid MIL)

### Motivation

Channels need both global style context and label‑specific evidence.

* **Global, label‑agnostic MIL → $C_g$:**
    Attention over thumbnails to produce a single channel vector $C_g$ summarizing overall style and dominant content.
  * *Alternatives:* DeepSets sum/mean pooling; Set Transformer; Top‑k MIL; diversity pre‑sampling (k‑center/DPP).

* **Label‑wise evidence → $E_l$:**
    For each label $l$, attend over thumbnails to extract evidence specific to that label. Two inference modes:
  * **Mode A (prompt‑based):** Use `CLIP` text embeddings of tag names/aliases as queries.
  * **Mode B (prompt‑free):** Use learned label queries (initialized from `CLIP` text, then stored as parameters).
    * *Trade‑off:* Mode A is extensible and more interpretable; Mode B avoids runtime text encoding and can be faster in strict production settings.

### Complementarity

Encourage $E_l$ to capture what $C_g$ misses (e.g., orthogonalize $E_l$ to $C_g$; mild sparsity/entropy on label‑wise attention).

---

## 6. Classification head

### Goal

Produce logits per label from both global context $C_g$ and label‑specific evidence $E_l$, with shared parameters to control model size.

### Options (all compact)

* **Low‑rank bilinear head:** combines $C_g$ and $E_l$ via rank‑k factors plus small affine terms.
* **FiLM‑conditioned shared MLP:** a single MLP whose activations are modulated by the label embedding (`CLIP` text or learned query).
* **Per‑label shallow heads:** simple but can scale poorly with K; useful as an upper bound or for small ontologies.

### Losses

Class‑balanced BCE or focal (long‑tail robustness). Optionally add a soft hierarchy margin (child ≤ parent) to reduce post‑processing churn.

---

## 7. Label‑structure handling

* **Path A (deterministic constraints):**
    Constraint projection after the head:
  * **Exclusivity families:** top‑1 (or top‑m) above a family threshold, zero others.
  * **Child ⇒ Parent:** force parent ≥ child probability.
  * Then calibrate per class (temperature or isotonic) on validation.

* **Path B (learned structure):**
    GNN decoder over the label graph with typed edges (parent/child, correlation, inhibitory for exclusivity). Residual message passing on logits, then post‑GNN calibration.
  * *Alternatives:* CRF‑style decoders; energy‑based models; ILP‑based projection (deterministic but heavier).

> Do not stack projection and GNN on the same pass (double‑counting).

---

## 8. Uncertainty & routing

### Purpose

Escalate only when Path A is insufficient.

### Signals (choose a subset)

* Entropy of Path‑A probabilities (average or per family).
* Family margin (top1–top2 within exclusivity groups).
* Disagreement between heads (e.g., with vs without OCR; or two different augmentations).
* MIL concentration (max attention weight across thumbnails too flat).

### Budgeting

Tune thresholds to route ~10–20% of channels to Path B in steady state; apply back‑pressure if queues spike.

---

## 9. Calibration & decisioning

### When

Always after structure steps (projection in Path A, GNN in Path B).

### How

Per‑class temperature scaling or isotonic regression.

### Thresholds

Per‑class operating points; optionally add conformal prediction to provide instance‑wise coverage guarantees.

---

## 10. Semi‑supervised & data‑centric options (Phase 2)

* Consistency regularization (`FixMatch`‑style) with text‑preserving augmentations.
* Agreement filters for pseudo‑labels (e.g., Path‑A head, OCR‑only head, and a zero‑shot `CLIP` prompt head agree within constraints).
* Class rebalancing (threshold curriculum; class‑balanced loss; reweighting).
* Active learning (query 1–3 labels on high‑uncertainty channels).
* Prototype memory (per‑label channel‑embedding prototypes for OOD detection and abstention).

---

## 11. Interpretability & reporting

* **Global view:** show top contributing thumbnails via MIL weights (what defined the channel context).
* **Per‑label view:** show thumbnails that supported each label via label‑wise attention.
* **Text evidence:** surface OCR tokens and their contribution.
* **Path B specifics:** show which `Q‑Former` tokens dominated pooled “concepts”; show GNN neighbor contributions.
* **Audit trail:** for Path A, log constraint projection actions (what was flipped/raised).

---

## 12. Deployment & cost considerations

* **Caching:** Persist per‑thumbnail `CLIP` embeddings for all channels; persist `Q‑Former` tokens only for routed channels (and reuse thereafter).
* **Incremental updates:** Recompute only for new thumbnails; keep bag assembly cheap.
* **Throughput:** Batch thumbnails across channels; the projector/MIL/head are lightweight compared to encoders.
* **Cost controls:** Cap `Path‑B` routing; temporarily tighten gates when load increases; prefer prompt‑free Mode B if latency budgets are tight.

---

## 13. Evaluation plan (high level)

Run channel‑wise and temporal evaluations. Report:

* Effect of Hybrid MIL vs global‑only MIL (expect gains on fine‑grained tags).
* Effect of OCR (expect gains on text‑heavy tags).
* Routing efficiency: % routed, lift on the routed subset with `Q‑Former` + GNN.
* Structure handling: projection (Path A) vs GNN (Path B) on hierarchical metrics.
* Calibration before vs after structure; drift of ECE over time.
* Cost: GPU‑seconds/channel, P95 latency, cache hit‑rate.

---

## 14. Known risks & mitigations

| Risk | Mitigation |
| :--- | :--- |
| Metric inflation via leakage | Channel‑wise & temporal splits; strict de‑duplication by hash. |
| Text noise in OCR | Confidence gating; language‑aware normalization; back‑off to `CLIP` only. |
| Clickbait thumbnails dominate | Diversity pre‑sampling; Top‑k MIL; mild entropy regularization on label attention. |
| Over‑routing to Path B | Tune gates; add back‑pressure; distill `Path‑B` gains back into `Path‑A` head later. |
| Calibration drift | Periodic recalibration; monitor ECE; alarms on degradation. |
| Redundant priors | Keep projection in Path A only, GNN in Path B only. |

---

## 15. Open choices to resolve during implementation

* Encoder variant (`CLIP` size/variant; `SigLIP`/`EVA‑CLIP` trade‑offs).
* OCR stack (speed/accuracy; multilingual coverage).
* Hybrid MIL details (Set Transformer vs attention MIL; whether to orthogonalize $E_l$ to $C_g$).
* Head type (low‑rank bilinear vs FiLM; per‑label MLP only if K is small).
* Inference label mode (`CLIP` text prompts at runtime vs learned queries).
* GNN depth and edge typing (1–2 layers usually sufficient; inhibitory edges vs post‑clamp).
* Routing signals (which subset, target routing rate).
* Calibration method (temperature vs isotonic; need for conformal sets).
* SSL recipe (`FixMatch` hyper‑params; agreement criteria).

---

## Evaluation

### 1. Executive summary

The proposal is one of the clearest, most deliberately cost-aware designs I have seen for “bag-of-thumbnails” channel classification.  It combines (i) frozen, commodity vision encoders, (ii) a carefully factored MIL scheme, (iii) explicit label-graph priors and (iv) dynamic routing that spends GPU budget only when the fast path is unsure.  Most design trade-offs are stated explicitly and sensible.  That said, a few blind spots, hidden complexity costs, and empirical unknowns remain.  Below I walk through each block, highlighting:
• **What is strong / likely to work**
• **What is risky or missing**
• **Concrete recommendations or alternatives**

---

### 2. Problem framing & data

#### Strengths

• Clear articulation of signal types and constraints (no full fine-tuning; calibrated probabilities).
• Hierarchical ontology with mutual-exclusion families is spelled out early, which allows later modules to exploit structure.
• Channel-wise + temporal splits pre-empt the most common leakage mistakes.

#### Concerns / Gaps

1. Sole reliance on thumbnails may leave some channels intrinsically ambiguous (e.g., music labels that reuse generic artwork).  The plan mentions text inside images, but not “title text overlay” which YouTube often keeps as a separate field.
2. No mention of channels with <10 thumbnails (new or inactive).  Bag-size conditioning is needed or they will be over-regularised.
3. DAG depth/width and label cardinality are not specified.  If the graph is >2 000 nodes, several blocks (per-label attention, calibration, GNN) will hit memory limits.

#### Recommendations

• Keep an “escape hatch” feature set that can ingest public non-visual data later (description, handle, topic channel metadata).
• Add bag-size features (or at least mask small bags) so attention scores remain meaningful.
• Finalise ontology size early; if >1 000 nodes, prototype the GNN decoder to confirm it runs within the chosen batch size.

---

### 3. Encoders & representation layer

**Strengths**
• Freezing CLIP and friends is a huge cost win; LoRA or BitFit can be added later if needed.
• OCR gating by confidence + language is practical (prevents garbage tokens).
• BLIP-2 Q-Former tokens without caption generation is elegant: you get richer “concept” vectors without calling a large LLM.

#### Risks

1. OCR will still miss stylised fonts, oblique angles, and languages with poor recognition models (Thai, Arabic).  This will bias the classifier toward English-centric tags.
2. Q-Former tokens are 32–64 vectors per image.  Pooling them label-agnostically before MIL forfeits some of their compositional power.
3. The “small MLP” that merges image, OCR, and Q-Former modalities can become a silent performance bottleneck if you run it for every thumbnail at inference (80–120 ms on A100 for 128 imgs × 64 dims × 3 modalities if naïvely implemented).

#### Recommendations

• Add a synthetic augmentation stage that renders hard-to-OCR scripts (e.g., Han, Devanagari) so the OCR confidence calibration is not brittle.
• Benchmark a late-fusion variant where Q-Former tokens are left untouched and only attended to in the label-wise branch; may give +1–2 pt macro-F1 for negligible cost.
• Fuse modalities with 1×1 convolutions or linear layers in FP16 and pack batches aggressively; this keeps the tiny projector truly cheap.

---

### 4. Hybrid MIL aggregation

#### Strengths

• Dual branches (global style vector g, label-specific eₗ) reproduce the intuition that “this looks like a gaming channel overall, but *that* specific screenshot shows a sports game”.
• Prompt-based vs learned label queries is a nice axis for ablation and speed trade-off.

#### Risks / Open questions

1. Orthogonalising eₗ to g is non-trivial; simple feature Gram-Schmidt often degrades accuracy.
2. Label-wise attention over 128 thumbnails × 1 000 labels = 128 k attention scores.  That is fine on GPU but blows up on CPU if you ever want cheap batch scoring.
3. No explicit diversity constraint: MIL could still lock onto “clickbait faces” repeated across thumbnails and ignore rare but decisive evidence.

#### Recommendations

• Replace hard orthogonalisation with a contrastive loss: push g and eₗ for **negative labels** apart, let positives align.
• Add lightweight Top-k (k=8) pre-selection before label-wise attention.  Reduces compute and forces diversity.
• Include positional encoding of upload time if content drifts seasonally (sports, TV shows).

---

### 5. Classification head

#### Strengths

• Low-rank bilinear or FiLM heads give parameter sharing and scale to large label spaces.
• Soft hierarchy loss is a good idea; it reduces the number of corrections later.

#### Risks

• If exclusivity families are truly “exactly one of N”, BCE/focal is sub-optimal.  A softmax-cross-entropy on that subset trains faster and calibrates better.

#### Recommendations

• Use mixed losses: BCE for free-form labels, softmax-CE for strict exclusivity groups.  Keep gradients consistent by scaling.

---

### 6. Label-structure handling (projection vs GNN)

#### Strengths

• Clear separation: deterministic projection in fast path, learned GNN in heavy path avoids “double counting”.
• Residual message passing respects initial logits.

#### Risks / Complexity

1. Typed inhibitory edges for exclusivity groups inside a single GNN can cause training instability (logits oscillate).
2. GNN latency: 2-layer GAT on 1 000 nodes costs ~0.6 ms, fine; but batching 64 channels jumps to 38 ms unless you sparse-batch properly.

#### Recommendations

• Prototype both CRF and GNN; CRF with pairwise potentials may be simpler and equally effective for small depth DAGs.
• For exclusivity, keep a post-pass argmax clamp instead of inhibitory edges; stabilises training and preserves local calibration.

---

### 7. Routing & uncertainty

#### Strengths

• Uses a diverse feature set (entropy, margin, disagreement, MIL concentration).
• Targets 10–20 % second-pass rate: realistic.

#### Risks

1. Path-A and Path-B heads must be trained jointly or distilled, or their probability spaces will differ, making “lift on routed subset” hard to measure.
2. Back-pressure logic needs careful engineering; queues can grow in bursts on event weekends (e.g., E3, Oscars).

#### Recommendations

• Train Path-B offline, distil its predictions into Path-A on future epochs (iterative hinting).  Reduces routing need over time.
• Log all routing decisions for 30 days; build a small supervised model to predict “would Path-B change the top-k?” and use that as a meta-router.

---

### 8. Calibration & decisioning

#### Strengths

• Calibrating after structure steps is correct; structure violates IID assumptions otherwise.
• Mention of instance-wise conformal sets is forward-thinking.

#### Risks

• Per-class isotonic on thousands of labels is memory-heavy (~4 MB per 1 000 labels).

#### Recommendations

• Use temperature scaling for tail labels; reserve isotonic only for the head (~200) labels with real business impact.
• Periodically re-estimate temperatures on a sliding temporal window to counter drift.

---

### 9. Semi-supervised, interpretability, deployment

All sensible, with one caveat:

• Prototype memory for OOD is promising but may clash with MIL attentions (two separate similarity spaces).  Decide whether prototypes live in g-space or raw CLIP space.

Interpretability spec is excellent; thumbnails + attention heat-maps are exactly what non-ML stakeholders want.

---

### 10. Evaluation plan

#### Strengths

• Breaks down attribution studies (OCR ablation, routing ablation).
• Measures cost alongside accuracy, which matches the project’s “budget first” constraint.

#### Gaps

• Need a hierarchical metric (hF1, or tree-induced precision-recall) to evaluate partial credit when parent predicted but child missed.
• Aggregate long-tail labels separately; micro-F1 hides their behaviour.

---

### 11. Cost realism

A rough, optimistic cost envelope:

Path A
• 128 thumbs × 224² ViT-B/16 CLIP: 4.5 ms/img → 0.58 s
• Projector + MIL + head: ≤60 ms
Total ≈ 0.64 s/channel GPU time

Path B (10 % traffic)
• +BLIP-2 Q-Former (≈25 ms/img, but 32 tokens only) → +0.32 s
• GNN 2-layer: 40 ms
Total ≈ 1.0 s extra per routed channel

Weighted total (10 % route) ≈ 0.74 s/channel.
This is reasonable for offline nightly categorisation but may be tight for real-time dashboard refreshes.

---

### 12. Final verdict

The proposal is impressively thought-through.  The largest technical risks are:

1. **Label-wise MIL compute blow-up** on huge ontologies
2. **OCR multilingual brittleness**
3. **Operational complexity** of routing, caching, recalibrating, and keeping Path-A/Path-B outputs consistent over time.

None are show-stoppers, but they require early prototyping and continuous monitoring.  If those pieces are handled, the architecture should deliver state-of-the-art accuracy-per-dollar for the thumbnail-only setting, with a clear path to incremental quality gains via semi-supervised learning and limited fine-tuning.
