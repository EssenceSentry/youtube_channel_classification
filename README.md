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

---

## 🧭 Module 1: Problem Framing

To formally define the **classification problem** we’re solving, clarify the nature of the input and output, and establish the **design constraints** that guide the system architecture.

### 1.1. The Task: Channel-Level Classification from Thumbnails

We aim to classify **entire YouTube channels**, not individual videos or thumbnails.

#### Input

A **variable-sized bag of thumbnails** from one YouTube channel.

* Each channel may have 20–128 thumbnails (configurable).

* No access to video content or titles; only thumbnails are used.

* Some thumbnails contain **text**, others are purely visual.

#### Output

A **hierarchical, multi-label tag set** drawn from a curated label ontology.

* Each channel can have multiple active tags (e.g., `"Gaming"`, `"FPS"`, `"Twitch streamer"`).

* Labels are structured in a **DAG** (e.g., `FPS` → `Gaming`), with:

  * **Parent/child** constraints

  * **Mutual exclusivity groups** (e.g., “primary genre”)

  * **Soft co-occurrence priors**

### 1.2. Why It’s Hard

This is **not image classification** in the conventional sense. The input is not a single image, but a **heterogeneous set of thumbnails**, and the labels are structured, noisy, and sometimes ambiguous.

#### Key challenges

* Channels evolve over time: **concept drift**

* Thumbnail content is **varied and stylistic**, not always informative

* Visual concepts may require **textual disambiguation**

* Label ontology contains **dependencies and exceptions**

* Inference must be **cost-aware**: avoid expensive models unless necessary

### 1.3. What Signals Are Available?

YouTube thumbnails encode multiple weak signals that can be fused to infer channel identity:

| Signal Type | Description | Example Tags Impacted |
| --- | --- | --- |
| **Visual layout / style** | Dominant palette, font choice, image arrangement | `"Beauty"`, `"ASMR"`, `"Vlog"` |
| **Objects and UI elements** | Faces, HUDs, products, tools, etc. | `"FPS"`, `"Makeup"`, `"Minecraft"` |
| **Embedded text (OCR)** | Episode numbers, acronyms, slogans, memes (often multilingual) | `"Lecture"`, `"Let's Play"`, `"GRWM"` |
| **Temporal drift** | Channels may shift genres, rebrand, or add new series | Labels should reflect current state only |

The architecture must flexibly accommodate **multiple modalities** without relying on fragile assumptions.

### 1.4. Constraints and Goals

The system must optimize along four axes:

#### 🔌 Constraint: **Frozen Encoders**

* No full fine-tuning of large vision models (e.g., CLIP, BLIP).

* Only **small trainable heads** are permitted.

> Rationale: enables deployment in resource-constrained settings.

#### ⚖️ Goal: **High Accuracy & Calibration**

* Predict the correct tags.

* Probabilities must be meaningful (for routing, thresholds, abstention).

* Performance must hold across frequent and rare labels.

#### 🔍 Goal: **Interpretability**

* Must be able to explain:

  * Which thumbnails contributed to the prediction?

  * Which signals (text, layout, object) drove a decision?

> This is key in editorial workflows or to debug misclassifications.

#### 🧩 Goal: **Modularity & Extensibility**

* Each system component should be swappable.

* Easy to:

  * Add a new encoder or modality (e.g., ASR transcript later)

  * Adjust label ontology

  * Route only select examples through expensive paths

#### 💰 Goal: **Cost-Aware Inference**

* Fast path must handle the majority of cases.

* Heavy path (BLIP-2 + Q-Former + GNN) used sparingly.

* Must support budget constraints and adaptive gating.

### 🔚 Summary

We’re solving a **hierarchical, multi-label classification** problem at the **channel level**, using **only thumbnails** as input. The system must:

* Handle structured labels and variable input size

* Extract and fuse weak signals from visual and textual features

* Optimize for cost, modularity, and interpretability

* Respect constraints on model size and inference time

## 🧩 Module 2: Data & Label Ontology

To define the **label ontology** used for training and evaluation, and describe how to construct and split the dataset for principled learning and robust generalization.

### 2.1. What Is a Label Ontology?

Our label space is **not flat**. It is a **Directed Acyclic Graph (DAG)** of concepts that describe YouTube channels, with explicit **logical and statistical relationships**.

#### The Ontology Includes

| Relation Type | Description | Example |
| --- | --- | --- |
| **Parent/Child** | If a child label is active, its parent must also be active | `"FPS"` → `"Gaming"` |
| **Exclusivity Groups** | Mutually exclusive labels; only one (or top-m) can be selected | `"Primary genre"` group: `"Beauty"`, `"Tech"`, `"Fitness"` |
| **Correlation Edges** | Labels that frequently co-occur; optional soft priors | `"Anime"` ↔ `"Japanese Music"` |

This structure enables better generalization, inference-time correction, and downstream organization.

### 2.2. Ontology Design Principles

A good ontology should be:

* **Hierarchical**, but not strictly tree-structured (DAG allows reuse)

* **Sparse**, to avoid labeling fatigue and overfitting

* **Interpretable**, with natural language names and definitions

* **Balanced**, in terms of class support (where possible)

* **Modular**, so that branches can be refined later

#### Example Subgraph

```nginx
Entertainment
├── Gaming
│   ├── FPS
│   └── Minecraft
├── Beauty
│   └── GRWM
├── Education
│   ├── STEM
│   └── Lecture
```

### 2.3. Dataset Construction

Each datapoint is a **YouTube channel**, represented by:

* A fixed-size **bag of thumbnails** (e.g., 64–128)

* Associated **multi-label ground truth** (subset of ontology)

You must choose how to collect and persist this data for training and inference.

#### A. Thumbnail Sampling

* Sample **recent N thumbnails** (chronological cutoff to avoid drift leakage)

* Optionally **diversify** with k-means over visual embeddings or DPP

* Normalize sizes, apply OCR (if used), store content hashes

#### B. Feature Storage

For each thumbnail, store:

| Feature | Format | Notes |
| --- | --- | --- |
| Image | JPEG or PNG | Original or resized |
| Hash | SHA256 or perceptual | For de-duplication, caching |
| CLIP embedding | Float32, shape \[d\] | Precompute from frozen encoder |
| OCR tokens | List of (text, confidence, language) | Optional |
| Q-former tokens | Only for Path B | Save if routed |

### 2.4. Evaluation Splits

#### A. Channel-Wise Splits

To avoid data leakage:

* Ensure **no channel appears in both train and test**.

* Use hash-based partitioning or stratified sampling across label distributions.

> Even one thumbnail overlap can leak strong style information.

#### B. Temporal Splits (for drift evaluation)

Channels **evolve over time**: new themes, new formats.

To simulate deployment:

* Train on data up to time $T$

* Test on data after time $T$

✅ Use release dates of thumbnails or video upload dates to enforce splits.

### 2.5. Label Normalization

Normalize label formats and aliases:

* Map synonyms: `"GRWM"` ↔ `"Get Ready With Me"`

* Normalize capitalization, spacing, plural/singular

* Standardize multilingual variants (e.g., `"Clase"` ↔ `"Lecture"`)

✅ Helps with prompt-based evidence and text-based heads.

### 2.6. Practical Tips

* Cap thumbnails per channel to **64–128**: balance between cost and diversity

* Store all **content hashes** to avoid leakage via duplication

* Maintain a **separate validation split** for calibration and threshold tuning

* For long-tail labels, consider **manual inspection** or weak supervision (to be discussed in Module 10)

### 🔚 Summary

| Component | Purpose |
| --- | --- |
| Label DAG | Define relationships between tags |
| Parent/child | Enforce structural logic |
| Exclusivity groups | Avoid incompatible labels |
| Correlation edges | Encode weak priors |
| Channel-wise split | Prevent style leakage |
| Temporal split | Measure robustness to content drift |
| Thumbnail cap | Bound compute and cache cost |

## 🏗 Module 3: High-Level Architecture (Two Paths)

To understand the **modular, two-path architecture** that enables efficient, scalable, and interpretable channel classification. This module outlines the rationale behind the separation of fast and heavy inference paths and previews the components each path includes.

### 3.1. Architectural Rationale

The core idea:  
**Don’t spend full compute on every channel.**

Instead, we define two paths:

| Path | Purpose | Cost | Components |
| --- | --- | --- | --- |
| A | Default, fast path | Low | Frozen CLIP + Hybrid MIL + constraint projection |
| B | Escalation path for hard cases | Higher | BLIP-2 + Q-Former + GNN decoder |

#### Why Two Paths?

* **Most channels are easy**: well-structured, obvious genre/style.

* Some are **ambiguous**, **multimodal**, or **drifting**: need stronger semantic modeling.

* Using expensive models (like BLIP‑2 + GNN) only for uncertain cases yields **large speedups with minimal performance loss**.

### 3.2. Path A: Fast Inference Path

This is the **default path** for all channels. It is fast, interpretable, and handles the majority of cases.

#### Components

1. **Frozen CLIP Image Encoder**

    * Produces one embedding per thumbnail

2. **Optional OCR**

    * Provides additional textual features

3. **Per-Thumbnail Projection**

    * Fuses modalities into a fixed-dim vector

4. **Hybrid MIL**

    * Aggregates global context vector $c$ and label-wise evidence vectors $s_k$

5. **Compact Classifier Head**

    * Produces logits for each label

6. **Constraint Projection**

    * Enforces label structure (e.g., exclusivity, hierarchy)

7. **Post-hoc Calibration**

    * Ensures interpretable probabilities

✅ Fast.  
✅ Deployable on standard hardware.  
✅ Fully interpretable.

### 3.3. Path B: Heavy Escalation Path

This path is used **only when Path A is uncertain** (see Module 8). It applies stronger modeling at the cost of inference latency.

#### Components

1. **BLIP‑2 Image Encoder**

    * Extracts rich visual features

2. **Q‑Former**

    * Produces compact “concept tokens” (without generating captions)

3. **Token Pooling**

    * Converts Q‑Former outputs to a per-thumbnail vector

4. **Projection + MIL**

    * Same hybrid aggregation as Path A

5. **Graph Neural Network (GNN) Decoder**

    * Refines logits using the label DAG

6. **Post-GNN Calibration**

    * Improves probabilistic reliability

✅ High accuracy on ambiguous/multilabel cases.  
✅ Captures inter-label dependencies more effectively.  
❌ Higher compute cost. Only use when needed.

### 3.4. Design Discipline: No Redundant Priors

To avoid double-counting structural constraints:

| Rule | Path A | Path B |
| --- | --- | --- |
| Apply constraint projection | ✅ Yes | ❌ No |
| Use GNN decoder | ❌ No | ✅ Yes |
| Calibrate after structure | ✅ Yes | ✅ Yes |

### 3.5. Execution Flow (Overview)

```text
[Bag of Thumbnails]
       ↓
[CLIP + OCR + Projection]
       ↓
[Hybrid MIL Aggregation]
       ↓
[Classifier Head]
       ↓
[Routing Decision?]
       ├── No → Path A: Constraint Projection → Calibration → Output
       └── Yes → Path B: BLIP‑2 + Q‑Former → MIL → GNN Decoder → Calibration → Output
```

### 3.6. System-Level Benefits

| Design Feature | Benefit |
| --- | --- |
| Modular paths | Independent evolution and benchmarking |
| Frozen encoders | Easy deployment and reproducibility |
| Cost-aware routing | Efficient use of inference budget |
| Structure handling | Better accuracy and consistency |
| Shared projection + MIL | Encourages architectural reuse |

### 🔚 Summary

| Feature | Path A | Path B |
| --- | --- | --- |
| Encoder | CLIP (frozen) | CLIP + BLIP-2 + Q‑Former |
| Aggregation | Hybrid MIL | Hybrid MIL |
| Structural reasoning | Constraint projection | GNN decoder |
| Calibration | After projection | After GNN |
| Use case | Fast, confident predictions | Hard, uncertain predictions |

## 📦 Module 4: Representation Layer & Frozen Encoders

### 4.1. Introduction to the Representation Layer

In our architecture, the representation layer serves as the **first point of feature extraction**, transforming raw images (and optionally OCR text) into a structured latent space.

We avoid fine-tuning large encoders due to compute and cost constraints. Instead, we rely on **frozen pre-trained models**, especially CLIP and BLIP‑2, and use a small trainable MLP to project embeddings into a unified feature space.

### 4.2. Vision Encoder: CLIP

#### 📌 Core Idea

Use a **frozen CLIP image encoder** (typically ViT-B/16 or ViT-L/14) to transform thumbnails into rich visual embeddings.

```python
from transformers import CLIPProcessor, CLIPModel
import torch
from PIL import Image

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")

inputs = processor(images=image, return_tensors="pt")
with torch.no_grad():
    image_embeds = model.get_image_features(**inputs)
```

#### ✅ Why CLIP?

* Trained on image–text pairs, so it encodes **semantic concepts**, not just pixels.

* Robust to layout, style, and context shifts.

* Easily extendable via text embeddings (used later in label-wise attention).

#### ⚖️ Alternatives

| Encoder | Pros | Cons |
| --- | --- | --- |
| **SigLIP** | Similar to CLIP but with better contrastive learning | Less widely adopted |
| **EVA-CLIP** | Stronger on accuracy, especially large models | More resource-intensive |
| **OpenCLIP** | Faster variants of CLIP | Slight drop in semantic quality |

### 4.3. Optional Text Signal: OCR

Some labels (e.g., “Lecture 1”, “GRWM”, or game names) are easier to detect via **text embedded in the thumbnail**.

#### 🔧 Options

* **Tesseract** (with language models)

* **TrOCR** (Transformer-based OCR, HuggingFace)

* **Donut** (OCR-free document understanding model)

#### 💡 Gating Strategy

Use OCR only when:

* Detected text has **high confidence**,

* Language is supported,

* Text adds clear signal (e.g., channel is educational or game-focused).

#### 🔍 Example (Tesseract with confidence)

```python
import pytesseract
from PIL import Image

ocr_result = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
filtered_tokens = [word for word, conf in zip(ocr_result["text"], ocr_result["conf"]) if int(conf) > 80]
```

#### Trade-off

Text can disambiguate subtle categories but may introduce noise. Always consider fallback to pure vision if OCR is low-confidence or multilingual text is poorly parsed.

### 4.4. BLIP-2 Q‑Former Tokens (Path B only)

BLIP‑2 introduces a **Q‑Former**, which distills relevant information into **compact concept tokens** without requiring caption generation.

#### 🔹 What is a Q‑Former?

* A set of trainable queries attends to the frozen vision encoder’s features.

* Produces a set of **token-level embeddings** that summarize the image content.

```python
from transformers import Blip2Processor, Blip2Model

processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
model = Blip2Model.from_pretrained("Salesforce/blip2-opt-2.7b", device_map="auto")

inputs = processor(images=image, return_tensors="pt")
with torch.no_grad():
    q_tokens = model.vision_model(**inputs).last_hidden_state
```

Use attention-pooling over these tokens to summarize them for MIL input.

#### ❌ Why we don’t use captions

* Generation incurs cost and latency.

* Captions may hallucinate non-existent content.

* Hard to integrate in a pipeline without human validation.

#### ✅ Why Q-Former tokens?

* Semantically rich.

* Compact.

* Easily pooled or fused.

### 4.5. Per-Thumbnail Projection

All available modalities (CLIP, OCR, Q-Former) must be fused into a **shared, fixed-dim representation** per thumbnail.

#### 🎯 Design Constraints

* Small MLP (regularized)

* Avoid overfitting

* No label information here (fully agnostic projection)

```python
import torch.nn as nn

class ThumbnailProjector(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Linear(512, out_dim)
        )
    
    def forward(self, x):
        return self.mlp(x)
```

#### 🔄 Pooling for Q-Former

Use attentive pooling if Q-Former provides multiple tokens:

```python
## Simple attention pooling over Q-former tokens
weights = attention_head(q_tokens)  # shape: [n_tokens]
pooled = (weights.unsqueeze(-1) * q_tokens).sum(dim=1)
```

### 4.6. Optional Explorations and Exercises

* 🔬 Compare CLIP and SigLIP embeddings on a subset of thumbnails.

* 🧪 Visualize OCR confidence distribution and build a gating threshold.

* 📊 Use t-SNE to explore embedding space before/after projection.

* 🧠 Implement and compare attentive pooling vs. mean pooling on Q-former tokens.

### 🔚 Summary

| Component | Purpose | Frozen? | Notes |
| --- | --- | --- | --- |
| CLIP | General visual features | ✅ | All paths |
| OCR | Text detection | ✅ | Optional |
| Q-Former | Conceptual features | ✅ | Path B only |
| MLP Projector | Embed fusion | ❌ | Trained with MIL |

The representation layer is the **foundation of all downstream logic**. Careful preprocessing, thoughtful selection of encoders, and minimal but principled projection mechanisms ensure **signal fidelity without incurring excessive compute cost**.

### Per-Thumbnail Projector

The **per-thumbnail projector** is a **small trainable neural network**, typically a multi-layer perceptron (MLP), and **it is trained end-to-end** as part of the full classification pipeline. It plays a critical role in:

* **Fusing multimodal signals** (e.g., CLIP image embedding, OCR features, Q-former pooled embeddings),

* **Projecting them into a common latent space** of fixed dimensionality,

* Ensuring that the resulting representation is compact, differentiable, and useful for downstream aggregation and classification.

#### 🔧 Why it’s necessary

You may receive heterogeneous inputs:

* A 768-dim CLIP embedding (ViT-B/16),

* A variable-length OCR token vector (e.g., via average-pooling or a separate text encoder),

* A 256×N tensor from Q-Former tokens (pooled into a single vector).

These all need to be:

1. **Mapped into a uniform representation** (e.g., a 512-dim latent vector),

2. **Combined in a way that preserves the relevant semantic information**.

The MLP projector performs this transformation and fusion.

#### 🧠 Training

Yes, the projector is **trained alongside the MIL heads and classifier**, using standard backpropagation from the loss at the classification head. You **do not** freeze it.

Its parameters are updated via gradients flowing through:

```bash
[Raw thumbnail + OCR + Q-former] → projector → thumbnail representation e_i → MIL → classification head → loss
```

#### 🔍 Example: Implementation Sketch

```python
import torch.nn as nn

class MultimodalProjector(nn.Module):
    def __init__(self, clip_dim=768, ocr_dim=256, qformer_dim=256, out_dim=512):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(clip_dim + ocr_dim + qformer_dim, 512),
            nn.ReLU(),
            nn.Linear(512, out_dim)
        )

    def forward(self, clip_emb, ocr_emb, q_emb):
        x = torch.cat([clip_emb, ocr_emb, q_emb], dim=-1)
        return self.fc(x)
```

If a modality is missing (e.g., no OCR), use zero-padding or dropout-style gating.

#### 🧩 Alternatives (optional exploration)

* Use **modality-specific encoders + late fusion** via attention or FiLM.

* Fuse only CLIP and Q-former when OCR is unavailable.

* Add **modality dropout** during training to simulate partial inputs.

#### 📌 Summary

| Aspect | Value |
| --- | --- |
| Is it trainable? | ✅ Yes |
| Learns from scratch? | ✅ Typically, no pretraining |
| Why it's needed | Fuse and normalize modalities |
| Typical size | 1–2 layer MLP (lightweight) |
| Freezing? | ❌ Always trainable |

### Embedding OCR Outputs

Excellent observation—and yes, you’re absolutely right: if **OCR outputs are embedded into fixed-length vectors using a text encoder**, then the input dimensionality becomes fixed and deterministic. This opens the door to **alternative, non-learned fusion methods** or **learned mechanisms other than an MLP**.

Let’s break down the design space.

#### ✅ Assumption

All modalities (e.g., CLIP image embedding, OCR text embedding, Q-former pooled vector) have:

* **Fixed dimensionality**, e.g. 768-dim each.

* **One vector per thumbnail**, already pooled (so no attention map or variable-length tokens).

#### 🔀 Alternative Fusion Mechanisms

##### 1\. **Concatenation + MLP** (baseline approach)

Still strong, but requires training.

```text
[x_clip | x_ocr | x_qformer] → MLP → e_i
```

**Pros:** Simple, expressive.  
**Cons:** Adds parameters and requires gradient updates.

##### 2\. **Concatenation + Linear Projection** (shallow)

A **single-layer projection** without nonlinearity.

```python
projector = nn.Linear(clip_dim + ocr_dim + qformer_dim, out_dim)
```

**Pros:** Extremely lightweight.  
**Cons:** May underfit if nonlinear relationships matter.

##### 3\. **Weighted Sum (Static Weights)**

Compute the final vector as:

$$
e_i = w_1 \cdot x_\text{clip} + w_2 \cdot x_\text{ocr} + w_3 \cdot x_\text{qformer}
$$

with predefined weights (e.g., `[0.6, 0.2, 0.2]`).

**Pros:** No training required. Transparent.  
**Cons:** Ignores channel-specific variation in modality informativeness.

##### 4\. **Weighted Sum (Learned Scalar Weights)**

Use learnable scalar weights per modality:

$$
e_i = \alpha_1 x_\text{clip} + \alpha_2 x_\text{ocr} + \alpha_3 x_\text{qformer}
$$

with softmax constraints:

$$
\alpha_k = \frac{\exp(a_k)}{\sum_j \exp(a_j)}
$$

This can be implemented with 3 learnable scalars and softmax.

```python
alphas = nn.Parameter(torch.ones(3))  # Initialized equally
```

**Pros:** Interpretable, adaptive.  
**Cons:** Still requires training, and may underperform with redundant modalities.

##### 5\. **Gated Fusion (FiLM or Sigmoid Gates)**

Compute gates dynamically:

$$
g_k = \sigma(W_k x_k) \quad\text{then}\quad e_i = \sum_k g_k \cdot x_k
$$

This allows each modality to be modulated by its own "confidence" gate.

**Pros:** Dynamic per-example weighting.  
**Cons:** Adds learnable parameters and mild complexity.

##### 6\. **Attention over Modalities**

Treat each modality embedding as a “token”, and compute attention weights over them.

$$
e_i = \sum_k \text{softmax}(q^\top x_k) \cdot x_k
$$

Where $q$ is a learned query (or the average of all $x_k$).

```python
query = nn.Parameter(torch.randn(d_model))
scores = torch.einsum("d,md->m", query, stacked_modalities)
```

**Pros:** Flexible, extensible to more modalities.  
**Cons:** Slightly heavier, though still manageable.

#### 🧠 Takeaways

| Method | Training? | Params | Adaptive? | Good default? |
| --- | --- | --- | --- | --- |
| MLP | ✅ | High | ✅ | ✅ |
| Linear layer | ✅ | Low | ✅ | Possibly |
| Static weighted sum | ❌ | None | ❌ | ❌ |
| Learned scalar weights | ✅ | 3 | ✅ | ✅ |
| Gated fusion | ✅ | Low | ✅ | Yes, if data-rich |
| Attention fusion | ✅ | Medium | ✅ | Yes |

#### 🔄 Implementation Suggestion

If you want to reduce trainable components:

* Use **text embedding for OCR** (e.g., average pooled BERT/CLIP of OCR tokens).

* Fuse using either:

  * **Learned scalar weights**, if you want light training;

  * **Attention over modalities**, if you want flexibility;

  * Or **skip fusion entirely** and treat each modality separately in a multi-stream MIL.

## 📦 Module 5: Aggregation & Evidence (Hybrid MIL)

### 5.1. Introduction to Multiple Instance Learning (MIL)

**Multiple Instance Learning (MIL)** is a framework in which a set of instances (e.g., thumbnails) are labeled as positive or negative, but only the **bag** of instances (e.g., a channel) has a label, not the individual instances. The goal is to infer the label of the whole bag based on information extracted from its instances.

In our case, we treat each **channel** as a **bag** of **thumbnails**. Each thumbnail contributes to the **channel's label** through **MIL aggregation**, providing both **global style context** (i.e., the overall "vibe" of the channel) and **label-specific evidence** (i.e., the specific evidence for each class).

### 5.2. Global Style Context (Label-Agnostic MIL)

The first step in the MIL process is to capture the **global style** of the channel by aggregating information from the thumbnails. This is a **label-agnostic** step because we are simply capturing the overall appearance of the channel, not related to any particular label (e.g., gaming, beauty).

#### 🎯 Method: Attention Pooling over Thumbnails

For each **channel** (bag of thumbnails), we aggregate the individual **thumbnail embeddings** (e.g., CLIP embeddings, OCR, Q-former tokens) by using **attention pooling**. The goal is to create a **single vector** $c$ that summarizes the overall channel style.

##### Example (Simple Attention Pooling)

```python
import torch
import torch.nn as nn

class MILAggregator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(MILAggregator, self).__init__()
        self.attn = nn.Linear(input_dim, 1)
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, thumbnails):
        # thumbnails: batch_size x n_thumbnails x embedding_dim
        attention_scores = torch.softmax(self.attn(thumbnails), dim=1)
        weighted_thumbnails = attention_scores * thumbnails
        aggregated_embedding = weighted_thumbnails.sum(dim=1)  # Sum over thumbnails
        return self.fc(aggregated_embedding)
```

**Pros:**

* Helps capture the dominant visual style and content of the entire channel.

* Focuses on relevant thumbnails based on their contribution to the overall channel representation.

**Alternative Techniques:**

* **DeepSets**: Apply summation or mean pooling over thumbnails, ensuring the aggregation is order-invariant.

* **Set Transformer**: A more advanced aggregation technique that uses attention across sets to improve performance over traditional pooling.

### 5.3. Label-Wise Evidence Extraction

Once the **global style context** has been captured, we turn our attention to the **label-specific evidence** for each label in the channel's hierarchy. For each **label** (e.g., "Beauty", "FPS games"), we need to gather **evidence** that helps the model decide how likely the channel is associated with this label.

#### 🎯 Method 1: Prompt-Based Evidence (Mode A)

In **Mode A**, we use the **CLIP text embeddings** of each label (e.g., “Beauty”, “FPS”) as **queries** to attend over the thumbnails. This allows the model to leverage label-specific language (e.g., "makeup tutorial", "action games") to guide the attention towards relevant thumbnails.

```python
def label_wise_attention_mode_a(thumbnails, label_embeddings):
    # thumbnails: batch_size x n_thumbnails x embedding_dim
    # label_embeddings: n_labels x embedding_dim
    attention_scores = torch.matmul(thumbnails, label_embeddings.T)  # Compute cosine similarity
    attention_weights = torch.softmax(attention_scores, dim=1)  # Normalize attention across thumbnails
    label_evidence = torch.matmul(attention_weights, thumbnails)  # Aggregate evidence for each label
    return label_evidence
```

**Pros:**

* **Interpretability**: Direct relationship between the label and the evidence from thumbnails.

* Extensible: Can easily add new labels by querying new text embeddings.

**Cons:**

* Requires access to a good set of text embeddings for each label.

* Computational overhead of querying CLIP each time.

#### 🎯 Method 2: Learned Label Queries (Mode B)

In **Mode B**, instead of querying CLIP text embeddings, we use **learned label-specific queries** that are initialized from CLIP text embeddings but are then **trained** as parameters. This avoids the need to compute text embeddings at inference time and can be faster, but at the cost of flexibility and interpretability.

```python
class LearnedQueryAttention(nn.Module):
    def __init__(self, n_labels, embedding_dim):
        super(LearnedQueryAttention, self).__init__()
        # Learnable label queries
        self.label_queries = nn.Parameter(torch.randn(n_labels, embedding_dim))

    def forward(self, thumbnails):
        # thumbnails: batch_size x n_thumbnails x embedding_dim
        attention_scores = torch.matmul(thumbnails, self.label_queries.T)
        attention_weights = torch.softmax(attention_scores, dim=1)
        label_evidence = torch.matmul(attention_weights, thumbnails)
        return label_evidence
```

**Pros:**

* **Speed**: Avoids runtime text encoding (fast inference).

* **Adaptable**: Trains on data, potentially improving model performance for rare or niche labels.

**Cons:**

* **Less interpretable**: No direct mapping between label embeddings and attention behavior.

* **Limited flexibility**: Cannot add new labels at inference time without retraining.

### 5.4. Complementarity between Global and Label-Specific Evidence

One of the main challenges is ensuring that the global style context (capturing the "vibe" of the channel) and the label-specific evidence (capturing the category-specific content) complement each other, rather than being redundant.

We can **orthogonalize** the two types of evidence, ensuring that they represent complementary information. This could involve regularizing the attention weights or using strategies like **entropy regularization** on the label-wise attention to encourage sparse representations.

```python
class ComplementaryAggregation(nn.Module):
    def __init__(self, input_dim):
        super(ComplementaryAggregation, self).__init__()
        self.attn = nn.Linear(input_dim, 1)

    def forward(self, global_context, label_evidence):
        # Regularize attention to avoid overlap
        entropy_regularization = -torch.sum(label_evidence * torch.log(label_evidence + 1e-6), dim=-1)
        complementary_attention = self.attn(global_context) + entropy_regularization
        return complementary_attention
```

#### Key Goals of Complementarity

* Ensure that **global context** helps establish the general genre/style of the channel, while **label-wise evidence** focuses on identifying specific content for each label.

* **Regularize overlap** to minimize redundancy in the features.

### 5.5. Alternatives and Extensions

Here are a few **optional techniques** that could improve MIL aggregation in future iterations:

* **DeepSets** or **Set Transformers**: For more sophisticated aggregation of thumbnails and label evidence.

* **Top-K MIL**: Instead of considering all thumbnails, aggregate only the top-K most informative thumbnails based on attention scores.

* **Diversity Pre-sampling (DPP)**: A strategy to pick diverse thumbnails for attention rather than focusing on similar ones.

### 🔚 Summary

| Component | Purpose | Method |
| --- | --- | --- |
| **Global Context (MIL)** | Aggregate evidence from thumbnails for channel vibe | Attention pooling |
| **Label-Wise Evidence (Mode A)** | Use CLIP text embeddings to attend over thumbnails | Cosine similarity, softmax |
| **Label-Wise Evidence (Mode B)** | Learnable label queries for evidence extraction | Learned queries, softmax |
| **Complementary Evidence** | Regularize the interaction between global and label evidence | Orthogonalization, entropy |

#### 🔄 Optional Exercises

1. **Compare different attention mechanisms** (softmax vs. learned queries) for label-wise evidence.

2. **Experiment with Set Transformer** as a more advanced aggregation technique.

3. **Visualize** the importance of each thumbnail for the global channel context using attention weights.

### 5.5. Alternatives and Extensions to Hybrid MIL

While our baseline MIL design uses **attention pooling for global context** and **label-specific attention for evidence extraction**, there are more advanced—and sometimes more efficient—methods worth considering. These alternatives can improve robustness, interpretability, or generalization, especially under conditions like few-shot learning, heavy class imbalance, or noisy data (e.g., clickbait thumbnails).

#### 🌀 A. DeepSets

**DeepSets** is a permutation-invariant neural architecture for set processing.

$$
e_{\text{set}} = \rho\left( \sum_i \phi(x_i) \right)
$$

* $\phi$ transforms each thumbnail.

* $\rho$ aggregates the result (e.g., an MLP or identity).

**Usage:**  
Can replace the global MIL attention step with a parameterized but order-invariant alternative.

**Pros:**

* Strong theoretical guarantees.

* Simple and lightweight.

* Avoids overfitting to thumbnail order or structure.

**Cons:**

* Ignores thumbnail importance unless modified with learnable weighting.

#### 🧠 B. Set Transformer

A more expressive set-based model, **Set Transformer** uses self-attention to process unordered sets of instances while maintaining permutation invariance.

**Architecture:**

* Self-attention + feed-forward layers.

* Uses **induced attention blocks** to limit quadratic cost.

**Use Case:**  
Can replace MIL’s attention mechanism for global or label-specific evidence.

**Pros:**

* Learns rich inter-thumbnail dependencies.

* More flexible than DeepSets.

**Cons:**

* Heavier computationally.

* Harder to interpret.

* May overfit if thumbnails are noisy or redundant.

#### 🔝 C. Top-K MIL

Rather than aggregate over all thumbnails, **Top-K MIL** selects the top-K thumbnails per label (or for global context) based on attention scores.

$$
e_k = \frac{1}{K} \sum_{i \in \text{TopK}(\alpha)} x_i
$$

**Usage:**

* Reduces the influence of irrelevant thumbnails.

* Makes training and inference more efficient.

**Pros:**

* Simple.

* Robust to noisy or uninformative thumbnails (e.g., clickbait).

**Cons:**

* Loses signal diversity.

* Requires tuning $K$.

#### 🎲 D. Diversity Sampling (DPP or k-Center)

If thumbnails are highly redundant (e.g., near-duplicate templates), even attention pooling or Top-K may not help. Instead, **diversity-based sampling** ensures that the selected thumbnails span the underlying content modes.

##### Methods

* **k-Center Greedy**: Select K thumbnails to cover embedding space with minimal radius.

* **DPP (Determinantal Point Process)**: Probabilistically selects a diverse subset by maximizing determinant of kernel matrix.

**Pros:**

* Improves representational coverage.

* Useful for long-tailed or multi-theme channels.

**Cons:**

* Adds preprocessing cost.

* DPP is hard to scale without approximations.

#### 🧩 E. Max-Pooling

A non-parametric, simple baseline: take the **maximum** across thumbnails along each embedding dimension.

$$
e = \max_i x_i
$$

**Pros:**

* Extremely fast and robust.

* No parameters, no tuning.

**Cons:**

* Crude; captures only strongest activations.

* Easy to game (e.g., thumbnails with bright colors).

#### Summary Table

| Method | Trainable? | Robust to Noise | Adaptive? | Notes |
| --- | --- | --- | --- | --- |
| Attention Pooling | ✅ | Medium | ✅ | Default choice; interpretable |
| DeepSets | ✅ | Medium | ❌ | Simple, order-invariant |
| Set Transformer | ✅✅ | High | ✅✅ | Expressive; computationally expensive |
| Top-K MIL | ❌ (logic) | High | ❌ | Needs K tuning; interpretable |
| Diversity Sampling | ❌ | High | ❌ | Good preprocessing step before MIL |
| Max Pooling | ❌ | Medium | ❌ | Useful baseline or ensemble component |

## 🎯 Module 6: Classification Head

### 6.1. Problem Setup

At this point, we have:

* A **global channel vector** $c \in \mathbb{R}^d$ (from MIL over thumbnail embeddings),

* A set of **label-specific evidence vectors** $s_k \in \mathbb{R}^d$ for each label $k$,

* A need to produce one logit per label:

    $$
    \hat{y}_k = \text{logit}_k = f_k(c, s_k)
    $$

#### Design Constraints

* The head should be **compact**: parameter count ideally scales slowly with number of labels $K$.

* It should exploit **both** global and label-specific representations.

* It should be easily calibrated and interpretable.

### 6.2. Head Design Alternatives

#### A. Low-Rank Bilinear Head

This head **learns an interaction between $c$ and $s_k$** using a shared low-rank bilinear form:

$$
\hat{y}_k = c^\top U V^\top s_k + a_k^\top c + b_k^\top s_k + \text{bias}_k
$$

Where:

* $U, V \in \mathbb{R}^{d \times r}$, with $r \ll d$

* $a_k, b_k \in \mathbb{R}^d$

**Pros:**

* Compact even for large $K$

* Captures interactions between global and local evidence

* Highly expressive

**Cons:**

* Less intuitive than a simple MLP

* Harder to debug

✅ **Recommended when model size or latency is constrained.**

#### B. FiLM-Conditioned Shared MLP

In this design, we reuse a **shared MLP**, but modulate it per label via **FiLM (Feature-wise Linear Modulation)** conditioning on the label embedding.

$$
\text{MLP}_k(x) = \gamma_k \cdot \text{MLP}(x) + \beta_k
$$

Where:

* $x = \text{concat}(c, s_k)$

* $\gamma_k, \beta_k$ are learned per-label scalars or vectors, possibly derived from the label embedding.

**Implementation sketch:**

```python
class FiLMMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.shared_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, gamma, beta):
        out = self.shared_mlp(x)
        return gamma * out + beta
```

**Pros:**

* Weight sharing across labels → smaller model

* Easy to extend to new labels (if label embeddings exist)

* Encourages generalization across classes

**Cons:**

* Slightly more complex to implement

* May underperform for rare or very distinct labels

#### C. Per-Label Shallow MLPs

The simplest approach: one small MLP per label.

$$
\hat{y}_k = \text{MLP}_k\left(\text{concat}(c, s_k)\right)
$$

**Pros:**

* Very expressive

* Easy to understand and tune per label

**Cons:**

* Doesn’t scale well to large label sets

* Prone to overfitting

* High parameter count

✅ Useful as an upper-bound benchmark, or when label set $K$ is small or static.

#### D. Shared Linear Head

Even simpler: one shared linear transformation followed by dot product with each label embedding.

$$
\hat{y}_k = \langle W(c \| s_k), q_k \rangle
$$

**Pros:**

* Extremely compact

* Useful in latency-sensitive settings

**Cons:**

* Underpowered unless label embeddings carry strong semantics

### 6.3. Loss Functions

Since this is a **multi-label** classification task, the standard loss is **binary cross-entropy (BCE)** applied per label:

$$
\mathcal{L}_k = - y_k \log(\hat{p}_k) - (1 - y_k) \log(1 - \hat{p}_k)
$$

Where $\hat{p}_k = \sigma(\hat{y}_k)$.

#### A. Class-Balanced BCE

To deal with label imbalance:

$$
\mathcal{L}_k = - \alpha_k y_k \log(\hat{p}_k) - (1 - \alpha_k)(1 - y_k) \log(1 - \hat{p}_k)
$$

Where $\alpha_k \in [0,1]$ reflects the relative class frequency.

#### B. Focal Loss

To emphasize hard examples (commonly used for long-tail):

$$
\mathcal{L}_k = - \alpha_k (1 - \hat{p}_k)^\gamma y_k \log(\hat{p}_k)
$$

* Set $\gamma = 2$ for strong down-weighting of easy examples.

#### C. Soft Hierarchy Constraints

Encourage consistency with the label DAG (e.g., “child implies parent”) by adding soft penalties:

$$
\mathcal{L}_{\text{hierarchy}} = \sum_{(k \to j)} \max(0, \hat{p}_k - \hat{p}_j)
$$

Only active if a child $k$ has higher probability than its parent $j$.

**Pros:**

* Reduces churn in post-processing (fewer corrections)

* Makes labels more coherent

**Cons:**

* Requires a well-defined hierarchy

✅ Optional, but useful for consistency before GNN/post-projection enforcement.

### 🔚 Summary

| Component | Purpose | Pros | Use When |
| --- | --- | --- | --- |
| Low-rank Bilinear | Compact pairwise interaction | Efficient, expressive | Balanced accuracy/speed |
| FiLM-MLP | Conditional sharing | Extensible, interpretable | Generalizing to new labels |
| Per-label MLPs | Max capacity | Flexible, high accuracy | Few labels or upper-bound |
| Shared linear | Latency-focused | Tiny, simple | Deployment-constrained |
| Class-balanced BCE | Long tail mitigation | Stable training | Always |
| Focal Loss | Hard example emphasis | Avoids easy label domination | Skewed label frequency |
| Soft Hierarchy | Enforce DAG structure | Coherent predictions | With reliable hierarchy |

### 🧪 6.4. Implementation Patterns and Examples

#### 🔢 A. Low-Rank Bilinear Head

We'll define a learnable bilinear interaction between global context $c$ and label-specific evidence $s_k$, with shared matrices $U, V$ and per-label affine terms.

```python
import torch
import torch.nn as nn

class LowRankBilinearHead(nn.Module):
    def __init__(self, input_dim, rank, num_labels):
        super().__init__()
        self.U = nn.Parameter(torch.randn(input_dim, rank))
        self.V = nn.Parameter(torch.randn(input_dim, rank))
        self.bias = nn.Parameter(torch.zeros(num_labels))
        self.linear_c = nn.Linear(input_dim, num_labels)
        self.linear_s = nn.Linear(input_dim, num_labels)

    def forward(self, c, s):
        # c and s: [batch_size, input_dim]
        bilinear = (c @ self.U) * (s @ self.V)  # shape: [batch_size, rank]
        bilinear_out = bilinear.sum(dim=-1)     # shape: [batch_size]

        # Affine terms
        out = bilinear_out + self.linear_c(c) + self.linear_s(s) + self.bias
        return out  # shape: [batch_size, num_labels]
```

✅ Add dropout or layernorm if training is unstable.

#### 🧬 B. FiLM-Conditioned Shared MLP

Let’s implement a shared MLP modulated per label by FiLM conditioning.

```python
class FiLMHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, label_embed_dim, num_labels):
        super().__init__()
        self.shared_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.label_proj = nn.Linear(label_embed_dim, 2 * hidden_dim)
        self.output = nn.Linear(hidden_dim, 1)
        self.num_labels = num_labels

    def forward(self, c, s, label_embeddings):
        # c, s: [batch_size, input_dim]
        x = torch.cat([c, s], dim=-1)  # [batch_size, 2*input_dim]
        h = self.shared_mlp(x)         # [batch_size, hidden_dim]

        # FiLM conditioning per label
        gamma_beta = self.label_proj(label_embeddings)  # [num_labels, 2*hidden_dim]
        gamma, beta = gamma_beta.chunk(2, dim=-1)

        logits = []
        for k in range(self.num_labels):
            modulated = gamma[k] * h + beta[k]
            logits.append(self.output(modulated))  # [batch_size, 1]
        return torch.cat(logits, dim=-1)  # [batch_size, num_labels]
```

✅ Precompute or freeze label embeddings (e.g., CLIP text embeddings).

#### 🧠 C. Per-Label Shallow Heads

Simple and effective for small $K$.

```python
class PerLabelMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_labels):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
            for _ in range(num_labels)
        ])

    def forward(self, c, s):
        x = torch.cat([c, s], dim=-1)  # [batch_size, 2*input_dim]
        logits = torch.cat([head(x) for head in self.heads], dim=-1)
        return logits  # [batch_size, num_labels]
```

✅ Overfits fast if not regularized.

#### 📐 D. Soft Hierarchy Regularization

For any pair $(k, j)$ where $k$ is a child and $j$ is its parent, we add:

$$
\text{penalty}_{k,j} = \max(0, \hat{p}_k - \hat{p}_j)
$$

to the loss. Here's how to compute it:

```python
def soft_hierarchy_penalty(pred_probs, hierarchy_pairs):
    # pred_probs: [batch_size, num_labels] (after sigmoid)
    penalties = []
    for child_idx, parent_idx in hierarchy_pairs:
        diff = pred_probs[:, child_idx] - pred_probs[:, parent_idx]
        penalties.append(torch.relu(diff))
    return torch.stack(penalties, dim=1).mean()
```

**Usage in training loop:**

```python
probs = torch.sigmoid(logits)
hier_penalty = soft_hierarchy_penalty(probs, hierarchy_edges)
loss_total = loss_bce + lambda_hier * hier_penalty
```

✅ Use `lambda_hier ≈ 0.1–0.3` as a good starting point.

#### ⚖️ E. Focal Loss (per-label)

Standard implementation:

```python
def focal_loss(logits, targets, gamma=2.0, alpha=None):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    probs = torch.sigmoid(logits)
    pt = torch.where(targets == 1, probs, 1 - probs)
    loss = (1 - pt) ** gamma * bce
    if alpha is not None:
        loss = alpha * loss
    return loss.mean()
```

✅ Use when long-tail distribution is severe.

#### 🧪 Optional: Compare Heads Empirically

Construct a notebook where the user:

* Trains each of the heads on a small sample of the dataset.

* Logs validation accuracy, ROC-AUC, calibration, and parameter count.

* Compares performance vs. interpretability trade-offs.

## 🧭 Module 7: Label Structure Handling

To integrate domain knowledge about the relationships between labels—such as parent/child hierarchies, exclusivity, and correlations—into the classification process. This improves **accuracy**, **consistency**, and **interpretability**, especially under weak supervision or long-tail data regimes.

We’ll cover both:

* **Path A:** Deterministic constraint projection after logits.

* **Path B:** Learned structure using a Graph Neural Network (GNN) over the label graph.

### 7.1. Label Structure Types

The label ontology is a **Directed Acyclic Graph (DAG)** where:

| Structure Type | Meaning | Example |
| --- | --- | --- |
| **Parent/Child** | If child is true, parent must also be true | "FPS Games" → "Gaming" |
| **Exclusivity** | Mutually exclusive labels; select only top‑1 (or top‑m) | \["Beauty", "Tech", "Gaming"\] |
| **Correlation** | Soft prior—labels that tend to co-occur | "Anime" ↔ "Japanese Music" |

### 7.2. Path A: Deterministic Constraint Projection

This approach **post-processes the predicted logits** to enforce known constraints.

#### Step 1: Apply Thresholding

Apply sigmoid and preliminary decision thresholds to obtain logits or probabilities:

```python
probs = torch.sigmoid(logits)
```

#### Step 2: Apply Exclusivity Constraints

Within each exclusivity group, retain only the top‑1 (or top‑m) classes above a certain threshold:

```python
def apply_exclusivity(probs, group_indices, top_k=1, threshold=0.3):
    for indices in group_indices:
        subprobs = probs[:, indices]
        mask = subprobs > threshold
        topk = torch.topk(subprobs * mask, top_k, dim=1).indices
        # Set all others to 0
        selected = torch.zeros_like(subprobs)
        selected.scatter_(1, topk, 1.0)
        probs[:, indices] = selected
    return probs
```

#### Step 3: Enforce Parent ≥ Child

For each $(\text{child}, \text{parent})$ pair:

```python
def enforce_hierarchy(probs, hierarchy_edges):
    for child, parent in hierarchy_edges:
        probs[:, parent] = torch.max(probs[:, parent], probs[:, child])
    return probs
```

#### Step 4: Calibrate Afterwards

After projection, re-calibrate the probabilities (see Module 9) to ensure probabilistic quality.

#### ✅ Advantages of Path A

* Fast, interpretable.

* Deterministic: doesn’t require learning.

* Modular: can be plugged into any head.

#### ❌ Limitations

* Can override useful signals from the model.

* Can’t handle correlation priors.

* Doesn’t propagate uncertainty structurally.

### 7.3. Path B: GNN-Based Decoder (Learned Structure)

Here, we replace post-processing with a **learned message-passing layer** over the label DAG.

#### Step 1: Represent the Label Graph

Each label is a node. Edges encode:

* **Parent/child** (directed)

* **Correlation** (undirected)

* **Inhibitory/exclusivity** (negative influence)

This becomes a typed edge set over $K$ nodes.

#### Step 2: GNN over Logits

We apply **residual message passing** over the raw logits:

$$
h_k^{(t+1)} = h_k^{(t)} + \sum_{j \in \mathcal{N}(k)} f_{e(k,j)}(h_j^{(t)})
$$

Where:

* $h_k$: the current logit or hidden representation of label $k$

* $e(k,j)$: edge type between $k$ and $j$

* $f_{e}$: edge-type–specific transform (e.g., linear + activation)

#### Example: Simple GCN for Label DAG

```python
import torch.nn as nn
from torch_geometric.nn import GCNConv

class LabelGNNDecoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_labels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, 1)
        self.num_labels = num_labels

    def forward(self, logits, edge_index):
        # logits: [batch_size, num_labels]
        h = logits.unsqueeze(-1)  # [B, K, 1]
        h = h.permute(1, 0, 2).squeeze(-1)  # [K, B]
        h = self.conv1(h, edge_index).relu()
        h = self.conv2(h, edge_index)      # [K, B]
        return h.permute(1, 0)             # [B, K]
```

✅ You can also use attention-based GAT, edge-typed GNNs, or relational GCNs.

#### Step 3: Post-GNN Calibration

The final GNN logits should be calibrated (see Module 9) and thresholded to make label decisions.

#### ✅ Advantages of Path B

* Can learn correlations and suppress contradictory signals.

* Works with uncertainty (e.g., in low‑confidence labels).

* Can propagate global label dependencies.

#### ❌ Limitations

* Requires more compute and model complexity.

* May overfit if label ontology is large and noisy.

* Adds training time and parameter tuning.

### 7.4. Alternatives and Notes

| Option | Description | When to Use |
| --- | --- | --- |
| **CRF Decoder** | Structured probabilistic model over labels | Probabilistic modeling needed |
| **ILP-Based Projection** | Integer Linear Programming for constraint satisfaction | Perfect enforcement needed |
| **Energy-Based Models** | Define energy over label configurations | When you need flexible constraints |
| **Latent Tree CRFs** | Learn tree-structured label hierarchies | When label ontology is unknown |

### 🔚 Summary

| Path | Mechanism | Pros | Cons |
| --- | --- | --- | --- |
| A | Constraint projection | Fast, interpretable | Can conflict with soft evidence |
| B | GNN decoder | Learns correlations, softens uncertainty | Slower, less transparent |

You **must not combine both** in a single inference path—either **project** (Path A) or **learn** (Path B), but not both.

## 🚦 Module 8: Uncertainty & Routing

To control inference cost by routing only **ambiguous or difficult examples** to a more expensive inference path (Path B), while solving the majority of cases quickly and cheaply (Path A).

We’ll cover:

* Why and how to estimate uncertainty

* Which heuristics are useful in routing decisions

* How to implement escalation and backpressure policies

### 8.1. Motivation: Cost-Aware Inference

Most YouTube channels are easily classifiable using **just CLIP and Hybrid MIL**. Running BLIP-2 + Q-Former + GNN for every channel is **expensive and unnecessary**.

We use **uncertainty-based routing** to:

* Save inference time and GPU cycles

* Prioritize compute where it matters

* Improve robustness by giving hard cases a better model

### 8.2. Routing Decision Framework

At inference time, each **channel-level prediction from Path A** is evaluated against a set of uncertainty signals.

* If uncertainty is low → **exit early**.

* If uncertainty is high → **route to Path B**.

You can think of this as a **gated cascade** or **early-exit classifier**.

### 8.3. Routing Signals (Heuristics)

#### A. Entropy of Predictions

For each channel, compute the **mean entropy** of the predicted label probabilities:

$$
H(p_k) = -p_k \log(p_k) - (1 - p_k) \log(1 - p_k)
$$

Aggregate across all labels or a key subset (e.g., exclusivity group).

```python
def mean_entropy(probs):
    eps = 1e-6
    entropy = -probs * torch.log(probs + eps) - (1 - probs) * torch.log(1 - probs + eps)
    return entropy.mean(dim=1)  # [batch_size]
```

✅ High entropy = uncertainty → route.

#### B. Margin Between Top-1 and Top-2 (for exclusivity families)

Within mutually exclusive groups, compute:

$$
\text{margin} = p_{\text{top-1}} - p_{\text{top-2}}
$$

Small margin = ambiguity between classes.

```python
def family_margin(probs, family_indices):
    top1, top2 = torch.topk(probs[:, family_indices], 2, dim=1)
    return top1[:, 0] - top1[:, 1]
```

✅ Low margin = unclear label = route.

#### C. MIL Attention Concentration

If attention over thumbnails is **flat**, the model may be confused.

Compute maximum attention weight:

```python
def max_attention_concentration(attn_weights):
    # attn_weights: [batch_size, n_thumbnails]
    return attn_weights.max(dim=1).values  # lower = more diffuse
```

✅ Flat attention → route to Path B.

#### D. Disagreement Between Heads

Compare:

* Head using full input (e.g., CLIP + OCR)

* Head using partial input (e.g., CLIP-only)

* Zero-shot prompt-based head (optional)

Large disagreement = uncertain signal.

✅ Use cosine similarity or prediction overlap to measure.

#### E. Calibration Confidence (Optional)

Use a calibrated confidence measure (e.g., post-calibration max probability). If it’s below a class-specific threshold, route.

### 8.4. Routing Thresholds

Routing is **triggered when any signal exceeds a threshold**.

| Signal | Route if… |
| --- | --- |
| Mean entropy | \> 0.4 (tunable) |
| Family margin | < 0.1 (tight competition) |
| Max attention concentration | < 0.3 (diffuse attention) |
| Disagreement | \> 0.25 cosine distance |

Use validation data to calibrate thresholds. Don’t hardcode; make them configurable.

### 8.5. Target Routing Rate

Aim to route only **10–20%** of channels to Path B.

* Too high: defeats the point of efficiency.

* Too low: hurts accuracy on hard cases.

Use **adaptive gating**:

* Start strict, relax over time.

* Tighten again if latency budgets are threatened.

✅ Monitor routing rate as a metric.

### 8.6. Backpressure Mechanism

When GPU load or queue spikes:

* **Tighten routing thresholds** temporarily.

* Optionally add a **budget token bucket** that refills over time.

* Cache previously routed channels to avoid reprocessing.

✅ Consider fair queueing by priority or value.

### 8.7. Routing Implementation Pattern

```python
def should_route(probs, attn_weights, thresholds):
    entropy = mean_entropy(probs)
    margin = family_margin(probs, thresholds["family_indices"])
    attn_conc = max_attention_concentration(attn_weights)

    return (
        (entropy > thresholds["entropy"])
        | (margin < thresholds["margin"])
        | (attn_conc < thresholds["attention"])
    )
```

This returns a boolean mask: `True` = send to Path B.

### 🔚 Summary

| Aspect | Value |
| --- | --- |
| Why route? | Save cost, improve performance on hard cases |
| How route? | Use uncertainty heuristics |
| Signals used | Entropy, margin, attention, disagreement |
| Routing budget | ~10–20% of channels |
| Dynamic gating | Adjust based on load and value |

Let me know if you want to:

* Proceed to **Module 9: Calibration & Decisioning**, or

* Add live visualizations of routing signals in action (e.g., entropy histograms or attention heatmaps).

## 🎯 Module 9: Calibration & Decisioning

To ensure that model output probabilities reflect true likelihoods (i.e., they are **well-calibrated**) and that **threshold-based label decisions** are grounded, interpretable, and optionally accompanied by **coverage guarantees**.

### 9.1. Why Calibration Matters

Most neural models produce **overconfident** probabilities, especially under distribution shift or with long-tail labels.

Poor calibration leads to:

* Misleading uncertainty signals (hurting routing)

* Arbitrary thresholds with inconsistent recall

* Broken post-processing (e.g., constraint projection applied when it shouldn't be)

### 9.2. When to Calibrate

Calibration is always applied **after the structure-handling step**, i.e.:

| Path | Last step before calibration |
| --- | --- |
| **Path A** | Constraint projection |
| **Path B** | GNN decoder (or CRF, EBM, etc.) |

We calibrate the **final logits**, then threshold them to get binary decisions.

### 9.3. Calibration Techniques

#### A. Temperature Scaling (Global or Per-Class)

A **single scalar** $T > 0$ is learned per class (or globally), and logits are divided by $T$ before sigmoid:

$$
\hat{p}_k = \sigma\left(\frac{z_k}{T_k}\right)
$$

##### Code (Per-Class)

```python
class TempScaler(nn.Module):
    def __init__(self, num_labels):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(num_labels))

    def forward(self, logits):
        return logits / self.temperature
```

✅ Simple, effective, especially when using BCE.

#### B. Isotonic Regression

A **non-parametric monotonic mapping** from raw model scores to calibrated probabilities. Fit per-label on validation logits and true labels.

```python
from sklearn.isotonic import IsotonicRegression

iso_model = IsotonicRegression(out_of_bounds='clip')
iso_model.fit(val_logits, val_targets)
calibrated = iso_model.predict(test_logits)
```

✅ More flexible than temperature scaling.

❌ Doesn’t extrapolate well and may overfit on small data.

#### C. Platt Scaling (for Binary Models)

Fit a logistic regression to logits vs. labels:

$$
\hat{p}_k = \frac{1}{1 + \exp(a z_k + b)}
$$

Rarely used in deep multi-label models; temperature scaling is a special case.

### 9.4. Choosing Decision Thresholds

Once logits are calibrated, we need to **decide** when to activate each label.

#### Options

| Strategy | Description |
| --- | --- |
| Global threshold | Same cutoff (e.g., 0.5) for all labels |
| Per-class threshold | Use ROC or PR curve on validation to find best F1 |
| Cost-sensitive threshold | Optimize precision-recall balance based on deployment cost |

##### Example: Per-Label Threshold Optimization

```python
from sklearn.metrics import precision_recall_curve

def find_optimal_thresholds(probs, targets):
    thresholds = []
    for k in range(targets.shape[1]):
        p, r, t = precision_recall_curve(targets[:, k], probs[:, k])
        f1 = 2 * p * r / (p + r + 1e-6)
        thresholds.append(t[f1.argmax()])
    return thresholds
```

✅ Store and apply these thresholds post-calibration.

### 9.5. Optional: Conformal Prediction

Adds **per-instance coverage guarantees**, e.g., “the true label is in this set with 95% probability.”

* Requires a calibration set separate from training/validation.

* Typically used with score-based set prediction (e.g., keep labels until cumulative confidence exceeds alpha).

#### Simple form: Top-K confidence set with risk control

```python
def top_k_conformal(probs, k):
    return probs.argsort(dim=1, descending=True)[:, :k]
```

✅ Especially useful when abstention or selective prediction is allowed.

### 9.6. Evaluation Metrics

| Metric | Description |
| --- | --- |
| **ECE** (Expected Calibration Error) | Average gap between confidence and accuracy |
| **Brier Score** | Mean squared error of probabilities |
| **AUROC / AUPRC** | Evaluate ranking quality independent of thresholds |
| **Coverage / Selective Risk** | For conformal or abstention settings |

#### Example: ECE Estimation (10 bins)

```python
def compute_ece(probs, targets, n_bins=10):
    bin_boundaries = torch.linspace(0, 1, steps=n_bins+1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (probs >= bin_boundaries[i]) & (probs < bin_boundaries[i+1])
        if in_bin.sum() == 0:
            continue
        acc = targets[in_bin].float().mean()
        conf = probs[in_bin].mean()
        ece += (in_bin.float().mean() * torch.abs(acc - conf))
    return ece.item()
```

### 9.7. Practical Tips

* **Always calibrate on held-out validation data.**

* Avoid using training set for threshold tuning or scaling.

* If class frequencies change over time (e.g., topic drift on YouTube), **monitor ECE periodically**.

* Consider **adaptive thresholds** for drift-aware systems (see Module 13).

### 🔚 Summary

| Component | Purpose | Notes |
| --- | --- | --- |
| Temperature scaling | Calibrate logits uniformly | Simple, effective |
| Isotonic regression | Flexible non-parametric calibration | Per-class, can overfit |
| Threshold selection | Binary decision rule per label | Tune on validation |
| Conformal prediction | Guarantee per-instance coverage | Optional, more complex |
| Calibration metrics | Evaluate probability reliability | ECE, Brier, AUROC, etc. |

## 🌱 Module 10: Semi-Supervised & Data-Centric Options

To enhance performance and robustness by leveraging unlabeled data, adjusting training dynamics based on label imbalance, and using selective supervision techniques like pseudo-labeling, class rebalancing, and prototype memory.

This module assumes the base system is already functional and focuses on **Phase 2 improvements**.

### 10.1. Why Semi-Supervised & Data-Centric Learning?

* Labeling YouTube channels is expensive and noisy.

* Class distribution is highly imbalanced (long-tail).

* Visual genre boundaries are often fuzzy and benefit from **consistency**, **augmentation**, and **prototype-based regularization**.

### 10.2. Consistency Regularization

Force the model to produce **consistent predictions** across augmented versions of the same channel.

#### Strategy: FixMatch-style Training

* For each unlabeled channel:

  * Generate **weak** and **strong** augmentations (e.g., color jitter, crop).

  * Predict on weak view → use confident predictions as pseudo-labels.

  * Train on strong view using pseudo-label.

```python
def fixmatch_loss(weak_logits, strong_logits, threshold=0.95):
    weak_probs = torch.sigmoid(weak_logits)
    mask = (weak_probs > threshold).float()
    pseudo_labels = (weak_probs > threshold).float().detach()
    return nn.functional.binary_cross_entropy_with_logits(strong_logits, pseudo_labels, reduction='none') * mask
```

✅ Use dropout, blur, or color distortion for weak/strong pairs.  
✅ Apply to both Path A and Path B if available.

### 10.3. Agreement Filtering for Pseudo-Labels

Use **multiple prediction heads** to assign labels only when they agree, increasing precision.

#### Sources

* Path A classifier

* OCR-only head

* Zero-shot CLIP prompt classifier

* Teacher ensemble

#### Agreement rule (example)

```python
def agreement_filter(preds_list, min_agreement=2):
    stacked = torch.stack(preds_list, dim=0)
    agreement = stacked.sum(dim=0) >= min_agreement
    return agreement.float()
```

✅ Apply this before using pseudo-labels in supervised loss.  
✅ Can also act as a prefilter for active learning.

### 10.4. Class Rebalancing Strategies

When some classes dominate, use **adaptive weighting** or **curriculum** to ensure underrepresented labels are learned effectively.

#### A. Threshold Curriculum

Start training with only **high-confidence labels**, and gradually include lower-confidence ones for long-tail classes.

```python
if epoch < 5:
    threshold = 0.95
elif epoch < 10:
    threshold = 0.85
else:
    threshold = 0.75
```

✅ Combine with FixMatch or pseudo-labeling for progressive learning.

#### B. Class-Balanced Loss

Weight loss inversely proportional to class frequency:

$$
\alpha_k = \frac{1 - \beta}{1 - \beta^{n_k}}
$$

Where $n_k$ is number of samples in class $k$.

#### C. Oversampling or Reweighting

You can also:

* **Oversample** rare channels in training batches.

* Use **focal loss** (Module 6) to focus on hard, rare cases.

### 10.5. Active Learning (Optional)

Query annotations for **only the most informative unlabeled channels**.

#### Strategies

* High uncertainty (entropy, margin)

* Disagreement across augmentations or models

* Flat MIL attention

Use this to **enrich tail classes** or clean borderline channels.

### 10.6. Prototype Memory

Track a **representative prototype embedding per label**, updated over time. Used to:

* **Detect OOD labels**

* **Abstain** from prediction on unfamiliar channel styles

* Visualize **semantic drift** over time

#### Simple implementation

```python
## During training
prototypes[k] = momentum * prototypes[k] + (1 - momentum) * new_embedding

## During inference
sim = cosine_similarity(channel_embed, prototypes[k])
```

✅ Can be visualized via t-SNE or used for routing/abstention logic.

### 🔚 Summary

| Component | Purpose | When to Use |
| --- | --- | --- |
| FixMatch consistency | Leverage unlabeled data robustly | Moderate to large unlabeled pool |
| Agreement filtering | High-quality pseudo-labels | Multi-head or multi-view setups |
| Threshold curriculum | Learn tail classes progressively | Noisy or sparse labels |
| Class-balanced loss | Combat skewed distributions | Default for long-tail |
| Active learning | Maximize annotation efficiency | Budgeted labeling scenario |
| Prototype memory | Track known concepts; detect drift | Continual learning or abstention |

## 🔎 Module 11: Interpretability & Reporting

To provide practical, transparent, and modular ways to interpret how the system arrives at its predictions—both globally (for the whole channel) and locally (for individual labels). This is essential for:

* Debugging errors and inconsistencies

* Trust and editorial review

* Compliance or human-in-the-loop workflows

### 11.1. Global Channel-Level View

The model first computes a **global style context vector** $c$, typically via MIL attention over thumbnails.

#### What to surface

* **Attention weights** over thumbnails

* **Top-K most influential thumbnails**

* Optional: **thumbnail saliency maps** (e.g., Grad-CAM over CLIP, if accessible)

##### Example: Display Top-Weighted Thumbnails

```python
## attn_weights: [batch_size, n_thumbs]
top_indices = torch.topk(attn_weights[i], k=5).indices
important_thumbs = [channel_thumbs[i] for i in top_indices]
```

✅ Helps explain the dominant "vibe" of the channel and why that style influences top-level categories.

### 11.2. Label-Wise Thumbnail Attribution

The system computes label-specific evidence vectors $s_k$ using attention across thumbnails.

#### What to surface per label

* Attention heatmap over thumbnails for label $k$

* Visual thumbnails that contributed most

* Optionally, **CLIP similarity scores** between thumbnails and label prompt text

##### Example: Visualize Per-Label Attention

```python
## attention_scores[k]: [n_thumbs] for label k
topk = attention_scores[k].topk(3).indices
label_thumbs = [channel_thumbs[i] for i in topk]
```

✅ Shows which thumbnails "triggered" a particular label assignment.

### 11.3. Textual Evidence (OCR)

OCR-derived features often provide crucial evidence for labels like `"Lecture"`, `"Episode 1"`, or `"GRWM"`.

#### What to report

* OCR tokens extracted per thumbnail

* Confidence score and language

* Attention or score attribution for text-driven labels

##### Optional: Show tokens and matched tags

```python
## OCR output: {"text": "GRWM", "confidence": 0.94, "language": "en"}
## CLIP similarity or classifier score for text tokens
```

✅ Aids interpretability for labels driven primarily by embedded text.

### 11.4. Path B Specifics

When Path B is triggered, the system engages:

* **Q‑Former** to extract concept-level features

* **GNN** to refine label predictions based on DAG structure

#### What to surface

##### A. Q‑Former Token Influence

* Visualize attention pooling weights over Q‑Former tokens

* Optionally, map token activation to thumbnails or label predictions

```python
## Q-former tokens: [n_tokens, d]
## Label heads use attention-weighted sum → show dominant token weights
```

##### B. GNN Neighbor Influence

* Show which parent/child/sibling labels influenced final logits

* Display message-passing contributions as signed values (e.g., +0.15 from `"Gaming"` to `"FPS"`)

```python
## Inspect logit changes pre- vs. post-GNN
delta = logits_after - logits_before
```

✅ Particularly helpful for understanding structured label corrections.

### 11.5. Audit Trail for Constraint Projection (Path A)

When projection adjusts the logits post-classification, log the changes:

| Label | Original | Projected | Reason |
| --- | --- | --- | --- |
| `"Gaming"` | 0.35 | 0.62 | Raised due to `"FPS"` |
| `"Beauty"` | 0.52 | 0.0 | Removed by exclusivity |

This creates an **audit log** of deterministic constraint applications.

### 11.6. Reporting Interface Design (Optional)

If exposing this system through a UI (e.g., Gradio or Streamlit), include:

* Channel summary (predicted tags, confidence scores)

* Thumbnail gallery with attention overlays

* Per-label evidence views

* Text token evidence

* Constraint and GNN logs

* Flag/report button for misclassifications

✅ Useful in editorial workflows, model debugging, or demo settings.

### 🔚 Summary

| Component | Purpose | Typical Output |
| --- | --- | --- |
| Global attention | Identify thumbnails that define style | Top thumbnails with weights |
| Label-specific attention | Explain per-tag evidence | Per-label thumbnails + scores |
| OCR evidence | Surface textual triggers | Tokens + confidence + label matches |
| Q‑Former token trace | Explain latent feature influence | Token weight visualization |
| GNN neighbor trace | Show structural label influence | Logit deltas via graph edges |
| Constraint projection log | Audit rule-based corrections | Label flips, boosts, and their cause |

## 🚀 Module 12: Deployment & Cost Considerations

To ensure that the model architecture is **deployable in real-world settings**, with bounded inference cost, support for incremental updates, and infrastructure-aware caching and routing mechanisms.

### 12.1. Deployment Assumptions

We assume a typical deployment scenario includes:

* **Preprocessing** of thumbnails (e.g., embeddings, OCR) offline or on ingest

* **Batch inference** across channels or routing decisions on-demand

* **Limited GPU budget**, especially for BLIP-2 or GNN

* Preference for **modularity**, observability, and load control

### 12.2. Caching Strategy

#### A. CLIP Embeddings (Path A)

✅ **Always precompute** CLIP embeddings for thumbnails and persist to disk or vector store.

```text
Channel_ID/
├── thumb_001.jpg
├── clip_embed_001.npy
└── ocr_001.json
```

#### B. OCR Output

OCR is relatively slow. Cache:

* Extracted tokens

* Confidence scores

* Language info

Optional: Apply thresholding and drop low-confidence entries before caching.

#### C. Q‑Former Tokens (Path B only)

Q‑Former tokens are expensive and used in **only ~10–20%** of cases.

* Compute only when a channel is routed to Path B.

* Cache tokens and pooled representations for reuse.

### 12.3. Incremental Updates

When a channel adds new videos, **recompute only for new thumbnails**.

#### Strategy

* Check content hash or timestamp.

* Update bag-of-thumbnails by replacing the oldest or least relevant samples.

* Avoid reprocessing the full set.

✅ Supports near-real-time updates with bounded cost.

### 12.4. Batch Inference Optimization

Process channels in batches to:

* Maximize GPU throughput

* Amortize model loading and context-switch costs

#### Best practice

* **Batch by encoder** (e.g., group channels needing BLIP‑2 together)

* Use padded batches for variable-length thumbnail bags

* Vectorize MIL and classifier steps

### 12.5. Cost Controls

| Lever | Description | Recommendation |
| --- | --- | --- |
| Path A vs. Path B routing | Primary mechanism for cost control | Route ≤ 20% to Path B |
| OCR gating | Use confidence/language filters to skip low-value OCR | Only keep useful tokens |
| Prompt mode vs. learned mode | Prompt-based label attention (Mode A) vs. learned queries (Mode B) | Prefer Mode B in prod if latency-sensitive |
| GNN depth / width | Shallower GNN reduces memory and latency | 1–2 layers usually sufficient |
| Projection head size | Use regularization and pruning to keep projection MLP small | ≤ 512 hidden units preferred |
| Token limit in Q‑Former | Cap tokens per thumbnail (e.g., 8–16) for pooling | Avoid full ViT feature maps |

### 12.6. Load-Shedding and Throttling

When the system is under load:

* **Tighten routing thresholds** (e.g., require higher entropy to escalate)

* **Queue or delay Path B** requests

* **Fallback to Path A-only inference** for low-priority channels

* Use **token bucket or leaky bucket algorithms** for budget-aware throughput

### 12.7. Telemetry & Monitoring

Track the following metrics in production:

| Metric | Purpose |
| --- | --- |
| % of channels routed to Path B | Routing budget adherence |
| P95 inference time | Latency benchmarking |
| GPU-seconds per channel | Cost monitoring |
| Cache hit-rate | Effectiveness of embedding reuse |
| Error consistency | Drift, calibration degradation |
| Label frequency distribution | Shift detection in data or usage |

✅ Use these metrics for online tuning and retraining triggers.

### 🔚 Summary

| Component | Deployment Strategy |
| --- | --- |
| CLIP embeddings | Precompute and cache |
| OCR tokens | Gated, cached |
| Q‑Former tokens | Compute only on Path B, cache aggressively |
| Incremental updates | Only recompute for new thumbnails |
| Routing control | Adjust thresholds to manage compute load |
| Latency optimization | Batch inference, light projection, gating |
| Monitoring | Collect runtime metrics, calibration drift |

## 📊 Module 13: Evaluation Plan (High-Level)

To define how we evaluate the system across its **technical objectives**: predictive accuracy, structure consistency, routing efficiency, cost, and calibration. This includes metrics, evaluation splits, and diagnostic experiments.

### 13.1. Key Evaluation Goals

| Objective | What We’re Testing | Example Questions |
| --- | --- | --- |
| **Accuracy** | Predict correct labels | Does Path A perform well on confident samples? |
| **Structure consistency** | Respect label ontology logic | Are child-parent constraints being upheld? |
| **Routing efficiency** | Route hard cases only | Is Path B used on ambiguous cases and not overused? |
| **Calibration** | Match confidence to correctness | Can we trust probabilities for decision-making? |
| **Cost** | Keep inference efficient | Are we hitting latency/compute targets? |

### 13.2. Split Types

#### A. Channel-Wise Splits

Used for standard training and validation.

✅ Prevents leakage by ensuring no channel appears in both train and test sets.  
✅ Evaluates generalization across creators, styles, and patterns.

#### B. Temporal Splits

Used to test **robustness to concept drift**.

* Train on thumbnails before time $T$

* Test on thumbnails after time $T$

✅ Reveals performance degradation over time.  
✅ Especially important for semi-static models using frozen encoders.

### 13.3. Evaluation Metrics

#### A. Multi-Label Classification Metrics

| Metric | Description |
| --- | --- |
| Micro F1 | Emphasizes frequent classes |
| Macro F1 | Treats all classes equally |
| Subset Accuracy | All labels must match exactly |
| Precision@K | Useful for top-K tag recommendations |
| Hamming Loss | Label-wise binary error |

#### B. Structure-Specific Metrics

| Metric | Description |
| --- | --- |
| **Hierarchy Violation Rate** | % of predictions where child is active but parent is not |
| **Top-1 Exclusivity Violations** | % of exclusivity groups with >1 active tag |
| **DAG Coherence Score** | Combines hierarchy, exclusivity, and correlation |

✅ Evaluate separately for:

* Raw classifier output

* Post-projection (Path A)

* Post-GNN (Path B)

#### C. Calibration Metrics

| Metric | Purpose |
| --- | --- |
| ECE | Expected calibration error |
| Brier Score | MSE between predicted probs and targets |
| Conformal Coverage | % of true labels within predicted set |

✅ Use post-calibration probabilities only.

#### D. Routing Metrics

| Metric | Purpose |
| --- | --- |
| Routing rate | % of channels escalated to Path B |
| Routed subset accuracy lift | Accuracy improvement for routed examples |
| Path A false negative rate | Missed hard cases that weren’t routed |
| Mean entropy at routing | Validate uncertainty signal quality |

✅ Run ablation experiments where:

* All examples go through Path A

* All examples go through Path B

* Compare to routed baseline

#### E. Cost Metrics

| Metric | What it Measures |
| --- | --- |
| Inference time (P50/P95) | Latency for single channel |
| GPU-seconds/channel | Actual resource cost |
| Cache hit-rate | Embedding reuse success |
| Max memory footprint | GPU RAM usage (esp. BLIP-2) |

✅ Report separately for each path.

### 13.4. Suggested Evaluation Experiments

| Experiment | Purpose |
| --- | --- |
| **MIL ablation** (global-only vs. hybrid MIL) | Measure benefit of label-wise attention |
| **OCR ablation** | Measure text signal contribution (esp. for tags like `"Lecture"`, `"GRWM"`) |
| **Prompt vs. Learned Query (Mode A vs. B)** | Compare extensibility vs. efficiency trade-offs |
| **Routing policy stress test** | Route 0%, 100%, and tuned % of channels |
| **GNN vs. constraint projection** | Compare learned vs. deterministic structure handling |
| **Calibration over time** | Check ECE/coverage drift in temporal split |

### 13.5. Visualization and Diagnostics

* **Precision-Recall curves** per label

* **Calibration curves** (reliability diagrams)

* **Entropy histogram** before/after routing thresholds

* **Confusion matrix** over primary genres

* **Structural violation map** (highlighting errors in DAG logic)

* **Throughput chart** (inference time distribution across examples)

✅ Build these into your logging, dashboard, or notebook interface.

### 🔚 Summary

| Category | Metrics / Tools |
| --- | --- |
| Accuracy | Micro/Macro F1, Precision@K, Hamming Loss |
| Structure | Hierarchy violation rate, DAG coherence |
| Routing | Routing %, lift, false negatives |
| Calibration | ECE, Brier, conformal coverage |
| Cost | GPU-seconds, P95 latency, cache hit-rate |

Evaluation is not only about model quality—it’s about **system performance**, **cost-awareness**, and **trustworthiness** under real-world conditions.

## ⚠️ Module 14: Known Risks & Mitigations

To anticipate common failure points in the system and outline **practical, targeted mitigations** for each, across model, data, infrastructure, and ontology levels.

This module prepares you to build **robust, fault-tolerant** systems that remain reliable under noise, shift, or misuse.

### 14.1. Risk Table Overview

| Risk Category | Specific Failure | Mitigation |
| --- | --- | --- |
| **Data leakage** | Same channel or near-duplicate thumbnails appear in both train/test | Enforce channel-wise splits + perceptual hashing |
| **Noisy OCR** | Low-confidence text or misparsed tokens drive predictions | Gate OCR by confidence and language; fallback to vision-only |
| **Clickbait thumbnails** | Misleading images dominate attention or embeddings | Use Top-K MIL or diversity pre-sampling (e.g., k-center, DPP) |
| **Over-routing to Path B** | Model routes too aggressively, undermining cost control | Tune routing thresholds; apply backpressure |
| **Under-routing (missed hard cases)** | Ambiguous channels misclassified in Path A | Improve uncertainty signals; distill Path B knowledge back into Path A |
| **Calibration drift** | Probabilities degrade over time | Periodic recalibration on new validation sets |
| **Ontology conflicts** | Inconsistent or overlapping labels | Enforce projection or GNN constraints; improve label hygiene |
| **Redundant structure** | Same constraint enforced twice (GNN + projection) | Apply projection in Path A only, GNN in Path B only |

### 14.2. Detailed Mitigations

#### A. Metric Inflation via Data Leakage

**Problem:**  
Channels or thumbnails from the same creator appear in both train and test sets, leading to inflated accuracy.

**Mitigation:**

* Enforce strict **channel-wise splits**

* Use **content hashes** (e.g., perceptual SHA) to detect near-duplicates

* Validate test set integrity during pipeline stage

✅ Leakage-resistant by design.

#### B. Text Noise in OCR

**Problem:**

* Low-confidence or multilingual OCR can mislead the model

* False tokens dominate label-specific attention

**Mitigation:**

* Gate by **OCR confidence** and **language detection**

* Drop OCR when confidence < 0.7 or unsupported language

* Normalize text before embedding (e.g., lowercase, strip emojis)

✅ Always back off to CLIP-only mode if text is unreliable.

#### C. Clickbait or Redundant Thumbnails

**Problem:**  
Channels may include template thumbnails, faces with exaggerated emotion, or repetitive layouts that confuse style-based inference.

**Mitigation:**

* Use **Top-K MIL** to focus on most informative thumbnails

* Apply **k-center or DPP sampling** to promote diversity during pooling

* Regularize attention sparsity (e.g., entropy penalties)

✅ Prevents high-attention collapse onto clickbait-like images.

#### D. Over-Routing to Path B

**Problem:**  
Path B (BLIP + GNN) is expensive. If routing heuristics are too loose, cost and latency explode.

**Mitigation:**

* Monitor routing % and apply **dynamic thresholds**

* Use **budget-aware backpressure** (e.g., token buckets)

* Optionally **distill** Path B performance into Path A via fine-tuning or pseudo-labeling

✅ Always aim for 10–20% routing.

#### E. Calibration Drift

**Problem:**  
Model probabilities become overconfident or underconfident as content distribution shifts.

**Mitigation:**

* Use **temporal evaluation splits**

* Perform **regular recalibration** (e.g., temperature scaling on recent validation)

* Monitor **ECE** and **coverage** metrics in deployment

✅ Include re-calibration in retraining cycles.

#### F. Label Conflicts and Incoherence

**Problem:**  
Some labels are ambiguous or correlated but treated independently, or hard constraints are violated.

**Mitigation:**

* Clean up ontology: eliminate redundancy, clarify definitions

* Use **constraint projection** in Path A to enforce logic

* Use **GNN decoder** in Path B to learn soft dependencies

* Penalize hierarchy violations during training (see Module 6)

✅ DAG constraints should be respected even in noisy settings.

#### G. Redundant Priors: GNN + Projection

**Problem:**  
If you apply **both projection and GNN** in the same path, constraints are enforced twice—biasing results or dampening uncertainty.

**Mitigation:**

* **Strict design rule**:

  * Use **projection only in Path A**

  * Use **GNN only in Path B**

✅ Ensures consistency and avoids double-counting logical priors.

### 14.3. Ongoing Risk Monitoring

Maintain dashboards or logs to monitor:

| Signal | Interpretation |
| --- | --- |
| High Path B routing + low gain | Over-routing or bad gating |
| Increase in hierarchy violations | Label noise or GNN degradation |
| Calibration drift over time | Domain shift; need for re-calibration |
| Low diversity in MIL attention | Collapse onto uninformative thumbnails |

### 🔚 Summary

| Failure Mode | Root Cause | Primary Mitigation |
| --- | --- | --- |
| Data leakage | Poor splits, lack of deduplication | Channel-wise splits + hashes |
| OCR noise | Low-confidence or irrelevant text | Confidence gating, fallback to CLIP |
| Clickbait dominance | Attention collapse on templates | Top-K MIL, attention regularization |
| Path B overuse | Loose routing signals | Threshold tuning, distillation |
| Calibration degradation | Distribution drift | Periodic recalibration |
| DAG violation | Ignored label structure | Constraint projection or GNN |
| Redundant constraints | Double-counting priors | Projection in A, GNN in B only |

## 🧪 Module 15: Open Implementation Choices

To document all **open design decisions** that are not fixed by the architecture, but must be explored, tuned, or selected during implementation based on empirical performance, compute budget, or dataset specifics.

These choices affect model **efficiency, accuracy, interpretability, and extensibility**.

### 15.1. Encoder Variant

#### A. CLIP Backbone

| Option | Speed | Accuracy | Notes |
| --- | --- | --- | --- |
| `ViT-B/16` | ✅ Fast | Good | Common default |
| `ViT-L/14` | ❌ Slower | Better | Higher latency |
| `EVA-CLIP` | ❌ Heavy | High | Best for Path B, if used |
| `SigLIP` | ✅ Fast | Varies | Better contrastive learning |

✅ Trade latency vs. quality.  
✅ Benchmark with 32, 64, 128 thumbnail bags.

### 15.2. OCR Stack

| Option | Speed | Accuracy | Multilingual | Notes |
| --- | --- | --- | --- | --- |
| Tesseract | ✅ Fast | ❌ Low | ❌ Weak | Use with strong gating |
| TrOCR | ⚠️ Slow | ✅ Strong | ✅ Yes | Transformers, needs GPU |
| Donut | ❌ Heavy | ✅✅ Very strong | ✅ Full | Layout-aware, high quality |

✅ Use confidence and language detection to gate all OCR output.  
✅ Precompute and cache where possible.

### 15.3. Hybrid MIL Architecture

| Component | Choice | Notes |
| --- | --- | --- |
| Pooling for $c$ | Attention vs. mean/sum | Attention recommended for sparsity |
| Label attention | Prompt-based (Mode A) vs. learned (Mode B) | Prompt = interpretable, Learned = faster |
| Attention regularization | Entropy, Top-K | Helps avoid overfitting to noise |

✅ Tune MIL label-wise attention sparsity on a held-out validation subset.

### 15.4. Head Type

| Type | When to Use | Notes |
| --- | --- | --- |
| Low-rank bilinear | Default for compact, expressive model | Scales well to large label sets |
| FiLM-MLP | Good for modularity/extensibility | Can use label embeddings for modulation |
| Per-label MLPs | Only if $K$ is small | Upper bound, but bloated for large $K$ |

✅ Calibrate all heads after training.

### 15.5. Inference Label Mode

| Mode | Pros | Cons |
| --- | --- | --- |
| Mode A: CLIP prompt-based | Interpretable, extensible | Slower (text encoding at inference) |
| Mode B: Learned queries | Fast, fixed label set | Needs retraining to add labels |

✅ Use Mode A for explainability and rapid prototyping.  
✅ Use Mode B in production for latency-constrained setups.

### 15.6. GNN Parameters

| Hyperparameter | Effect | Recommendation |
| --- | --- | --- |
| Depth | Higher = better global propagation | 1–2 layers usually sufficient |
| Edge typing | Use separate weights for DAG edges | Use at least 3 types: parent, exclusive, correlated |
| Activation | ReLU / GELU | Standard practice |

✅ Monitor for GNN over-smoothing in deeper layers.

### 15.7. Routing Signals

| Signal | Purpose | Cost |
| --- | --- | --- |
| Entropy | General uncertainty | ✅ Low |
| Margin (Top‑2) | Detect ambiguous exclusivity cases | ✅ Low |
| MIL flatness | Style confusion | ✅ Low |
| Head disagreement | Robustness check | ⚠️ Medium |

✅ Choose 2–3 signals for routing; don’t overfit routing logic.  
✅ Empirically tune thresholds to target 10–20% Path B rate.

### 15.8. Calibration Method

| Method | Use Case | Notes |
| --- | --- | --- |
| Temperature scaling | Fast, interpretable | Recommended default |
| Isotonic regression | More flexible, can overfit | Use for high-volume classes |
| Conformal prediction | Abstention, coverage guarantees | Use only if you need confidence sets |

✅ Use different calibration methods for evaluation vs. deployment.

### 15.9. Semi-Supervised Learning

| Component | Notes |
| --- | --- |
| FixMatch | Strong gains with unlabeled channels |
| Agreement filters | Use multiple views (e.g., CLIP vs OCR head) |
| Active learning | Optional; useful when human labeling is expensive |
| Prototype memory | Enables abstention and drift detection |

✅ Activate in Phase 2 only.  
✅ Monitor quality of pseudo-labels carefully.

### 🔚 Summary

| Component | Key Decision Points |
| --- | --- |
| Encoder | CLIP variant; speed vs. quality trade-off |
| OCR stack | Confidence gating; multilingual support |
| MIL | Pooling method; prompt vs. learned queries |
| Head type | Bilinear, FiLM, or per-label |
| GNN | Depth, edge typing |
| Routing | Signal subset, thresholds |
| Calibration | Temperature scaling vs. isotonic vs. conformal |
| SSL | FixMatch, pseudo-label filtering |

---

## Evaluation

This is an exceptionally well-structured and comprehensive proposal for a YouTube channel classification system. The author demonstrates a deep understanding of modern deep learning techniques, practical deployment constraints, and the nuances of the specific problem domain. The evaluation below breaks down the proposal module by module, highlighting its strengths and potential risks, and offering concrete recommendations.

### Executive Summary

The proposed architecture for "YouTube Channel Classification from Thumbnails" is a state-of-the-art design that is both technically sophisticated and remarkably pragmatic. Its core strengths lie in its modularity, explicit cost-awareness through a two-path routing system, and a clear strategy for handling the hierarchical, multi-label nature of the problem. The plan correctly prioritizes frozen encoders to manage cost and leverages a hybrid MIL (Multiple Instance Learning) approach to capture both global channel style and specific label evidence.

However, the proposal's ambition also introduces complexity. The primary risks are not in the individual components themselves—which are well-chosen—but in their integration, the potential for computational blow-up with a large label ontology, the brittleness of OCR, and the operational overhead of maintaining a dual-path system with consistent calibration.

Overall, this is a top-tier proposal that, if implemented with careful prototyping and monitoring, is highly likely to achieve its goals.

---

### In-Depth Module Evaluation

#### **1. Problem Framing & Data**

* **Strengths**: The problem is framed with exceptional clarity. Recognizing the input as a "variable-size bag of images" and the output as a "hierarchical, multi-label tag set" immediately sets the stage for advanced solutions like MIL and GNNs. The constraints (frozen backbones, interpretability) are practical and ground the project in real-world needs. The plan for channel-wise and temporal evaluation splits is crucial for avoiding common pitfalls like data leakage and for measuring concept drift.
* **Risks & Gaps**:
  * **Ambiguity from Thumbnails Alone**: Some channels, particularly those for music artists or podcasts, may use generic or repetitive art that offers little visual signal.
  * **Small Channels**: The document doesn't explicitly address how to handle channels with very few thumbnails (e.g., < 10), where bag-level statistics are unreliable.
  * **Ontology Size**: The complexity of several downstream components (per-label attention, GNN decoder) is highly dependent on the number of labels. This is a critical unspecified variable.
* **Recommendations**:
  * Acknowledge the thumbnail-only limitation and consider an "escape hatch" to incorporate channel description metadata for ambiguous cases.
  * Introduce a minimum thumbnail count or use bag-size embeddings to condition the model on the amount of evidence available.
  * Define the scale of the label ontology early, as it will significantly impact architectural choices and infrastructure requirements.

#### **2. High-Level Architecture (Two Paths)**

* **Strengths**: The dual-path architecture is the proposal's most innovative and valuable feature. It intelligently allocates expensive computational resources (`BLIP-2`, GNN) only to the channels that need them, as determined by the uncertainty of a faster, cheaper model. This cost-aware design is brilliant for production systems. The discipline of separating the GNN (learned structure) and constraint projection (hard rules) into different paths correctly avoids redundant and potentially conflicting priors.
* **Risks & Gaps**:
  * **Training Complexity**: The two paths cannot be trained in complete isolation. The fast path's uncertainty estimates need to be meaningful, which implies it should be trained to be aware of the kinds of errors the heavy path can fix. This can lead to complex joint training or distillation schemes.
  * **Inconsistent Probability Distributions**: If the two paths are not carefully calibrated relative to each other, the "lift" from routing to Path B can be hard to measure accurately, and predictions across paths may not be comparable.
* **Recommendations**:
  * Plan for an iterative training strategy: first train Path A, then train Path B, and finally distill knowledge from Path B back into Path A to improve its predictions and uncertainty estimates. This can reduce the need for routing over time.
  * Implement a meta-learning router that explicitly learns to predict which channels will benefit from Path B, rather than relying solely on heuristics.

#### **3. Representation Layer (Encoders)**

* **Strengths**: The choice of frozen encoders like `CLIP` is a massive cost-saving measure. The proposal to use `BLIP-2 Q-Former` tokens without the expensive captioning step is an elegant way to get rich "concept" vectors. Gating OCR by confidence and language is a necessary and practical step to prevent noise.
* **Risks & Gaps**:
  * **OCR Brittleness**: OCR is notoriously unreliable on stylized fonts, non-English text, and text at odd angles, which are common on YouTube. This could introduce a significant bias.
  * **Q-Former Pooling**: The `Q-Former` produces a set of tokens (e.g., 32) per image. Pooling them in a label-agnostic way before the aggregation step might lose some of their fine-grained compositional power.
* **Recommendations**:
  * Augment the training data with synthetically generated thumbnails featuring hard-to-read text to make the OCR-gating mechanism more robust.
  * Experiment with a late-fusion approach where raw `Q-Former` tokens are passed directly to the label-wise attention module, allowing the model to select the most relevant concepts for each specific tag.

#### **4. Aggregation & Evidence (Hybrid MIL)**

* **Strengths**: The hybrid approach, generating both a global channel context vector ($C_g$) and label-specific evidence vectors ($E_l$), is a powerful concept. It mirrors human intuition: "This looks like a gaming channel in general ($C_g$), and this specific thumbnail is evidence for the 'Minecraft' tag ($E_l$)." The distinction between prompt-based and learned-query modes for label evidence is a well-articulated trade-off between extensibility and speed.
* **Risks & Gaps**:
  * **Computational Scale**: The label-wise evidence approach requires attending over all thumbnails for *every single label*. If the ontology has thousands of labels, this can become a computational bottleneck.
  * **Clickbait Dominance**: Standard attention MIL can be dominated by "clickbait" thumbnails (e.g., exaggerated faces, bright arrows) that are visually salient but not representative of the channel's core topic.
* **Recommendations**:
  * To manage compute, perform a Top-K selection of thumbnails using the global attention weights *before* running the more expensive per-label attention.
  * Introduce a diversity-promoting mechanism in the thumbnail sampling step, such as using DPP (Determinantal Point Processes) or k-means clustering on embeddings, to ensure the input bag is not repetitive.

#### **5. Subsequent Modules (Classification, Structure, Routing, etc.)**

* **Classification Head & Label Structure**: The options presented (Low-rank bilinear, FiLM) are well-suited for parameter sharing. The separation of deterministic projection (Path A) and a learned GNN (Path B) is excellent. The risk lies in the GNN's potential for training instability if inhibitory edges are not handled carefully. A simple post-GNN clamp for mutual exclusion is often more stable.
* **Uncertainty & Routing**: The set of proposed routing signals (entropy, margin, disagreement, attention concentration) is comprehensive. The main challenge will be tuning the thresholds to hit the target 10-20% routing rate without introducing selection bias.
* **Calibration & Deployment**: The plan to calibrate *after* the structure-handling step is correct. The caching strategy is sound. The cost evaluation is realistic, though the estimated 0.74s/channel might be tight for some near-real-time applications.
* **Interpretability**: The plan for interpretability is a standout feature. Showing attention weights on thumbnails for both global context and specific labels provides exactly the kind of explanation that stakeholders need.

### Final Verdict

This is an outstanding and expertly crafted proposal. It demonstrates a rare combination of theoretical depth and practical, cost-conscious engineering. The architecture is robust, modular, and addresses the problem's core challenges head-on.

**The greatest risks are operational and related to complexity:**

1. **Label Ontology Scale**: The performance and cost of the label-wise attention and GNN components will degrade significantly if the label set is very large (>2,000 nodes).
2. **OCR Unreliability**: The system's performance on text-driven categories will be capped by the quality of the OCR, which remains a fragile component.
3. **Maintenance of Two Paths**: The dual-path system, while efficient, creates overhead in training, deployment, and monitoring to ensure the paths remain consistent and the routing logic stays effective over time.

Despite these challenges, the proposal provides clear mitigations for most of them. With a focus on early prototyping of the highest-risk components (GNN on the full graph, label-wise attention at scale), this project is well-positioned for success. It represents a blueprint for building high-quality, efficient, and interpretable classification systems for complex, compound data types.
