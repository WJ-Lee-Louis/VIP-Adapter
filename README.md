<p align="center">
  <img src="assets/logo.png" width="220" alt="VIP-Adapter logo">
</p>

<h1 align="center">IP-Adapter is Still Alive:<br>
<sub>Contrast-Guided Visual Embedding Orthogonalization for Style/Subject-Driven Image Generation</sub></h1>

<p align="center">
  School of Data Science, Hanyang University<br>
  <b>Sangyun Lee</b>, <b>Woojin Lee</b> (Supervisor: Prof. Sungyong Baik)
</p>

---

## TL;DR

- Our method, **VIP-Adapter**, uses **text embedding differences** to adjust image conditioning without additional training or architectural changes.
- Large Language Models (LLMs) can identify **what to preserve** and **what to remove semantically**.
- On DreamBench++, **VIP-Adapter improves prompt alignment** while **maintaining visual similarity to the reference image**.

## Background & Motivation

### Challenges and Limitations of Existing Methods

<p align="center">
  <img src="assets/motivation_leakage.png" width="58%" alt="Action and background leakage of training-based methods">
  <img src="assets/motivation_mask_selection.png" width="40%" alt="Mask dependency of Personalize Anything">
</p>
<p align="center">
  <img src="assets/motivation_mask_boundary.png" width="49%" alt="Artifacts near mask boundaries">
  <img src="assets/motivation_style_mask.png" width="49%" alt="Segmentation masks for style references">
</p>

Existing text-to-image personalization methods face a trade-off between preserving subject identity and adhering to new text prompts.

- **Action and background leakage** from the reference image (need for training)
- **Limited support for style-driven personalization**

Training-free methods usually rely on segmentation masks to preserve distinctive features of the reference image.

- **Manual selection** or **an additional segmentation model** (e.g., SAM)
- **Artifacts near mask boundaries** and **potential overlap between the preserved subject and the generated subject**

## Preliminaries

### Revisiting Diffusion Transformer (DiT) FLUX.1 Architecture

<p align="center">
  <img src="assets/flux_architecture.png" width="45%" alt="FLUX.1 architecture">
  <img src="assets/flux_stream_attention.png" width="53%" alt="Double-stream block vs. single-stream block attention">
</p>

**Double-Stream Block vs. Single-Stream Block**

→ Lack of a mechanism for processing reference images

### Analysis of IP-Adapter (for FLUX.1)

<p align="center">
  <img src="assets/ipadapter_unet.png" width="32%" alt="IP-Adapter for U-Net">
  <img src="assets/ipadapter_flux_instantx.png" width="34%" alt="InstantX FLUX.1-dev IP-Adapter components">
  <img src="assets/ipadapter_flux_equations.png" width="30%" alt="IP-Adapter conditioning in multimodal attention">
</p>

**IP-Adapter uses global visual embedding w/ projection module.**

- (original) for U-Net-based diffusion models:
  - ✓ projected image features as separate K/V in cross-attention
- (recent) for Diffusion Transformers (DiTs):
  - ✓ injecting image features into Multi-Modal Attention (MMA)

## Method

<h3 align="center"><i>VIP-Adapter</i></h3>
<p align="center"><b>"Reference <i>VS</i> Text Prompt", IP-Adapter for Balancing the Trade-off</b></p>

> *VIP-Adapter improves the balance between preserving identity features & enabling text-driven control, w/o modifying the model architecture or requiring additional training.*

### VIP-Adapter Overview

<p align="center">
  <img src="assets/vip_llm_analysis.png" width="70%" alt="LLM-based semantic components analysis"><br>
  <em>&lt; LLM-based semantic components analysis &gt;</em>
</p>

1. **Source-Caption & Target Prompt Projection**
   - **Contrast Extraction** from SigLIP text embeddings
   - **Joint Subspace Construction** via SVD
   - **Suppression of Each Component** in visual embedding
2. **Single-Stream Gate**
   - **Blocking IP-Adapter residual** at text-token positions
   - **Image-only Residual Injection** to the self-attn output

<p align="center">
  <img src="assets/vip_overview.png" width="100%" alt="VIP-Adapter overview">
</p>

## Experiments

### Qualitative & Quantitative Results

<p align="center">
  <img src="image_comparison_for_paper/selected_figures/dreamBench/014-21.png" width="49%" alt="Qualitative comparison: purple dog">
  <img src="image_comparison_for_paper/selected_figures/dreambench_plus/177-08.png" width="49%" alt="Qualitative comparison: cosmic nebula style">
</p>
<p align="center">
  <img src="assets/qualitative_kitten.png" width="49%" alt="Qualitative comparison: kitten">
  <img src="tables_for_paper/selected_tables/01-0.8.png" width="49%" alt="Quantitative comparison on DreamBench++">
</p>
<p align="center"><b>DreamBench++ (1,350 image-text pairs) Evaluation</b></p>

### Ablation Study & Scale Sensitivity Analysis

<p align="center">
  <img src="image_comparison_for_paper/ablation_figures/175-05.png" width="100%" alt="Qualitative ablation">
</p>
<p align="center">
  <img src="tables_for_paper/selected_tables/03_ablation.png" width="54%" alt="Ablation study">
  <img src="tables_for_paper/selected_tables/04_scale_sensitivity.png" width="44%" alt="Scale sensitivity">
</p>

## Conclusion

### Summary & Takeaways

- We can **reutilize IP-Adapter** for style/subject-driven personalization via **LLM-based semantic projection** and the **Single-Stream Gate**.
- We reduced unwanted attribute transfer and conditioning interference for **a better balance between identity preservation and prompt fidelity**.
- We can see remarkable qualitative/quantitative gains over training-free baselines and performance comparable to training-based methods, especially on **DreamBench++ (benchmark for both subject and style)**.
- Our **main contribution** is lowering data preparation and compute costs by reusing IP-Adapter **without requiring subject-specific fine-tuning**.

## Acknowledgments

This research was supported by the MSIT (Ministry of Science, ICT), Korea, under the National Program for Excellence in AI, supervised by the IITP (Institute of Information & communications Technology Planing & Evaluation) in 2026 (2026-0-00093).
