<div align="center">

<h1>Dep2C: Dependency-Aware Credit Assignment and Coordinated Decoding in Masked Image Generation</h1>

<p><strong>Accepted to ICLR 2027</strong></p>

<p>
  Lin Xu<sup>1</sup>,
  Lanxiang Zhou<sup>2</sup>,
  Mingfeng Lin<sup>1</sup>,
  Changfeng Sun<sup>1</sup>,
  Liang Han<sup>1*</sup>,
  Zhixiang He<sup>2†</sup>
</p>

<p>
  <sup>1</sup>Harbin Institute of Technology, Shenzhen &nbsp;&nbsp;
  <sup>2</sup>China Telecom Artificial Intelligence Technology (Beijing) Co., Ltd.<br>
  <sup>*</sup>Primary Corresponding Author &nbsp;&nbsp; <sup>†</sup>Secondary Corresponding Author
</p>

<p>
  <a href="#-citation"><img src="https://img.shields.io/badge/ICLR%202027-Paper-blue" alt="Paper"></a>
  <a href="#-citation"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg" alt="arXiv"></a>
  <a href="#-released-checkpoints"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-yellow" alt="Checkpoints"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="License"></a>
</p>

</div>

---

## 📢 News

- **[2027]** 🎉 **Dep2C** has been accepted to **ICLR 2027**!
- **[2027]** 🤗 Released the **Lumina-DiMOO Dep2C-Credit LoRA** (`step-3800`) and **Show-o Dep2C-Credit Checkpoint** (`step-400`)!
- **[Coming Soon]** Training and evaluation code scripts are being organized and will be released soon.

---

## 📌 Overview

Masked Generative Models (MGMs) enable efficient text-to-image synthesis through iterative parallel decoding over discrete visual tokens, yet face two fundamental limitations when token decisions are treated in isolation:
1. **Coarse-Grained Credit Assignment (RL Post-Training)**: Existing RL methods optimize iterative unmasking with image-level rewards and stage-level schedules, assigning similar credit to tokens committed at the same step despite their unequal downstream influence on subsequent predictions.
2. **Incompatible Joint Commitment (Parallel Decoding)**: Standard confidence-based revealing commits high-confidence masked tokens simultaneously without checking whether they depend on one another, preventing mutually coupled positions from conditioning on each other's newly revealed context.

<p align="center">
  <img src="assets/motivation.png" width="85%" alt="Motivation of Dep2C"><br>
  <em><b>Figure 1: Motivation of Dep2C.</b> (a) Unequal downstream token importance across decoding steps. (b) Incompatible joint commitment of strongly dependent tokens within the same step.</em>
</p>

We identify **token dependency** as a unified perspective connecting both problems—with complementary principles across training and inference:
> **Strong inter-step dependencies should be emphasized during training, whereas strong intra-step dependencies should be avoided during parallel decoding.**

Building on this insight, we propose **Dep2C**, a dependency-aware framework comprising **Dep2C-Credit** for fine-grained RL credit assignment and **Dep2C-Decoding** for coordinated parallel decoding. Both components derive dependency signals directly from the model's internal attention **without additional forward passes** and can be applied independently or jointly.

### ✨ Key Highlights

- **Unified Attention-Derived Dependency Perspective**: Reuses upper-layer Transformer attention from existing forward passes to capture *inter-step downstream responsibility* during RL post-training and *intra-step joint compatibility* during parallel decoding, requiring no architectural modifications or extra model evaluations.
- **Dep2C-Credit (Fine-Grained Hierarchical Credit Allocation)**: Traces discounted dependencies from future prompt-relevant predictions back to previously committed tokens, reallocating image-level advantages across both decoding steps and individual tokens while improving RL optimization stability. Token-remasking counterfactual experiments confirm a strong rank correlation between our dependency score and true downstream prediction influence, with Spearman $\rho = 0.719$.
- **Dep2C-Decoding (Training-Free Coordinated Parallel Decoding)**: Combines prediction confidence with dependency degree to prioritize structurally central tokens, while applying quota-driven adaptive pairwise dependency constraints under the original reveal schedule. On frozen **Lumina-DiMOO**, 8-step **Dep2C-Decoding** (`82.35` on DPG-Bench) already surpasses 64-step confidence decoding (`81.87`).
- **Consistent Improvements Across Backbones**:
  - **GenEval**: Reaches **0.86** on **Show-o** (`+0.19` over pretrained `0.67`, `+0.08` over Mask-GRPO `0.78`) and **0.92** on **Lumina-DiMOO** (`+0.07` over pretrained `0.85`, `+0.04` over TraceGRPO and Mask-GRPO `0.88`).
  - **DPG-Bench**: Reaches **84.37** on **Show-o** (`+1.84` over pretrained) and **83.69** on **Lumina-DiMOO** (`+1.82` over pretrained), while preserving or improving perceptual quality across **DeQA**, **ImageReward**, **HPSv3**, and **UniPercept**.

---

## 🧠 Methodology

<p align="center">
  <img src="assets/framework.png" width="95%" alt="Overview of the Dep2C Framework"><br>
  <em><b>Figure 2: Overview of Dep2C.</b> (a) <b>Dep2C-Credit</b> traces downstream dependencies for hierarchical credit allocation. (b) <b>Dep2C-Decoding</b> coordinates parallel commitment through dependency-aware prioritization and compatibility-constrained selection.</em>
</p>

### 1. Attention-Derived Dependency Modeling

At decoding step $s$, let $\mathcal{M} _ s$ denote masked token indices and $\overline{A} _ s$ denote internal attention averaged over $H$ heads and upper Transformer layers $\mathcal{L}$:
- **Inter-Step Dependency**: Given $E$ prompt entities with token spans $\mathcal{P} _ e$, we compute entity-normalized semantic relevance $\alpha _ {s,m}^{(e)}$ from masked-to-prompt attention $A _ s^{M \to P}$, and measure how strongly prompt-relevant masked queries depend on a previously committed token $k$:

  $$f _ {s,k} = \frac{1}{E} \sum _ {e=1}^{E} \sum _ {m \in \mathcal{M} _ s} \alpha _ {s,m}^{(e)} A _ {s,m}^{M \to C _ k}$$

- **Intra-Step Dependency**: Using masked-to-masked attention $A _ s^{M \to M}$, we construct an undirected weighted dependency graph over $\mathcal{M} _ s$ with $D _ {s,ii} = 0$, symmetric edge weights, and node dependency degree:

  $$D _ {s,ij} = \frac{1}{2}\left(A _ {s,ij}^{M \to M} + A _ {s,ji}^{M \to M}\right), \qquad d _ {s,i} = \sum _ {j \in \mathcal{M} _ s} D _ {s,ij}$$

### 2. Dep2C-Credit: Inter-Step Dependency for Credit Assignment

1. **Dependency-Based Importance Estimation**: For a token $k \in \mathcal{I} _ t$ committed at step $t$, we accumulate its discounted downstream dependencies along the trajectory:

   $$F _ k = \sum _ {s=t+1}^{T-1} \gamma^{s-t-1} f _ {s,k}$$

   and clip extreme outliers at the $\eta$-quantile of positive scores to obtain $\widetilde{F} _ k$.
2. **Hierarchical Credit Allocation**: Using step mean importance $q _ t = \frac{1}{n _ t} \sum _ {k \in \mathcal{I} _ t} \widetilde{F} _ k$, credit is factorized into a **step budget** $a _ t \propto (q _ t + \epsilon _ F)^{\beta _ t}$ and a **within-step weight** $b _ {t,k} \propto (\widetilde{F} _ k + \epsilon _ F)^{\beta _ s}$, producing globally scale-preserving token weights:

   $$w _ {t,k} = \frac{N}{n _ t} a _ t b _ {t,k}, \qquad \frac{1}{N} \sum _ t \sum _ {k \in \mathcal{I} _ t} w _ {t,k} = 1$$

3. **Token-Weighted RL**: Group-normalized multi-reward advantages $\widehat{A} _ g$ are redistributed to individual token commitments via stop-gradient weights $\widehat{A} _ {g,t,k} = \widehat{A} _ g \, \operatorname{sg}(w _ {g,t,k})$ for fine-grained policy optimization.

### 3. Dep2C-Decoding: Intra-Step Dependency for Coordinated Decoding

1. **Dependency-Aware Prioritization**: Candidate masked positions $i \in \mathcal{M} _ t$ are prioritized by combining sampled token confidence $c _ {t,i}$ with mean-normalized dependency degree $\overline{d} _ {t,i}$:

   $$s _ {t,i} = c _ {t,i} \, \overline{d} _ {t,i}^{\,\beta _ d}$$

2. **Dependency-Constrained Selection**: Candidates are scanned in descending order of $s _ {t,i}$ and greedily accepted into the commit set $\mathcal{I} _ t$ only if $\max _ {j \in \mathcal{I} _ t} D _ {t,ij} \le \delta _ t$. A bounded quota-driven threshold search adapts $\delta _ t$ so that $|\mathcal{I} _ t| = n _ t$, preserving the exact reveal schedule and number of model forward passes.

---

## 📊 Experimental Results

### 1. Compositional Correctness on GenEval

| Method | Single | Two Obj. | Count | Color | Position | Attr. | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Representative Text-to-Image Models* | | | | | | | |
| OmniGen | **0.99** | 0.86 | 0.64 | 0.85 | 0.31 | 0.55 | 0.70 |
| OmniGen2 | **0.99** | **0.96** | 0.74 | **0.98** | 0.71 | 0.75 | 0.86 |
| BAGEL | **0.99** | 0.94 | 0.81 | 0.88 | 0.64 | 0.63 | 0.82 |
| SANA-1.6B | **0.99** | 0.77 | 0.62 | 0.88 | 0.21 | 0.47 | 0.66 |
| FLUX.1-dev | 0.98 | 0.81 | 0.74 | 0.79 | 0.22 | 0.45 | 0.66 |
| Qwen-Image | **0.99** | 0.92 | **0.89** | 0.88 | **0.76** | **0.77** | **0.87** |
| *Show-o-based Methods* | | | | | | | |
| Show-o | 0.97 | 0.79 | 0.70 | 0.81 | 0.29 | 0.49 | 0.67 |
| Show-o + Mask-GRPO | **1.00** | 0.87 | 0.74 | 0.83 | 0.60 | 0.63 | 0.78 |
| **Show-o + Dep2C (Ours)** | 0.99 | **0.94** | **0.85** | **0.87** | **0.81** | **0.70** | **0.86 (+0.19)** |
| *Lumina-DiMOO-based Methods* | | | | | | | |
| Lumina-DiMOO | **0.99** | 0.93 | 0.79 | 0.88 | 0.80 | 0.73 | 0.85 |
| Lumina-DiMOO + TraceGRPO | **0.99** | 0.94 | 0.84 | **0.90** | 0.84 | 0.74 | 0.88 |
| Lumina-DiMOO + Mask-GRPO | **0.99** | 0.94 | 0.88 | 0.86 | 0.89 | 0.73 | 0.88 |
| **Lumina-DiMOO + Dep2C (Ours)** | **0.99** | **0.97** | **0.92** | 0.89 | **0.94** | **0.79** | **0.92 (+0.07)** |

### 2. Complex Prompt Following on DPG-Bench

| Method | Attribute ↑ | Other ↑ | Global ↑ | Entity ↑ | Relation ↑ | **Overall ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Representative Text-to-Image Models* | | | | | | |
| DALL-E 3 | 88.39 | 89.83 | **90.97** | 89.61 | 90.58 | 83.50 |
| FLUX.1-dev | 88.96 | 88.33 | 74.35 | **90.00** | 90.87 | 83.84 |
| Janus-Pro | 89.40 | 89.48 | 86.90 | 88.90 | 89.32 | **84.19** |
| OmniGen2 | **90.18** | **90.27** | 88.81 | 88.83 | 89.37 | 83.57 |
| *Show-o-based Methods* | | | | | | |
| Show-o | 89.42 | 88.24 | 83.81 | 88.18 | 88.01 | 82.53 |
| Show-o + Mask-GRPO | 89.01 | 88.42 | 89.24 | **90.88** | 88.93 | 83.45 |
| **Show-o + Dep2C (Ours)** | **89.66** | **90.08** | **92.87** | 89.31 | **89.95** | **84.37 (+1.84)** |
| *Lumina-DiMOO-based Methods* | | | | | | |
| Lumina-DiMOO | 88.73 | 89.40 | 88.60 | 87.13 | 88.55 | 81.87 |
| Lumina-DiMOO + TraceGRPO | 87.89 | 88.59 | **90.51** | **88.92** | 89.91 | 82.17 |
| Lumina-DiMOO + Mask-GRPO | 89.10 | 88.57 | 84.68 | 87.58 | 90.10 | 82.51 |
| **Lumina-DiMOO + Dep2C (Ours)** | **90.83** | **89.60** | 89.15 | 88.54 | **90.96** | **83.69 (+1.82)** |

### 3. Image Quality and Preference on DPG-Bench

| Method | DeQA ↑ | ImageReward ↑ | HPSv3 ↑ | UniPercept Aesth. ↑ | UniPercept Quality ↑ | UniPercept Struct. ↑ | **UniPercept Mean ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Show-o | 4.16 | 0.74 | 9.83 | 60.31 | 68.21 | 46.43 | 58.32 |
| Show-o + Mask-GRPO | 4.18 | 0.81 | 10.15 | 61.30 | 68.83 | **48.11** | **59.41** |
| **Show-o + Dep2C (Ours)** | **4.19** | **0.91** | **10.79** | **61.42** | **69.67** | 46.91 | 59.33 |
| Lumina-DiMOO | 4.04 | 0.85 | 11.75 | 61.16 | 69.04 | 45.19 | 58.46 |
| Lumina-DiMOO + TraceGRPO | 4.04 | 0.88 | 11.85 | 61.61 | 68.99 | 45.47 | 58.69 |
| Lumina-DiMOO + Mask-GRPO | 4.07 | 0.91 | 12.19 | 61.61 | **69.60** | 45.86 | 59.03 |
| **Lumina-DiMOO + Dep2C (Ours)** | **4.08** | **0.95** | **12.42** | **61.78** | 69.58 | **46.78** | **59.38** |

### 4. Component Ablation on Lumina-DiMOO

| Dep2C-Credit | Dep2C-Decoding | GenEval Overall ↑ | Two Obj. ↑ | Color ↑ | Position ↑ | Attr. ↑ | UniPercept Mean ↑ | IAA ↑ | IQA ↑ | ISTA ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| — | — | 0.88 | 0.94 | 0.86 | 0.89 | 0.73 | 53.57 | **52.36** | 75.16 | 33.18 |
| ✓ | — | 0.91 | 0.94 | **0.89** | 0.93 | **0.79** | 53.81 | 50.90 | 75.20 | 35.32 |
| — | ✓ | 0.88 | 0.93 | 0.88 | 0.90 | 0.71 | 53.66 | 52.22 | 75.00 | 33.77 |
| **✓** | **✓** | **0.92** | **0.97** | **0.89** | **0.94** | **0.79** | **54.13** | 51.18 | **75.29** | **35.91** |

### 5. Qualitative Comparisons

#### Compositional Generation on GenEval (Show-o & Lumina-DiMOO)

<p align="center">
  <img src="assets/qualitative.png" width="95%" alt="Qualitative Comparisons on GenEval"><br>
  <em><b>Figure 3: Qualitative comparisons on GenEval</b> across Show-o and Lumina-DiMOO backbones, showing improved spatial relations, attribute binding, and object counting over pretrained models and Mask-GRPO.</em>
</p>

#### Complex Prompt Following & Visual Quality on Show-o (CLIP Reward)

<p align="center">
  <img src="assets/qualitative_showo_clip_1.png" width="92%" alt="Qualitative Comparison on Show-o with CLIP Reward (Part 1)"><br>
  <img src="assets/qualitative_showo_clip_2.png" width="92%" alt="Qualitative Comparison on Show-o with CLIP Reward (Part 2)"><br>
  <em><b>Figures 4 & 5: Additional qualitative comparisons on Show-o with CLIP reward.</b> Compared with pretrained Show-o and Mask-GRPO, <b>Dep2C</b> captures complex prompt semantics while producing substantially sharper textures, richer details, and stronger structural coherence.</em>
</p>

#### Diverse Complex Generations on Lumina-DiMOO

<p align="center">
  <img src="assets/qualitative_lumina_more.png" width="90%" alt="Additional Qualitative Results of Dep2C on Lumina-DiMOO"><br>
  <em><b>Figure 6: Additional qualitative generations of Dep2C on Lumina-DiMOO</b> across diverse DPG-Bench prompts involving multi-object scenes, fine-grained visual text, and complex spatial/attribute compositions.</em>
</p>

---

## 🤗 Released Checkpoints

We release our **Dep2C-Credit** post-trained weights for both **Lumina-DiMOO** and **Show-o** (at $512 \times 512$ resolution), optimized with mixed rewards (**GenEval** `1.0` + **UnifiedReward** `0.2` + **HPSv3** `0.1` + **CLIP** `0.1`):

| Model | Base Backbone | Training Setup | Format | GenEval ↑ | DPG-Bench ↑ | Download |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Lumina-DiMOO + Dep2C** | [`Alpha-VLLM/Lumina-DiMOO`](https://huggingface.co/Alpha-VLLM/Lumina-DiMOO) | PEFT LoRA (`r=32, α=64`, Step 3800) | `safetensors` (~256 MB) | **0.92** | **83.69** | [🤗 Hugging Face](https://huggingface.co/Lin2408/Dep2C-Lumina-DiMOO-LoRA) |
| **Show-o + Dep2C** | [`showlab/show-o-512x512`](https://huggingface.co/showlab/show-o-512x512) | Full-Parameter (Step 400) | `safetensors` / `.pth` | **0.86** | **84.37** | [🤗 Hugging Face](https://huggingface.co/Lin2408/Dep2C-Show-o-Step400) |

<details>
<summary><b>Required Base Backbones & Tokenizers</b></summary>

<br>

| Backbone | Component | Official Hugging Face Repository |
| :--- | :--- | :--- |
| **Lumina-DiMOO** | Base Model & VQ-VAE | [`Alpha-VLLM/Lumina-DiMOO`](https://huggingface.co/Alpha-VLLM/Lumina-DiMOO) |
| **Show-o (512×512)** | Multimodal Backbone | [`showlab/show-o-512x512`](https://huggingface.co/showlab/show-o-512x512) |
| **Show-o** | VQ Tokenizer (MAGVIT-v2) | [`showlab/magvitv2`](https://huggingface.co/showlab/magvitv2) |
| **Show-o** | Text Tokenizer / LLM (Phi-1.5) | [`microsoft/phi-1_5`](https://huggingface.co/microsoft/phi-1_5) |

</details>

---

## 📝 Citation

If you find **Dep2C** helpful for your research, please consider citing our paper:

```bibtex
@inproceedings{xu2027dep2c,
  author    = {Xu, Lin and Zhou, Lanxiang and Lin, Mingfeng and Sun, Changfeng and Han, Liang and He, Zhixiang},
  title     = {{Dep2C}: Dependency-Aware Credit Assignment and Coordinated Decoding in Masked Image Generation},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027}
}
```

---

## 🙏 Acknowledgments

We sincerely thank the authors of [Lumina-DiMOO](https://github.com/Alpha-VLLM/Lumina-DiMOO), [Show-o](https://github.com/showlab/Show-o), Mask-GRPO, [TraceRL](https://arxiv.org/abs/2509.06949), [DAPD](https://arxiv.org/abs/2603.12996), [Flow-GRPO](https://arxiv.org/abs/2505.05470), [GenEval](https://github.com/djghosh13/geneval), [DPG-Bench](https://github.com/TencentQQGYLab/ELLA), [UnifiedReward](https://huggingface.co/CodeGoat24/UnifiedReward-qwen-7b), [HPSv3](https://huggingface.co/MizzenAI/HPSv3), and [UniPercept](https://arxiv.org/abs/2512.21675) for releasing their models and evaluation suites.
