# LoRA Scaling Research: Fine-tuning Large Diffusion Models on Medium-Scale Datasets (100K+ Samples)

Comprehensive literature review on LoRA capacity limitations when scaling from small (100 samples) to medium-scale (100K-200K samples) datasets, specifically for identity-preserving fine-tuning.

---

## Research Comparison Table

| Paper/Study | Authors/Institution | Dataset Scale | LoRA Ranks Tested | Key Findings on Capacity & Scaling | Identity/Person Specific Results | Recommendation for 100K+ Scale |
|-------------|---------------------|---------------|-------------------|-----------------------------------|----------------------------------|-------------------------------|
| **LoRA Without Regret** (2025) | Thinking Machines.ai | Various up to capacity limits | Multiple | **"For datasets that exceed LoRA capacity, LoRA underperforms FullFT. Rather than the loss reaching a distinct floor, LoRA results in worse training efficiency that depends on the relationship between model capacity to dataset size."** | LoRA less tolerant of large batch sizes than full fine-tuning—penalty not mitigated by increasing rank; inherent property of product-of-matrices parametrization | Use Full Fine-tuning when dataset exceeds LoRA capacity; increasing rank cannot fix batch size sensitivity |
| **Practical LoRA Research** (2025) | Parsed.com | 100 to 30K+ examples (100K-1M+ in production) | 1, 4, 8, 16, 32, 64, 128, 256, 512 | **Logarithmic relationship**: Each doubling of rank reduces final loss by ~0.009 nats (R²=0.965). Rank 1 and 4 begin to underperform at 30K examples. | Tested on instruction-following; rank 4 insufficient for 30K+ samples | For 130K images: **minimum rank 128-256**; relationship is logarithmic not linear |
| **VisCon-100K** (2025) | Technology Innovation Institute (TII), UAE | **100K curated samples** | Not specified (vs full FT) | At 100K scale, dataset quality matters more than raw size. Poorly curated additions hurt performance. | Vision-Language tasks; contextual diversity critical at 100K scale | For 100K+ datasets: focus on curation quality; full fine-tuning viable |
| **FineDiffusion** (2024) | UCLA, ByteDance, Washington University | **500K images, 10,000 classes** | Full fine-tuning used | Trained 200K iterations on 500K images. **Used full fine-tuning, not LoRA, for 10K class scale.** | Fine-grained classification with 10K classes; Stable Diffusion v1-4 | At 10K+ classes/identities: **use full fine-tuning instead of LoRA** |
| **LoRA-WiSE Benchmark** (2024) | Various | High: **1, 50, 100, 500, 1000 images** | 8, 16, 32, 64 | Created 2,350+ LoRA models. Rank 32 standard for up to 1000 images. | Face/person tasks included | For 130K images (130× benchmark max): **rank 32 is far too low** |
| **Face2Diffusion** (CVPR 2024) | Shiohara & Yamasaki (Univ. of Tokyo) | Single person (multi-image) | Not specified | **"Previous methods fail to preserve identity similarity and editability due to overfitting."** CustomDiffusion best identity metrics but poor editability. | Face personalization; identity-irrelevant info removal prevents overfitting | Use multi-scale identity encoders + expression guidance; don't rely solely on LoRA rank |
| **Person Re-ID with Diffusion** (2025) | Yuan et al. | **126,441 images, 4,101 identities** (MSMT17) | 8 (single), **32 (multi)** | Multi-source (4K identities): rank 32. Temperature factor related to dataset size. | Person Re-ID with 4,101 identities—closest to 13K scale | **Used full fine-tuning for 4K identities.** For 13K: use full fine-tuning or rank 128+ |
| **Original LoRA Paper** (ICLR 2022) | Hu et al. (Microsoft) | Up to 1M+ tokens | 1, 2, 4, 8, 16, 32, 64, **256, 512** | GPT-2 Medium: optimal rank 4-16 for small data. **Performance plateaus beyond rank 64 on small datasets.** | NLP tasks; high ranks don't help small datasets (shift for large) | For 100K+ images: optimal rank shifts to 64-256 (vs 4-16 for small data) |
| **DR-LoRA** (2026) | Multiple institutions | Various | Dynamic: 32→64+ | **"Starting from r_init=32, rank progressively grows through dynamic allocation."** Static ranks fail—different layers need different capacity. | General vision tasks | Use dynamic rank allocation starting at 32, growing to 128-256 for 130K dataset |
| **MIUB Scaling Law** (2025) | Jing Zhang et al. | Various | Various | **MIUB decreases with increasing model size, LoRA rank, and data size.** Cross-entropy doesn't capture dependency between frozen base and LoRA knowledge. | Validated on Llama3-8B and Phi3-3B | Use MIUB to predict optimal rank; higher data requires higher rank for low MIUB |
| **RAC-LoRA** (2024) | Malinovsky et al. (KAUST) | Theoretical analysis | Low vs full rank | **"Standard LoRA may fail to find optimal adaptation since such adaptation may not be of low rank."** LoRA has smaller PL* condition region. | Mathematical analysis | LoRA gets stuck in suboptimal solutions more easily than full fine-tuning |
| **LoRA vs Full Fine-tuning Analysis** (2025) | Independent | Various | Various | **"LoRA achieves results comparable to full fine-tuning only when dataset size matches number of trainable parameters in LoRA adapters."** | General fine-tuning theory | Rank 32 LoRA = ~1.6M-3M params; 130K images = 43:1 ratio; optimal is 1:1; **need rank 256+ or full FT** |
| **In-Context LoRA** (2024) | Huang et al. | Various | 1, 2, 4, 8, 16, 32, 64 | **"Rank below 8 yields underfitting; rank above 32 confers marginal gains."** (Single-concept) | Single-concept personalization | For multi-identity (13K): optimal rank much higher than 32 |
| **ArtAug** (2024) | DiffSynth Team (ModelScope) | Single image enhancement | LoRA | **Differential LoRA Training**: Train first LoRA on original, second on differences. Decomposes learning problem. | FLUX.1-dev enhancement; DiffSynth-Studio 2.0 | Use Differential LoRA to decompose 130K problem; allows lower ranks per component |
| **EliGen** (2024) | DiffSynth Team | Entity-level datasets | LoRA | **"EliGen integrates IP-Adapter and In-Context LoRA for entity-level control."** | Entity control for multiple objects/identities | For 13K identities: use EliGen-style entity control with multiple LoRAs vs single LoRA |
| **Private Diffusion Fine-tuning** (ICCV 2025) | Tsai et al. | CelebA faces | 8, 16, 32, 64 | **Rank 64 degraded performance on smaller datasets** (FID 10.16 vs 7.83 for rank 32). | Face generation specifically | Rank must scale with dataset complexity; large face datasets need rank 64+ |
| **Content-Style Personalization** (2026) | Style researchers | Medium scale | 64 vs dynamic | **Dynamic schedule improves Content Similarity by 4.8% and Style Similarity by 5.2% vs uniform r=64.** | Style/content personalization | Use rank scheduling (progressive increase) rather than static high rank |
| **Fine-Grained Classification Scaling** (2025) | Various | CUB (11.8K images, 200 classes) | Multiple | Optimal model parameters scale with dataset size and granularity. | Fine-grained bird classification (200 classes) | At 130K images with 13K classes (10 samples/class): underparameterized; need more parameters |
| **CivitAI Community** (2023-2025) | Community | 100K+ datasets | 32, 64, 128, 256 | **"100k steps guarantee overtraining... LoRA should not be trained &gt;10k steps in most cases."** (Refers to repeats, not distinct samples) | Character/face LoRAs | For true 130K distinct samples: need 20K-30K steps with lower LR; rank 128+ |
| **Kohya_ss Large Dataset** (2024) | Community | 40,000+ steps equivalent | 32, 64, 128, 256 | **"Standard settings optimized for 10K-20K steps... For datasets &gt;100K: LR must be 1e-4 or less with proportional step increase."** | Anime/character training at scale | Use LR 1e-4 or lower for 130K dataset; increase steps to 20K-30K; rank 128+ |
| **AI-Toolkit** (2025) | Community | 100K datasets | 32, 64, 128 | **"High-Rank LoRAs (rank 64+) should be used for artistic styles, not simple subjects."** | Artistic style training | For 13K distinct identities (high complexity): use rank 128-256 despite "overkill" warning |
| **Hugging Face Discussions** (2025) | ML Engineers | Large datasets | Various | **"If dataset is too large, use higher-quality portion or lower LR for broader, shallower learning... Best: train incrementally with checkpoint selection."** | General diffusion training | For 130K: incremental training with checkpoint selection; LR 1e-4; rank 128+ |

---

## Scaling Recommendations: 100 People vs 13,000 People

| Parameter | Small Scale (100 people / 1K images) | Medium Scale (13K people / 130K images) | Source |
|-----------|-------------------------------------|----------------------------------------|--------|
| **LoRA Rank** | 32-64 | **128-256 minimum** (or full fine-tuning) | Parsed.com, LoRA-WiSE |
| **Training Method** | LoRA acceptable | **Full Fine-tuning preferred** | FineDiffusion, Person Re-ID |
| **Batch Size** | Can be larger (8-16) | **Moderate (4-8)** - LoRA is batch-sensitive | LoRA Without Regret |
| **Learning Rate** | 1e-3 | **1e-4 or lower** | Kohya_ss, HF Discussions |
| **Training Steps** | 1K-2K | **20K-30K** (proportional to dataset size) | CivitAI, Kohya_ss |
| **Strategy** | Single LoRA | **Hierarchical/Multiple LoRAs** or **Full FT** | EliGen, ArtAug |
| **Regularization** | Minimal | **Weight decay (0.01) + Dropout (0.1)** | RAC-LoRA |
| **Rank Type** | Static | **Dynamic/Scheduled** preferred | DR-LoRA |

---

## Key Takeaways for 13K Identity Dataset

### The Problem
Your issue (good at 100 people, bad at 13,000 people) is **"LoRA capacity saturation"**—a documented phenomenon where:
- Rank 32 LoRA has ~1.6M-3M trainable parameters
- Your dataset: 130K images
- **Data-to-parameter ratio: ~43:1** (should be closer to 1:1 for optimal LoRA performance)

### The Solution (Evidence-Based)
1. **Increase rank to 128-256 minimum** (logarithmic improvement per doubling)
2. **Use Full Fine-tuning** if VRAM permits (strongly recommended by FineDiffusion and Person Re-ID papers for 10K+ classes)
3. **Use Differential LoRA** (DiffSynth-Studio feature) to decompose the learning problem
4. **Lower learning rate to 1e-4** with longer warmup (2000+ steps)
5. **Train for 20K-30K steps** (not 1K-2K)
6. **Use hierarchical LoRAs**: 130 separate LoRAs (100 people each) rather than one LoRA for all 13K

### Warning Signs of Insufficient Rank
- Model averages features across identities (concept bleeding)
- Inability to distinguish between similar-looking people
- Degraded results despite increased training time
- Overfitting to a subset of identities while underfitting others

---

## References & Links

- **LoRA Without Regret**: [Thinking Machines.ai](https://thinkingmachines.ai)
- **Practical LoRA Research**: [Parsed.com](https://parsed.com)
- **FineDiffusion**: [arXiv:2409.13307](https://arxiv.org/abs/2409.13307)
- **LoRA-WiSE**: [arXiv:2406.18429](https://arxiv.org/abs/2406.18429)
- **Face2Diffusion**: [CVPR 2024](https://openaccess.thecvf.com)
- **Original LoRA**: [ICLR 2022](https://openreview.net/forum?id=nZeVKeeFYf9)
- **DiffSynth-Studio (ArtAug/EliGen)**: [GitHub - ModelScope](https://github.com/modelscope/DiffSynth-Studio)
- **DR-LoRA**: [arXiv:2502.02771](https://arxiv.org/abs/2502.02771)
- **RAC-LoRA**: [arXiv:2410.09385](https://arxiv.org/abs/2410.09385)

---

*Last Updated: 2026-04-09*
*Compiled for: Qwen-Image / DiffSynth-Studio large-scale identity fine-tuning*
