# LLM-Guided Weighted Contrastive Learning with Topic-Aware Masking for Efficient Domain Adaptation: A Case Study on Pulp-Era Science Fiction

**Sujin Kang** · Department of English Language and Literature, Kyungpook National University<br>
*Electronics* **2025**, 14(17), 3351 · Published 22 August 2025 · Open access (CC BY 4.0)

[![Article DOI](https://img.shields.io/badge/Electronics-10.3390%2Felectronics14173351-1f6feb.svg)](https://doi.org/10.3390/electronics14173351)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24910153.svg)](https://doi.org/10.5281/zenodo.24910153)
[![Project site](https://img.shields.io/badge/site-sjkkang.github.io%2FSF--ProbeEval-2ea44f.svg)](https://sjkkang.github.io/SF-ProbeEval/)
[![Code: MIT](https://img.shields.io/badge/code-MIT-yellow.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA.md)

**SF-ProbeEval** is the benchmark, code and data repository of this article. It releases the first probing benchmark for sentence representations of early 20th-century science-fiction prose, together with the topic-modelling, masking, pair-generation and filtering pipeline, the LLM prompts, the training configuration, the expert-validation set, and the result tables.

**Project site:** https://sjkkang.github.io/SF-ProbeEval/ (benchmark explorer, interactive results, human validation, pipeline)

## Abstract

Domain adaptation of pre-trained language models remains challenging, especially for specialized text collections that include distinct vocabularies and unique semantic structures. Existing contrastive learning methods frequently rely on generic masking techniques and coarse-grained similarity measures, which limit their ability to capture fine-grained, domain-specific linguistic nuances. This paper proposes an enhanced domain adaptation framework by integrating weighted contrastive learning guided by large language model (LLM) feedback and a novel topic-aware masking strategy. Specifically, topic modeling is utilized to systematically identify semantically crucial domain-specific terms, enabling the creation of meaningful contrastive pairs through three targeted masking strategies: single-keyword, multiple-keyword, and partial-keyword masking. Each masked sentence undergoes LLM-guided reconstruction, accompanied by graduated similarity assessments that serve as continuous, fine-grained supervision signals. Experiments conducted on an early 20th-century science fiction corpus demonstrate that the proposed approach consistently outperforms existing baselines, such as SimCSE and DiffCSE, across multiple linguistic probing tasks within the newly introduced SF-ProbeEval benchmark. Furthermore, the proposed method achieves these performance improvements with significantly reduced computational requirements, highlighting its practical applicability for efficient and interpretable adaptation of language models to specialized domains.

**Keywords:** domain adaptation; contrastive learning; large language models; efficient AI; model optimization; neural networks; computational efficiency

## Highlights

- **SF-ProbeEval**: five expert-validated probing tasks (8,400 items) for pulp-era science fiction, the first benchmark of its kind.
- **Topic-aware masking + graded LLM supervision**: BERTopic selects domain-critical words; GPT-4.1-mini reconstructs and scores each pair (0–5), and the score weights the contrastive loss.
- **Efficient**: two training epochs on one GPU; about USD 2 of LLM calls for a 35,000-sentence corpus.
- **Consistent gains** over SimCSE and DiffCSE for both BERT (63.07% average) and RoBERTa (58.29%), with significant micro-average improvements (*p* < 0.001).
- **Validated supervision**: three experts, ICC(2,k) = 0.975; GPT–expert *r* = 0.607.

---

## Overview

Pre-trained encoders such as BERT and RoBERTa lose accuracy on specialised text collections whose vocabulary, style and semantic relations differ from general-domain data. Pulp-era science fiction, the stories of *Amazing Stories* (1926–1931), is such a collection: period lexicon (*ray*, *apparatus*, *space-ship*), elaborate syntax, and OCR-borne orthography.

The framework adapts an encoder in **two training epochs** by combining

1. **Topic-aware masking.** BERTopic (30 topics) identifies domain-critical terms; sentences are masked with *single-keyword*, *multiple-keyword* or *partial-keyword* strategies.
2. **LLM-guided reconstruction and graded similarity.** GPT-4.1-mini fills the masks and scores each original/reconstructed pair on a 0–5 rubric.
3. **Weighted contrastive learning.** The graded score weights the contrastive objective, combined with a replaced-token-detection (RTD) loss: `L = L_contrast + λ · L_RTD`.

![Workflow](docs/images/Figure1_workflow.png)
*Figure 1. (A) LLM-guided contrastive pair generation from the domain corpus. (B) Weighted contrastive learning with RTD.*

**Masking strategies** (article Appendix A.2)

| Strategy | Original | Masked |
|---|---|---|
| Single keyword | At least, I have employed a **ray** destructive to haemoglobin—the red blood cells. | …employed a `<mask>` destructive to haemoglobin… |
| Multiple keywords | The **orbit** of this **planet** was assuredly interior to the orbit of the earth … has any **satellite** at all. | The `<mask>` of this `<mask>` … has any `<mask>` at all. |
| Partial keyword | in four great cones, or **space-ships**, to establish themselves upon earth. | …or `<mask>`ships, to establish… |

**Graded LLM similarity** (article Table A1)

| Original | LLM reconstruction | Score |
|---|---|:-:|
| We established ourselves with our **apparatus** in a building… | …with our **equipment** in a building… | 5 |
| They wouldn't have the **information** to give the Hans… | They wouldn't have the **technology** to give the Hans… | 4 |
| The **gas** for this purpose is drawn from a hole tapped through the cliff. | The **pipe** for this purpose is drawn… | 3 |
| Suppose a great **star** from outside should come into the **solar system**? | Suppose a great **ship** from outside should come into the **harbor**? | 2 |

## The benchmark

Five SentEval-style probing tasks built from the corpus, generated automatically and validated by three specialists in English literature (each item checked by at least two).

| Task | What it probes | Classes | Test *N* |
|---|---|---:|---:|
| **Word Contents** | lexical content retained in the sentence vector | 5 | 350 |
| **Tree Depth** | syntactic depth of vintage prose (depth 5–12) | 8 | 360 |
| **BShift** | sensitivity to local word-order inversion | 2 | 600 |
| **SOMO** | semantic odd-man-out in SF contexts | 2 | 600 |
| **Coord_Inv** | inversion of coordinate clauses | 2 | 594 |

Splits, label distributions, construction and licence: **[DATA_CARD.md](DATA_CARD.md)**.

```text
# data/Probing Task Set/bshift.txt   (split \t label \t sentence)
tr	O	It was the chemistry and physics lab .
```

## Main results

Probing accuracy (%) on SF-ProbeEval (article Table 3; `results/table3_main_comparison.csv`).

| Encoder | Method | Word Cont. | Tree Depth | BShift | SOMO | Coord_Inv | **Avg** |
|---|---|---:|---:|---:|---:|---:|---:|
| BERT | BERT-base | 47.14 | **19.72** | 67.50 | 63.33 | 79.80 | 55.50 |
| | SimCSE | 71.43 | 17.78 | 64.17 | 59.50 | 69.87 | 56.55 |
| | DiffCSE | 73.71 | 13.33 | 62.67 | 61.67 | 67.17 | 55.71 |
| | **Proposed** | **79.71** | 18.33 | **69.67** | **67.00** | **80.64** | **63.07** |
| RoBERTa | RoBERTa-base | 56.00 | **20.00** | **67.17** | 55.17 | 72.90 | 54.25 |
| | SimCSE | 74.86 | 13.89 | 48.33 | **60.67** | 48.99 | 49.35 |
| | DiffCSE | 78.29 | 15.28 | 53.33 | 58.33 | 51.52 | 51.35 |
| | **Proposed** | **80.86** | 13.33 | 66.67 | 56.50 | **74.07** | **58.29** |

- With identical training data (Table 4, `results/table4_controlled_comparison.csv`) the proposed method exceeds SimCSE / DiffCSE by **+5.51 / +3.01** points (BERT) and **+9.11 / +6.85** points (RoBERTa).
- Micro-averaged gains over the original encoders are significant for both architectures (McNemar exact test, *p* < 0.001; Holm–Bonferroni per task; `results/tableA4_mcnemar.csv`).
- Training cost: 2 epochs, batch 64, one A100 GPU; LLM pre-processing for the 35,000-sentence corpus ≈ USD 2.

![t-SNE](docs/images/Figure2_tsne.png)
*Figure 2. t-SNE of sentence embeddings for five BERTopic clusters (Neptunian Cataclysm, Scientific Crime Trial, Carnivorous Creatures, Rocket Propulsion Engineering, Court Rituals). Top: original encoders; bottom: adapted with the proposed framework.*

## Topic landscape

BERTopic over 18,598 paragraphs yields 30 topics (article Appendix C); their c-TF-IDF keywords form the domain lexicon used for masking. Labels, sizes and top keywords: [`results/bertopic_topic_keywords.csv`](results/bertopic_topic_keywords.csv). The project site has an [interactive topic map](https://sjkkang.github.io/SF-ProbeEval/#topics).

## Human validation of the LLM supervision

250 sentence pairs (50 per score level) were rated by three experts on the same 0–5 rubric (`data/expert_annotations/`, `results/tableA5_human_validation.csv`).

| Statistic | Value |
|---|---|
| Inter-rater ICC(2,k) | 0.975 |
| Krippendorff's α (interval / ordinal) | 0.929 / 0.918 |
| GPT-4.1-mini vs expert mean, Pearson *r* [95% CI] | 0.607 [0.522, 0.680] |
| Spearman ρ [95% CI] | 0.638 [0.561, 0.704] |
| MAE / RMSE / mean bias (GPT − expert) | 0.987 / 1.343 / −0.347 |

## Repository structure

```text
SF-ProbeEval/
├── data/
│   ├── Probing Task Set/            # five probing tasks (SentEval format)
│   └── expert_annotations/          # 250-pair validation set
├── src/
│   ├── sf_topic_pipeline/           # extraction, topic modelling, masking, pairs, infilling, filtering
│   └── evaluation/                  # expert-annotation sampling
├── prompts/                         # GPT-4.1-mini infilling and similarity-scoring prompts (Appendix A.1)
├── configs/training.yaml            # hyperparameters (Table 1, Section 3.6)
├── results/                         # Tables 3, 4, A2, A4, A5 and BERTopic keywords as CSV
├── scripts/                         # environment setup, full pipeline, topic analysis
├── docs/                            # project site (GitHub Pages) and figures
├── DATA_CARD.md  CITATION.cff  CHANGELOG.md
└── LICENSE (code, MIT)  LICENSE-DATA.md (data, CC BY 4.0)
```

## Reproducing the pipeline

```bash
git clone https://github.com/sjkkang/SF-ProbeEval.git
cd SF-ProbeEval
./scripts/setup_environment.sh          # venv + requirements + NLTK/spaCy data
source venv/bin/activate

# Full pipeline: extraction → topic modelling → masking → pairs → filtering → expert sample
INPUT_DATA_DIR=/path/to/amazing_stories ./scripts/run_full_pipeline.sh

# Or step by step
python -m src.sf_topic_pipeline.topic_modeling --help
python -m src.sf_topic_pipeline.topic_masking --help
python -m src.sf_topic_pipeline.pair_generation --help
python -m src.sf_topic_pipeline.filter_pairs --help
```

The raw stories are not redistributed; they can be obtained from the Internet Archive's [*Amazing Stories* collection](https://archive.org/details/amazingstoriesmagazine). LLM calls use the prompts in `prompts/` with the settings in `configs/training.yaml` (model GPT-4.1-mini, temperature 0.1, 3 retries).

**Probing evaluation.** The task files can be read directly by SentEval's probing classes (`split \t label \t sentence`). Classifiers are trained on `tr`, tuned on `va`, and accuracy is reported on `te`.

### Pre-processing settings (for topic modelling only)

Lower-casing, NLTK stop-word removal, WordNet lemmatisation, minimum word length 3, ≥ 70% alphabetic characters per paragraph, contraction expansion, and normalisation of archaic hyphenation (*to-morrow* → *tomorrow*). Sentences used for contrastive training keep their original orthography.

## Extensions in progress

The framework and benchmark are being extended along the directions set out in the article's conclusion: confidence-aware weighting from multiple LLM judgements, open-weight LLM scoring, and transfer from fiction to other registers of the same magazines (readers' letters and editorial replies) within ongoing research on pulp-magazine culture. Updates will be released here with new versions.

## Citation

```bibtex
@article{kang2025sfprobeeval,
  author  = {Kang, Sujin},
  title   = {{LLM-Guided Weighted Contrastive Learning with Topic-Aware Masking for Efficient Domain Adaptation: A Case Study on Pulp-Era Science Fiction}},
  journal = {Electronics},
  volume  = {14},
  number  = {17},
  pages   = {3351},
  year    = {2025},
  doi     = {10.3390/electronics14173351}
}
```

To cite the benchmark, code and data release (v1.1.0, archived on Zenodo):

> Kang, Sujin. 2026. *SF-ProbeEval: benchmark, code and data for “LLM-Guided Weighted Contrastive Learning with Topic-Aware Masking for Efficient Domain Adaptation: A Case Study on Pulp-Era Science Fiction”* (v1.1.0). Zenodo. https://doi.org/10.5281/zenodo.24910153

```bibtex
@software{kang2026sfprobeeval_v110,
  author    = {Kang, Sujin},
  title     = {SF-ProbeEval: benchmark, code and data for ``LLM-Guided Weighted Contrastive Learning with Topic-Aware Masking for Efficient Domain Adaptation: A Case Study on Pulp-Era Science Fiction''},
  version   = {v1.1.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24910153},
  url       = {https://doi.org/10.5281/zenodo.24910153}
}
```

GitHub's “Cite this repository” button uses [`CITATION.cff`](CITATION.cff).

## Licence

Code: [MIT](LICENSE). Benchmark data, annotations and result tables: [CC BY 4.0](LICENSE-DATA.md). The benchmark contains sentence-level excerpts from *Amazing Stories* (1926–1931) as digitised by the Internet Archive; no complete stories are redistributed.

## Contact

Sujin Kang, Department of English Language and Literature, Kyungpook National University — kangsujin@knu.ac.kr
