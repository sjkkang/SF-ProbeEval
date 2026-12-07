# Changelog

## Unreleased

- Zenodo DOI of v1.1.0 (10.5281/zenodo.24910153) added to README, CITATION.cff and the project site.

## v1.1.0 — 2026-12-07

Archived on Zenodo: https://doi.org/10.5281/zenodo.24910153

Public research release accompanying Kang (2025), *Electronics* 14(17):3351.

### Added
- Project site (GitHub Pages, `docs/`): overview, benchmark explorer, interactive results, human-validation browser, pipeline, citation.
- `DATA_CARD.md`: task definitions, splits, label distributions, construction, intended use.
- `prompts/`: GPT-4.1-mini infilling and similarity-scoring prompts (article Appendix A.1).
- `configs/training.yaml`: training and LLM settings (article Table 1, Section 3.6).
- `results/`: article Tables 3, 4, A2, A4 and A5 as CSV; BERTopic topic sizes and keywords.
- Interactive topic map, high-resolution Figure 1, enlargeable Figure 2 panels on the site.
- `docs/images/Figure2_tsne.png`: embedding figure of the article.
- `scripts/build_site_data.py`: regenerates the site data from the repository files.
- `LICENSE` (code, MIT), `LICENSE-DATA.md` (data, CC BY 4.0), `CITATION.cff`, `.zenodo.json`, `requirements.txt`, `.gitignore`.

### Changed
- README rewritten as a research overview with figures, results and citation.
- Shell scripts: header comments use shell syntax; development dependencies installed directly.
- `scripts/analyze_topics.py`: input path read from `SF_PARAGRAPH_JSON` instead of a fixed local path.

### Removed
- macOS `.DS_Store` files.

## v1.0.0 — 2025-08-22

Data and pipeline released with the article: five probing tasks, 250-pair expert-annotation set, topic-modelling / masking / pair-generation / filtering pipeline, workflow figure.
