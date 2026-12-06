# Data card — SF-ProbeEval

**SF-ProbeEval** is a probing benchmark for sentence representations of early
20th-century (pulp-era) science-fiction prose. It accompanies
Kang, S. (2025), *Electronics* 14(17), 3351,
[doi:10.3390/electronics14173351](https://doi.org/10.3390/electronics14173351).

## 1. Source

| | |
|---|---|
| Magazine | *Amazing Stories*, 1926–1931 |
| Digitisation | Internet Archive, [amazingstoriesmagazine](https://archive.org/details/amazingstoriesmagazine) |
| Corpus used in the study | 531 stories; ≈18,618 paragraph segments; ≈35,000 distinct sentences |
| Redistributed here | Sentence-level excerpts and derived labels only (no complete stories or issues) |
| Orthography | Original spelling, punctuation and line-break hyphenation of the OCR text are preserved (e.g. `con- centrated`), so that models are probed on the text as it survives in the digitised record |

## 2. Format

Each task file in `data/Probing Task Set/` follows the
[SentEval](https://github.com/facebookresearch/SentEval) probing format:
one item per line, three tab-separated fields.

```
<split>\t<label>\t<sentence>
```

`split` is `tr` (train), `va` (validation) or `te` (test). Probing classifiers
are fitted on `tr`, tuned on `va`, and reported on `te`. The test-set sizes
below are the *N* used in the significance tests of the article (Appendix D,
Table A4).

## 3. Tasks

| Task | File | Labels | Classes (chance) | tr | va | te | Total |
|---|---|---|---|---:|---:|---:|---:|
| Word Contents | `word_content.txt` | target word contained in the sentence: `little`, `great`, `world`, `earth`, `come` | 5 (20%) | 700 | 150 | 350 | 1,200 |
| Tree Depth | `treedepth.txt` | maximum parse-tree depth, 5–12 | 8 (12.5%) | 720 | 120 | 360 | 1,200 |
| BShift | `bshift.txt` | `O` original / `I` two adjacent words inverted | 2 (50%) | 1,200 | 200 | 600 | 2,000 |
| SOMO | `somo.txt` | `O` original / `C` one word replaced by a semantically odd word | 2 (50%) | 1,200 | 200 | 600 | 2,000 |
| Coord_Inv | `coordinv.txt` | `O` original / `I` order of two coordinate clauses inverted | 2 (50%) | 1,206 | 200 | 594 | 2,000 |

All label sets are balanced overall (Tree Depth: 150 items per depth;
Word Contents: 240 items per target word; binary tasks: 1,000 per class).

## 4. Construction

1. **Automatic generation** with rule-based perturbations and
   domain-specific linguistic patterns over the curated corpus
   (`src/sf_topic_pipeline/`).
2. **Expert validation.** Three specialists from a Department of English
   Language and Literature reviewed the generated items for linguistic
   accuracy, difficulty and generation artefacts; each item was checked
   independently by at least two reviewers and disagreements were resolved
   by consensus.

## 5. Expert annotation set (LLM-score validation)

`data/expert_annotations/expert_annotations_250samples.csv` contains the
250 sentence pairs used to validate the GPT-4.1-mini similarity scores
(Appendix E of the article), stratified to 50 pairs for each integer score 1–5.

| Column | Content |
|---|---|
| `sample_id` | 1–250 |
| `original_text` | original sentence |
| `modified_text` | masked-and-infilled sentence (`**…**` marks substituted words) |
| `score` | GPT-4.1-mini similarity score (0–5 rubric, `prompts/similarity_prompt.txt`) |
| `expert_score`, `expert_comments`, `annotation_date`, `annotator_id` | annotation template columns |

Agreement statistics reported in the article: ICC(2,k) = 0.975;
Krippendorff's α = 0.929 (interval), 0.918 (ordinal);
GPT-vs-expert Pearson r = 0.607 [0.522, 0.680], Spearman ρ = 0.638
[0.561, 0.704] (`results/tableA5_human_validation.csv`).

## 6. Intended use

- Probing and comparing sentence encoders on historical, genre-specific English prose.
- Evaluating domain-adaptation methods for literary and archival text.
- Teaching and demonstration in digital-humanities NLP.

## 7. Considerations

- Sentences come from OCR of 1920s–30s magazine pages and keep OCR noise and
  period spelling; this is part of the domain being probed.
- Fiction of the period contains dated and stereotyped representations
  (one of the 30 BERTopic topics in `results/bertopic_topics_30.csv` is labelled
  accordingly); excerpts are provided for research on such texts, not as endorsement.

## 8. Licence

Benchmark data and annotations: CC BY 4.0 (`LICENSE-DATA.md`). Code: MIT (`LICENSE`).
