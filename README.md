# AspectSense AI — Aspect-Based Sentiment Analysis

**Product case study by [Gautam Mishra](https://www.linkedin.com/in/gautam-mishra-pm/) · MCA (AI & ML), Chandigarh University**

AspectSense AI reads customer reviews the way a product team needs to: not as one overall star rating, but aspect by aspect — battery, camera, price, delivery, support — each with its own sentiment, confidence, and explanation.

## The problem

A single sentiment score hides the decision-relevant detail. A review can praise the camera and criticise battery life in the same sentence; averaging that into "neutral" tells a product manager nothing about what to fix first. Teams reading reviews manually cannot scale, and teams using overall sentiment cannot prioritise.

## Who it is for

- Product managers deciding which aspect to improve next
- CX/support teams spotting recurring complaint themes
- Anyone comparing products aspect-by-aspect instead of by average rating

## What I built

- **Aspect extraction + sentiment** — TF-IDF features with Logistic Regression (and a Linear SVM baseline) over 10 aspect categories, with multi-clause segmentation for contrast sentences ("great camera but poor battery")
- **Explainability** — token-level weights show which words drove each prediction
- **Uncertainty handling** — predictions under 50% confidence are flagged as ambiguous instead of presented as certain
- **Executive dashboard** — Streamlit KPI cards, polarity breakdown, and a Dissatisfaction Radar that prioritises high-negative-risk aspects
- **Product Comparison Lab** — compare products/SKUs aspect-by-aspect in a delight-vs-complaint matrix
- **Bulk CSV analysis** — encoding detection, review-column selection, duplicate detection, CSV/JSON export
- **Sentiment Explorer & session history** — filter by product, aspect, polarity, and confidence

## Model results (held-out test split)

Reported from this project's own evaluation on its held-out split — not a production claim:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Linear SVM | 84.00% | 83.76% |
| Logistic Regression | 80.00% | 80.16% |

## Product decisions

- **Aspects over averages** — the unit of analysis is the aspect, because that is the unit product teams can act on.
- **Show confidence, flag ambiguity** — an AI feature that hides uncertainty erodes trust; low-confidence output is labelled, not hidden.
- **Explain every prediction** — token attribution lets a PM sanity-check the model before acting on it.
- **Prioritise, don't just report** — the Dissatisfaction Radar ranks negative aspects so the output is a decision list, not a chart gallery.
- **Meet users where data lives** — bulk CSV import/export, because review data usually arrives as a spreadsheet.

## Metrics I would track next

Beyond model accuracy, in a live product I would measure:

- Aspect-level precision/recall on fresh, unseen review sources (drift check)
- % of flagged low-confidence predictions that human reviewers agree were ambiguous
- Time from review ingestion to a prioritised issue list for the product team
- Adoption: repeat usage by PM/CX users and exports used in decision documents

## Learnings

- For AI products, trust features (confidence, explanation, ambiguity flags) are core product surface, not polish.
- Contrast clauses ("but", "however") are where naive sentiment fails — and where the useful signal is.
- A baseline comparison (SVM vs. Logistic Regression) makes model choice a measured decision instead of a guess.

## Tech stack

Python, Streamlit, scikit-learn, TF-IDF, Logistic Regression, Linear SVM, pytest.

## Run it locally

```bash
git clone https://github.com/gautam7003/AspectSense-AI.git
cd AspectSense-AI
pip install -r requirements.txt
streamlit run app.py
```

## Repository guide

- `app.py` — Streamlit dashboard
- `src/` — aspect extraction, sentiment models, explainability
- `data/` — review datasets · `models/` — trained model artifacts
- `docs/` — project documentation · `tests/` — pytest suite · `scripts/` — training/utility scripts

---

Built by Gautam Mishra — MCA (AI & ML), Chandigarh University · [LinkedIn](https://www.linkedin.com/in/gautam-mishra-pm/)


## Licence

MIT — see [LICENSE](LICENSE).
