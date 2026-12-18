# Model card: Halden complaint desk router (TF-IDF + logistic regression, balanced class weights)

## Intended use
A first-pass router that suggests which of Halden's eight desks should handle an English free-text complaint (Credit reporting, Debt collection, Cards, Bank and transfers, Mortgage, Student loan, Vehicle loan, Other lending). Its output is a suggestion that staff can re-route, not a decision about the customer.

## Data
- `halden_sample.csv`: 20,000 real complaints from the US CFPB Consumer Complaint Database (September 2023 to March 2024 export), at the natural desk mix (Credit reporting 60.4%, Other lending 1.5%).
- Only consumers who agreed to publish their narrative appear, and the CFPB scrubbed personal information (85% of narratives contain the mask `XXXX`).
- The desk label is the product the consumer chose when filing, mapped to a desk, so it is not always what the text is about.
- Trained on 16,000 complaints (stratified 80/20 split, seed 42). Settings: word 1–2-grams, `min_df=2`, `C=1`, balanced class weights.

## Metrics
| Set | Accuracy | Macro-F1 |
|---|---|---|
| Held-out (4,000, same period) | 0.839 | 0.752 |
| Drift window (2,000, Nov–Dec 2025) | 0.848 | 0.751 |

Always predicting Credit reporting scores 0.604 accuracy, so the router adds about 23 percentage points. Per-desk recall on held-out: Bank and transfers 0.92, Student loan 0.91, Mortgage 0.89, Credit reporting 0.85, Cards 0.83, Debt collection 0.77, Vehicle loan 0.68, Other lending 0.46.

## Known failure modes
- **Small desks:** Other lending (recall 0.46) and Vehicle loan (0.68) are missed most; the version without class weights found only 5% and 35% of them.
- **Overlapping desks:** most errors are between Credit reporting and Debt collection (debt complaints often ask for removal from the credit report), Cards and Credit reporting (false late payments), and Bank and transfers and Cards (debit and prepaid cards).
- **Debatable labels:** a complaint that mixes two products has a "correct" desk that is only the consumer's choice.
- **Drift:** scores held on the later window, but inputs shifted (Credit reporting 60.4% to 53.6%, Bank and transfers 9.9% to 14.4%, median length 776 to 965 characters), and Other lending recall fell from 0.46 to 0.29 on only about 48 complaints, which is too few to be sure.
- **Not tested:** adversarial text, non-English complaints, and complaints without a narrative.

## Must never be used for
- Deciding, closing, refusing or delaying a customer's complaint or any credit, collection or account outcome without a human.
- Complaints from other populations, languages or lenders without re-validation, or for regulatory reporting of complaint categories.
- Any use where a wrong desk cannot be re-routed by staff.

## What to monitor in production
The share of complaints staff re-route (overall and per desk), macro-F1 on a fresh weekly labelled sample, desk mix against 60.4% Credit reporting, median narrative length against about 800 characters, and Other lending recall.
