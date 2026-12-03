# Support Ticket Classifier

This project classifies support-ticket text by category and priority.

## Data description

The dataset is synthetic and reproducibly generated from ticket templates by
`pipelin.py` using random seed 42. It contains no real customer data. Each row
has a ticket `text`, a `category` (billing, technical, account, shipping, or
general), and a `priority` (low, medium, or high).

The generated dataset has **960 raw rows**. Cleaning removes 60 duplicate
records, leaving **900 rows**. The cleaned data is split into **630 training**,
**135 validation**, and **135 test** rows (70/15/15), stratified by category
and priority.

### Class counts

| Label | Class | Count |
|---|---|---:|
| Category | Shipping | 192 |
| Category | General | 185 |
| Category | Billing | 180 |
| Category | Technical | 174 |
| Category | Account | 169 |
| Priority | Medium | 413 |
| Priority | Low | 270 |
| Priority | High | 217 |

Cleaning drops missing or empty values, normalizes text casing and whitespace,
removes conflicting labels, and deduplicates tickets. Since the dataset uses
templates, similar wording can occur across splits.

The full generated summary, including per-split counts, is available in
[`reports/dataset_summary.md`](reports/dataset_summary.md).

## Run

```powershell
pip install pandas scikit-learn
python pipelin.py
```
