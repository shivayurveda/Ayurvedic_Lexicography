# Expert audit
- `audit_sample_key.csv`: the 100 audited records (stratified by text, seed 42), drawn from an earlier analysis build. It gives audit-build and current entry IDs and flags records whose derived dosha effects have since changed.
- `sanskrit_rating.xlsx`, `ayurveda_rating.xlsx`: rater sheets with names and dates removed, released with the raters’ consent.
- `analyse_agreement.py`: Table 10 figures. Run `python analyse_agreement.py sanskrit_rating.xlsx ayurveda_rating.xlsx`.
- `../data/entries_normalised.csv`: entry table from the current build.
