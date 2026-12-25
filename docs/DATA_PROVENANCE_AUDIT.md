# Dataset identity and matched-label consistency

24 December 2026

Evidence: audit logs supplied from the original research environment; raw files and downloaded reference bytes were not independently inspected for this review.

- Local raw file: data/raw/emscad/fake_job_postings.csv.
- Candidate release: Kaggle Version 1 (https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction).
- Fresh download endpoint: https://www.kaggle.com/api/v1/datasets/download/shivamb/real-or-fake-fake-jobposting-prediction?datasetVersionNumber=1.
- Original and reference CSV SHA-256: 59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60.
- Exact file comparison: PASS. The original download date and acquisition route remain unknown; a matching contemporary reference establishes byte identity, not historical acquisition.
- Original corpus publication: https://doi.org/10.3390/fi9010006.
- Corrected reference: https://huggingface.co/datasets/redasers/difraud (job_scams train, test and validation JSONL, 14,295 records); paper: https://aclanthology.org/2024.lrec-main.468/.
- Matching: HTML unescape; strip tags; NFKC Unicode normalization; lowercase; retain word tokens; collapse whitespace. Match original description to reference text, drop duplicate key/label pairs, exclude empty keys and keys associated with multiple labels, one-to-one join.
- 17,880 original records; 14,295 reference records; 5,255 matched unique descriptions. Matrix: 5,053 legitimate-legitimate and 202 fraud-fraud; zero disagreements. Agreement 100% among matched descriptions only. Same-description duplicates were collapsed, so the denominator is unique matched descriptions, not all raw rows.
- This is a dependent-source consistency audit, not independent annotation, and no models were retrained. Unmatched labels remain unverified.
- Local branch supervisor-review, provenance commit fc4d291 (subsequent reproduction memo c3c97ff); public baseline 1ba2e2e. Initial Git commit contains both implementation and grouped results; pre-test rule-finalization chronology cannot be established from it.
- Reference JSONL hashes were appended to the Mac documentation, but their values were not provided in the terminal transcript.

## Related reproduction assessment
See [REPRODUCTION_AND_CHRONOLOGY_OUTCOME.md](reproduction/REPRODUCTION_AND_CHRONOLOGY_OUTCOME.md) for the subsequent 50/50 fresh reproduction and 40/40 archived-transform recovery failures and partial chronology evidence. Earlier recovery statements are historical.
