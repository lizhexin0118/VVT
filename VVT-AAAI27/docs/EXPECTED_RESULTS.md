# Expected Result Checks

After reproduction, verify:

- exact expected row counts and no duplicate sample IDs;
- empty or explicitly documented error files;
- matched test records and metric pipelines for VVT/Text-SFT/Image-Text-SFT;
- all 13 directions have BLEU, chrF++, and COMET;
- CCDA uses the fixed pairwise set and both presentation orders;
- Correct/Mismatch/Blank manifests share IDs, source, references, and order;
- runtime averages three complete test-set runs after 20 warm-up samples;
- runtime excludes offline deterministic claim extraction;
- reported VVT and matched SFT runs use 2,500 updates, with checkpoint saving/evaluation every 500 updates;
- alpha is fixed to 0.15 across the reported directions and datasets.

The paper reports paired bootstrap resampling with 1,000 samples and p < 0.01 for significance markers. The exact final paired-significance script is not included in this release candidate; do not claim the significance analysis is fully reproducible from this archive until that script is added.

The final human-evaluation aggregation/adjudication script and alpha/checkpoint-sensitivity summarizer are also absent. Their required release items are recorded in `RELEASE_AUDIT.md`.
