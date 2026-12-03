# Release Audit: GitHub Candidate

## Included and checked

- 72 original Python files from the supplied archive were present and passed Python syntax compilation before release edits.
- The 72 original provenance entries matched their recorded SHA-256 checksums before release edits.
- Source files are organized by preprocessing, claim verification, training, inference, evaluation, backbone generalization, and analysis.
- A release-local shared Qwen3-VL helper adapter has been added because the supplied ZIP omitted the historical `14_train_qwen3vl_lora_tavr_v1_rankonly_resume.py` helper expected by several trainers. The adapter exposes the required `load_model_processor`, `load_train_state`, and `nll_loss` interface, delegates model loading/checkpoint restoration to the included Text-SFT trainer, and is covered by mock unit tests. It has not been tested against the actual Qwen3-VL checkpoint/GPU environment in this container.
- Training defaults and `paper_config.json` have been aligned to the reported protocol: alpha 0.15 and 2,500 updates. The 3,000-update run is documented as a development-only checkpoint-selection diagnostic.
- A static release validator and smoke-test entry point have been added.

## Remaining author-side blockers

1. **Paired significance:** the paper reports paired bootstrap resampling with 1,000 samples and p < 0.01. The exact final script used to generate significance markers is absent.
2. **Human evaluation aggregation:** scripts to sample cases and build annotation sheets are present, but the final aggregation/adjudication script for the reported human-evaluation percentages is absent.
3. **Alpha/checkpoint analysis:** the final sensitivity and checkpoint-selection analysis scripts referred to by the paper/supplement are absent.
4. **Actual model smoke test:** the shared helper passes mock unit tests, but it still needs a small end-to-end run with the actual Qwen3-VL model, processor, image inputs, and CUDA environment.
5. **License:** no public code license was provided in the source archive. Authors must select and add one before public release.

## Recommendation

This ZIP is a cleaned and structured **GitHub release candidate**. It can be uploaded as a private working repository for review, but it should not be presented as the complete, fully reproducible public artifact until the five items above are resolved.
