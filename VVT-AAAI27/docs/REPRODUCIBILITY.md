# Reproducibility Map

| Paper component | Code group |
|---|---|
| Claim extraction | `src/preprocess/01_extract_visual_verifiable_claims_stanza_v5.py` |
| Four-type filtering | `src/preprocess/55_adapt_stanza_v5_to_old_highvalue_filter_v1.py` |
| Single-claim verification | `src/claims/74_verify_visual_claims_qwen3vl_v3_qwen3vl_adapter.py` |
| Same-image counterfactuals | `src/claims/13_build_high_precision_false_claim_pairs_v7_template_expand.py` and `src/claims/13_build_counterfactual_claim_pairs_v4_from_triples_fixed.py` |
| Multilingual alignment | `src/preprocess/32_*`, `33_*`, `34_*`, `65_*` |
| VVT training | `src/training/29_train_*vcvt*` |
| Shared training helpers | `src/training/shared_qwen3vl_helpers.py` |
| Text-SFT | `src/training/25_train_qwen3vl_lora_text_direct_sft_v1.py` |
| Image-Text-SFT | `src/training/31_train_qwen3vl_lora_image_direct_sft_v1.py` |
| Selective inference | `src/inference/30_eval_qwen3vl_vcvt_aligned_dev_v2_stablevision.py` |
| BLEU/chrF++/COMET | `src/evaluation/56_*`, `57_*`, `58_*`, `63_*` |
| Pairwise CCDA | `src/evaluation/ccda/` |
| Visual perturbations | `src/evaluation/perturbation/` |
| Runtime | `src/evaluation/runtime/` |
| Claim statistics | `src/analysis/113_*` |
| Human-evaluation preparation | `src/analysis/human_eval/` |

## Frozen training protocol

- Main backbone: Qwen3-VL-4B.
- Generalization backbones: Qwen3-VL-8B and InternVL3-8B.
- Verification weight: `alpha = 0.15`.
- Reported training budget: 2,500 updates.
- Evaluation and checkpoint saving: every 500 updates.
- Selected checkpoint: `checkpoint-2500`.
- A separate development-only checkpoint-selection diagnostic extended to 3,000 updates. The 3,000-update run is not the reported training budget.
- LoRA: rank 16, scaling 32, dropout 0.05.
- Effective batch size: 16 (per-device batch size 4, gradient accumulation 4).
- Learning rate: 2e-5; seed: 42.
- Visual encoder: frozen.
- Runtime excludes deterministic offline claim extraction and includes online verification, routing, and final translation.

## Frozen method conventions

- Legacy source filenames may use `vcvt`; the paper-facing method name is VVT.
- Operational claim types are Color, Quantity, Action, and Relation.
- Entity mentions are audit-only.
- `w/o Selective Gate` corresponds to `w/o Verification`.
- Standard training/inference uses a single-claim verifier; CCDA uses a separate pairwise order-reversed diagnostic.
- Raw images are used for claim verification, not passed to final translation generation.
- Source-only fallback is used when no claim is extracted or no claim is verified as supported.

## Release limitations

The current archive contains the code groups listed above, but three final analysis utilities are not present: paired-significance bootstrap, human-evaluation aggregation/adjudication, and alpha/checkpoint-sensitivity summarization. See `RELEASE_AUDIT.md` before claiming full reproduction of those analyses.
