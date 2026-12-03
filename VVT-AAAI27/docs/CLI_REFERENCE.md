# CLI Reference

Generated from copied scripts when `--help` succeeds.

## `src/preprocess/01_extract_visual_verifiable_claims_stanza_v5.py`

```text
usage: 01_extract_visual_verifiable_claims_stanza_v5.py [-h] --input INPUT
                                                        --output OUTPUT
                                                        [--error-output ERROR_OUTPUT]
                                                        --stanza-dir
                                                        STANZA_DIR
                                                        [--lang LANG]
                                                        [--text-field TEXT_FIELD]
                                                        [--id-field ID_FIELD]
                                                        [--max-samples MAX_SAMPLES]
                                                        [--max-claims MAX_CLAIMS]
                                                        [--resume]
                                                        [--drop-generic-person]
                                                        [--log-every LOG_EVERY]

options:
  -h, --help            show this help message and exit
  --input INPUT
  --output OUTPUT
  --error-output ERROR_OUTPUT
  --stanza-dir STANZA_DIR
  --lang LANG
  --text-field TEXT_FIELD
  --id-field ID_FIELD
  --max-samples MAX_SAMPLES
  --max-claims MAX_CLAIMS
  --resume
  --drop-generic-person
                        Drop generic person/people entity claims; keep roles
                        like actor/player/surfer.
  --log-every LOG_EVERY
```

## `src/preprocess/55_adapt_stanza_v5_to_old_highvalue_filter_v1.py`

```text
usage: 55_adapt_stanza_v5_to_old_highvalue_filter_v1.py [-h] --input INPUT
                                                        --output OUTPUT
                                                        --summary-output
                                                        SUMMARY_OUTPUT

options:
  -h, --help            show this help message and exit
  --input INPUT
  --output OUTPUT
  --summary-output SUMMARY_OUTPUT
```

## `src/preprocess/24_build_text_direct_sft_from_m3_manifest_v1.py`

```text
usage: 24_build_text_direct_sft_from_m3_manifest_v1.py [-h] --manifest
                                                       MANIFEST --out-dir
                                                       OUT_DIR
                                                       [--output-name OUTPUT_NAME]
                                                       [--dev-name DEV_NAME]
                                                       [--dev-size DEV_SIZE]
                                                       [--max-samples MAX_SAMPLES]
                                                       [--target-lang-name TARGET_LANG_NAME]
                                                       [--src-field SRC_FIELD]
                                                       [--target-field TARGET_FIELD]

options:
  -h, --help            show this help message and exit
  --manifest MANIFEST
  --out-dir OUT_DIR
  --output-name OUTPUT_NAME
  --dev-name DEV_NAME
  --dev-size DEV_SIZE
  --max-samples MAX_SAMPLES
  --target-lang-name TARGET_LANG_NAME
  --src-field SRC_FIELD
  --target-field TARGET_FIELD
```

## `src/preprocess/22_build_selective_stanza_claim_image_eval_v1.py`

```text
usage: 22_build_selective_stanza_claim_image_eval_v1.py [-h] --manifest
                                                        MANIFEST
                                                        --stanza-claims
                                                        STANZA_CLAIMS --output
                                                        OUTPUT
                                                        [--max-claims MAX_CLAIMS]
                                                        [--check-image-exists]
                                                        [--skip-missing-image]

options:
  -h, --help            show this help message and exit
  --manifest MANIFEST
  --stanza-claims STANZA_CLAIMS
  --output OUTPUT
  --max-claims MAX_CLAIMS
  --check-image-exists
  --skip-missing-image
```

## `src/preprocess/26_build_selective_stanza_claim_eval_v2_mixed.py`

```text
usage: 26_build_selective_stanza_claim_eval_v2_mixed.py [-h] --manifest
                                                        MANIFEST
                                                        --stanza-claims
                                                        STANZA_CLAIMS --output
                                                        OUTPUT
                                                        [--target-lang-name TARGET_LANG_NAME]
                                                        [--max-claims MAX_CLAIMS]
                                                        [--check-image-exists]
                                                        [--skip-missing-image-for-claim]

options:
  -h, --help            show this help message and exit
  --manifest MANIFEST
  --stanza-claims STANZA_CLAIMS
  --output OUTPUT
  --target-lang-name TARGET_LANG_NAME
  --max-claims MAX_CLAIMS
  --check-image-exists
  --skip-missing-image-for-claim
```

## `src/claims/74_verify_visual_claims_qwen3vl_v3_qwen3vl_adapter.py`

```text
usage: 74_verify_visual_claims_qwen3vl_v3_qwen3vl_adapter.py
       [-h] --input INPUT --output OUTPUT --error-output ERROR_OUTPUT
       --model-path MODEL_PATH [--adapter-path ADAPTER_PATH]
       [--max-samples MAX_SAMPLES] [--start-index START_INDEX] [--resume]
       [--log-every LOG_EVERY] [--max-new-tokens MAX_NEW_TOKENS]
       [--support-threshold SUPPORT_THRESHOLD] [--load-4bit]
       [--device-map DEVICE_MAP] [--max-pixels MAX_PIXELS]
       [--resize-long-edge RESIZE_LONG_EDGE]

options:
  -h, --help            show this help message and exit
  --input INPUT
  --output OUTPUT
  --error-output ERROR_OUTPUT
  --model-path MODEL_PATH
  --adapter-path ADAPTER_PATH
                        Optional LoRA checkpoint.
  --max-samples MAX_SAMPLES
  --start-index START_INDEX
  --resume
  --log-every LOG_EVERY
  --max-new-tokens MAX_NEW_TOKENS
  --support-threshold SUPPORT_THRESHOLD
  --load-4bit
  --device-map DEVICE_MAP
  --max-pixels MAX_PIXELS
                        Qwen-VL image max_pixels; 0 disables.
  --resize-long-edge RESIZE_LONG_EDGE
                        Fallback PIL resize long edge.
```

## `src/claims/03_verify_visual_claims_qwen3vl_v1.py`

```text
usage: 03_verify_visual_claims_qwen3vl_v1.py [-h] --input INPUT --output
                                             OUTPUT --error-output
                                             ERROR_OUTPUT --model-path
                                             MODEL_PATH
                                             [--max-samples MAX_SAMPLES]
                                             [--start-index START_INDEX]
                                             [--resume]
                                             [--log-every LOG_EVERY]
                                             [--max-new-tokens MAX_NEW_TOKENS]
                                             [--support-threshold SUPPORT_THRESHOLD]
                                             [--load-4bit]
                                             [--device-map DEVICE_MAP]

options:
  -h, --help            show this help message and exit
  --input INPUT         verification input JSONL from
                        02_build_visual_verification_inputs_v1.py
  --output OUTPUT
  --error-output ERROR_OUTPUT
  --model-path MODEL_PATH
                        local Qwen3-VL model directory
  --max-samples MAX_SAMPLES
  --start-index START_INDEX
  --resume
  --log-every LOG_EVERY
  --max-new-tokens MAX_NEW_TOKENS
  --support-threshold SUPPORT_THRESHOLD
  --load-4bit
  --device-map DEVICE_MAP
```

## `src/claims/03_verify_visual_claims_qwen3vl_v2_fast.py`

```text
usage: 03_verify_visual_claims_qwen3vl_v2_fast.py [-h] --input INPUT --output
                                                  OUTPUT --error-output
                                                  ERROR_OUTPUT --model-path
                                                  MODEL_PATH
                                                  [--max-samples MAX_SAMPLES]
                                                  [--start-index START_INDEX]
                                                  [--resume]
                                                  [--log-every LOG_EVERY]
                                                  [--max-new-tokens MAX_NEW_TOKENS]
                                                  [--support-threshold SUPPORT_THRESHOLD]
                                                  [--load-4bit]
                                                  [--device-map DEVICE_MAP]
                                                  [--max-pixels MAX_PIXELS]
                                                  [--resize-long-edge RESIZE_LONG_EDGE]

options:
  -h, --help            show this help message and exit
  --input INPUT
  --output OUTPUT
  --error-output ERROR_OUTPUT
  --model-path MODEL_PATH
  --max-samples MAX_SAMPLES
  --start-index START_INDEX
  --resume
  --log-every LOG_EVERY
  --max-new-tokens MAX_NEW_TOKENS
  --support-threshold SUPPORT_THRESHOLD
  --load-4bit
  --device-map DEVICE_MAP
  --max-pixels MAX_PIXELS
                        Qwen-VL image max_pixels; 0 disables.
  --resize-long-edge RESIZE_LONG_EDGE
                        Fallback PIL resize long edge.
```

## `src/claims/23_score_selective_stanza_claim_image_eval_v1.py`

```text
usage: 23_score_selective_stanza_claim_image_eval_v1.py [-h] --pred PRED
                                                        --output OUTPUT

options:
  -h, --help       show this help message and exit
  --pred PRED
  --output OUTPUT
```

## `src/claims/27_score_selective_claim_eval_v2_with_input.py`

```text
usage: 27_score_selective_claim_eval_v2_with_input.py [-h] --input INPUT
                                                      --pred PRED --output
                                                      OUTPUT

options:
  -h, --help       show this help message and exit
  --input INPUT
  --pred PRED
  --output OUTPUT
```

## `src/claims/13_build_high_precision_false_claim_pairs_v7_template_expand.py`

```text
usage: 13_build_high_precision_false_claim_pairs_v7_template_expand.py
       [-h] --triples TRIPLES --out-dir OUT_DIR
       [--min-confidence MIN_CONFIDENCE] [--types TYPES]
       [--negatives-per-claim NEGATIVES_PER_CLAIM]
       [--max-evidence MAX_EVIDENCE] [--dummy-dev-size DUMMY_DEV_SIZE]
       [--seed SEED] [--allow-missing-image] [--max-rows MAX_ROWS]

options:
  -h, --help            show this help message and exit
  --triples TRIPLES
  --out-dir OUT_DIR
  --min-confidence MIN_CONFIDENCE
  --types TYPES
  --negatives-per-claim NEGATIVES_PER_CLAIM
  --max-evidence MAX_EVIDENCE
  --dummy-dev-size DUMMY_DEV_SIZE
  --seed SEED
  --allow-missing-image
  --max-rows MAX_ROWS
```

## `src/claims/13_build_counterfactual_claim_pairs_v4_from_triples_fixed.py`

```text
usage: 13_build_counterfactual_claim_pairs_v4_from_triples_fixed.py
       [-h] --triples TRIPLES --out-dir OUT_DIR
       [--min-confidence MIN_CONFIDENCE] [--types TYPES]
       [--max-pairs-per-sample MAX_PAIRS_PER_SAMPLE]
       [--max-evidence MAX_EVIDENCE] [--dummy-dev-size DUMMY_DEV_SIZE]
       [--seed SEED] [--allow-missing-image] [--max-rows MAX_ROWS]

options:
  -h, --help            show this help message and exit
  --triples TRIPLES
  --out-dir OUT_DIR
  --min-confidence MIN_CONFIDENCE
  --types TYPES
  --max-pairs-per-sample MAX_PAIRS_PER_SAMPLE
  --max-evidence MAX_EVIDENCE
  --dummy-dev-size DUMMY_DEV_SIZE
  --seed SEED
  --allow-missing-image
  --max-rows MAX_ROWS
```

## `src/preprocess/33_align_hi_claim_pairs_to_target_train_v2_targetfixed.py`

```text
usage: 33_align_hi_claim_pairs_to_target_train_v2_targetfixed.py
       [-h] --hi-pairs HI_PAIRS --target-manifest TARGET_MANIFEST --out-dir
       OUT_DIR --target-lang-name TARGET_LANG_NAME --target-lang-code
       TARGET_LANG_CODE [--allow-devanagari-target]

options:
  -h, --help            show this help message and exit
  --hi-pairs HI_PAIRS
  --target-manifest TARGET_MANIFEST
  --out-dir OUT_DIR
  --target-lang-name TARGET_LANG_NAME
  --target-lang-code TARGET_LANG_CODE
  --allow-devanagari-target
                        Only use for Hindi. Non-Hindi runs reject Devanagari
                        by default.
```

## `src/preprocess/32_align_hi_claim_pairs_to_tr_v1.py`

```text
usage: 32_align_hi_claim_pairs_to_tr_v1.py [-h] --hi-pairs HI_PAIRS
                                           --tr-manifest TR_MANIFEST --out-dir
                                           OUT_DIR
                                           [--target-lang-name TARGET_LANG_NAME]
                                           [--dev-size DEV_SIZE] [--seed SEED]
                                           [--max-pairs MAX_PAIRS] [--dry-run]

options:
  -h, --help            show this help message and exit
  --hi-pairs HI_PAIRS   Hindi-derived English-image claim pairs.full.jsonl
  --tr-manifest TR_MANIFEST
                        M3 En->Tr train manifest JSONL
  --out-dir OUT_DIR
  --target-lang-name TARGET_LANG_NAME
  --dev-size DEV_SIZE
  --seed SEED
  --max-pairs MAX_PAIRS
                        For smoke tests only; 0 means all.
  --dry-run             Only print summary; write no aligned pairs.
```

## `src/preprocess/34_align_m30k_canonical_claim_pairs_to_target_train_v1.py`

```text
usage: 34_align_m30k_canonical_claim_pairs_to_target_train_v1.py
       [-h] --canonical-pairs CANONICAL_PAIRS --target-manifest
       TARGET_MANIFEST --out-dir OUT_DIR --target-lang-name TARGET_LANG_NAME
       --target-lang-code TARGET_LANG_CODE

options:
  -h, --help            show this help message and exit
  --canonical-pairs CANONICAL_PAIRS
  --target-manifest TARGET_MANIFEST
  --out-dir OUT_DIR
  --target-lang-name TARGET_LANG_NAME
  --target-lang-code TARGET_LANG_CODE
```

## `src/preprocess/64_normalize_wmtvg_target_train_fullimage_v5_audited_missing.py`

```text
usage: 64_normalize_wmtvg_target_train_fullimage_v5_audited_missing.py
       [-h] --raw-file RAW_FILE --image-root IMAGE_ROOT --preferred-image-dir
       PREFERRED_IMAGE_DIR --out-dir OUT_DIR --target-lang-code
       TARGET_LANG_CODE --target-lang-name TARGET_LANG_NAME [--split SPLIT]
       [--max-missing-images MAX_MISSING_IMAGES]

options:
  -h, --help            show this help message and exit
  --raw-file RAW_FILE
  --image-root IMAGE_ROOT
  --preferred-image-dir PREFERRED_IMAGE_DIR
  --out-dir OUT_DIR
  --target-lang-code TARGET_LANG_CODE
  --target-lang-name TARGET_LANG_NAME
  --split SPLIT
  --max-missing-images MAX_MISSING_IMAGES
                        Maximum audited missing whole-image rows allowed. All
                        omitted rows remain recorded in
                        normalization_errors.jsonl.
```

## `src/preprocess/65_align_wmtvg_canonical_pairs_to_target_v1.py`

```text
usage: 65_align_wmtvg_canonical_pairs_to_target_v1.py [-h] --canonical-pairs
                                                      CANONICAL_PAIRS
                                                      --canonical-manifest
                                                      CANONICAL_MANIFEST
                                                      --target-manifest
                                                      TARGET_MANIFEST
                                                      --out-dir OUT_DIR
                                                      --target-lang-code
                                                      TARGET_LANG_CODE
                                                      --target-lang-name
                                                      TARGET_LANG_NAME

options:
  -h, --help            show this help message and exit
  --canonical-pairs CANONICAL_PAIRS
  --canonical-manifest CANONICAL_MANIFEST
  --target-manifest TARGET_MANIFEST
  --out-dir OUT_DIR
  --target-lang-code TARGET_LANG_CODE
  --target-lang-name TARGET_LANG_NAME
```

## `src/preprocess/63_enrich_wmtvg_canonical_pairs_alignment_v1.py`

```text
usage: 63_enrich_wmtvg_canonical_pairs_alignment_v1.py [-h] --pairs PAIRS
                                                       --canonical-manifest
                                                       CANONICAL_MANIFEST
                                                       --output OUTPUT
                                                       --summary-output
                                                       SUMMARY_OUTPUT
                                                       --error-output
                                                       ERROR_OUTPUT

options:
  -h, --help            show this help message and exit
  --pairs PAIRS
  --canonical-manifest CANONICAL_MANIFEST
  --output OUTPUT
  --summary-output SUMMARY_OUTPUT
  --error-output ERROR_OUTPUT
```

## `src/preprocess/68_build_vg_shared_claim_train_views_v1.py`

```text
usage: 68_build_vg_shared_claim_train_views_v1.py [-h] --canonical-pairs
                                                  CANONICAL_PAIRS
                                                  --canonical-manifest
                                                  CANONICAL_MANIFEST
                                                  --target-manifest
                                                  TARGET_MANIFEST --out-dir
                                                  OUT_DIR --target-lang-code
                                                  TARGET_LANG_CODE
                                                  --target-lang-name
                                                  TARGET_LANG_NAME

options:
  -h, --help            show this help message and exit
  --canonical-pairs CANONICAL_PAIRS
  --canonical-manifest CANONICAL_MANIFEST
  --target-manifest TARGET_MANIFEST
  --out-dir OUT_DIR
  --target-lang-code TARGET_LANG_CODE
  --target-lang-name TARGET_LANG_NAME
```

## `src/preprocess/45_build_aligned_test_vcvt_input_from_claims_v1.py`

```text
usage: 45_build_aligned_test_vcvt_input_from_claims_v1.py [-h] --stanza-claims
                                                          STANZA_CLAIMS
                                                          --target-manifest
                                                          TARGET_MANIFEST
                                                          --output OUTPUT
                                                          --target-lang-name
                                                          TARGET_LANG_NAME
                                                          [--max-claims MAX_CLAIMS]
                                                          [--check-image-exists]

options:
  -h, --help            show this help message and exit
  --stanza-claims STANZA_CLAIMS
  --target-manifest TARGET_MANIFEST
  --output OUTPUT
  --target-lang-name TARGET_LANG_NAME
  --max-claims MAX_CLAIMS
  --check-image-exists
```

## `src/preprocess/67_build_m3_hi_official_test_vcvt_input_v1.py`

```text
usage: 67_build_m3_hi_official_test_vcvt_input_v1.py [-h] --manifest MANIFEST
                                                     --stanza-claims
                                                     STANZA_CLAIMS --output
                                                     OUTPUT --error-output
                                                     ERROR_OUTPUT

options:
  -h, --help            show this help message and exit
  --manifest MANIFEST
  --stanza-claims STANZA_CLAIMS
  --output OUTPUT
  --error-output ERROR_OUTPUT
```

## `src/preprocess/47_build_test_vcvt_input_shared_hi_image_v1.py`

```text
usage: 47_build_test_vcvt_input_shared_hi_image_v1.py [-h] --hi-test-manifest
                                                      HI_TEST_MANIFEST
                                                      --stanza-claims
                                                      STANZA_CLAIMS
                                                      --target-test-manifest
                                                      TARGET_TEST_MANIFEST
                                                      --output OUTPUT
                                                      --target-lang-name
                                                      TARGET_LANG_NAME
                                                      [--max-claims MAX_CLAIMS]

options:
  -h, --help            show this help message and exit
  --hi-test-manifest HI_TEST_MANIFEST
  --stanza-claims STANZA_CLAIMS
  --target-test-manifest TARGET_TEST_MANIFEST
  --output OUTPUT
  --target-lang-name TARGET_LANG_NAME
  --max-claims MAX_CLAIMS
```

## `src/training/29_train_qwen3vl_lora_vcvt_from_base_v2_multilang_safe.py`

```text
usage: 29_train_qwen3vl_lora_vcvt_from_base_v2_multilang_safe.py
       [-h] [--tavr-script TAVR_SCRIPT] --model-path MODEL_PATH
       [--init-adapter-path INIT_ADAPTER_PATH] --text-train-file
       TEXT_TRAIN_FILE --pair-train-file PAIR_TRAIN_FILE --output-dir
       OUTPUT_DIR --target-lang-name TARGET_LANG_NAME --target-lang-code
       TARGET_LANG_CODE [--max-text-samples MAX_TEXT_SAMPLES]
       [--max-pair-samples MAX_PAIR_SAMPLES] [--dedup-pairs]
       [--allow-legacy-pair-target] [--allow-missing-pair-lang-code]
       [--max-updates MAX_UPDATES]
       [--per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE]
       [--per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE]
       [--gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS]
       [--learning-rate LEARNING_RATE] [--weight-decay WEIGHT_DECAY]
       [--warmup-ratio WARMUP_RATIO] [--max-grad-norm MAX_GRAD_NORM]
       [--max-length MAX_LENGTH] [--resize-long-edge RESIZE_LONG_EDGE]
       [--alpha ALPHA] [--load-4bit] [--fp16] [--bf16]
       [--gradient-checkpointing] [--freeze-visual] [--device-map DEVICE_MAP]
       [--lora-r LORA_R] [--lora-alpha LORA_ALPHA]
       [--lora-dropout LORA_DROPOUT]
       [--lora-target-modules LORA_TARGET_MODULES]
       [--train-lora-modules TRAIN_LORA_MODULES]
       [--logging-steps LOGGING_STEPS] [--eval-steps EVAL_STEPS]
       [--eval-n EVAL_N] [--save-steps SAVE_STEPS]
       [--save-total-limit SAVE_TOTAL_LIMIT] [--resume]
       [--resume-from-checkpoint RESUME_FROM_CHECKPOINT] [--shuffle]
       [--seed SEED]

options:
  -h, --help            show this help message and exit
  --tavr-script TAVR_SCRIPT
  --model-path MODEL_PATH
  --init-adapter-path INIT_ADAPTER_PATH
  --text-train-file TEXT_TRAIN_FILE
  --pair-train-file PAIR_TRAIN_FILE
  --output-dir OUTPUT_DIR
  --target-lang-name TARGET_LANG_NAME
  --target-lang-code TARGET_LANG_CODE
  --max-text-samples MAX_TEXT_SAMPLES
  --max-pair-samples MAX_PAIR_SAMPLES
  --dedup-pairs
  --allow-legacy-pair-target
                        Disable the explicit
                        target_target_text/pair_target_text requirement.
  --allow-missing-pair-lang-code
                        Disable target_lang_code equality checking for pair
                        rows.
  --max-updates MAX_UPDATES
  --per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE
  --per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE
  --gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS
  --learning-rate LEARNING_RATE
  --weight-decay WEIGHT_DECAY
  --warmup-ratio WARMUP_RATIO
  --max-grad-norm MAX_GRAD_NORM
  --max-length MAX_LENGTH
  --resize-long-edge RESIZE_LONG_EDGE
  --alpha ALPHA
  --load-4bit
  --fp16
  --bf16
  --gradient-checkpointing
  --freeze-visual
  --device-map DEVICE_MAP
  --lora-r LORA_R
  --lora-alpha LORA_ALPHA
  --lora-dropout LORA_DROPOUT
  --lora-target-modules LORA_TARGET_MODULES
  --train-lora-modules TRAIN_LORA_MODULES
  --logging-steps LOGGING_STEPS
  --eval-steps EVAL_STEPS
  --eval-n EVAL_N
  --save-steps SAVE_STEPS
  --save-total-limit SAVE_TOTAL_LIMIT
  --resume
  --resume-from-checkpoint RESUME_FROM_CHECKPOINT
  --shuffle
  --seed SEED
```

## `src/training/29_train_qwen3vl_lora_vcvt_from_base_v5_vg_sharedclaim.py`

```text
usage: 29_train_qwen3vl_lora_vcvt_from_base_v5_vg_sharedclaim.py
       [-h] [--tavr-script TAVR_SCRIPT] --model-path MODEL_PATH
       [--init-adapter-path INIT_ADAPTER_PATH] --text-train-file
       TEXT_TRAIN_FILE --pair-train-file PAIR_TRAIN_FILE --output-dir
       OUTPUT_DIR --target-lang-name TARGET_LANG_NAME --target-lang-code
       TARGET_LANG_CODE [--max-text-samples MAX_TEXT_SAMPLES]
       [--max-pair-samples MAX_PAIR_SAMPLES] [--dedup-pairs]
       [--allow-legacy-pair-target] [--allow-missing-pair-lang-code]
       [--max-updates MAX_UPDATES]
       [--per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE]
       [--per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE]
       [--gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS]
       [--learning-rate LEARNING_RATE] [--weight-decay WEIGHT_DECAY]
       [--warmup-ratio WARMUP_RATIO] [--max-grad-norm MAX_GRAD_NORM]
       [--max-length MAX_LENGTH] [--resize-long-edge RESIZE_LONG_EDGE]
       [--alpha ALPHA] [--load-4bit] [--fp16] [--bf16]
       [--gradient-checkpointing] [--freeze-visual] [--device-map DEVICE_MAP]
       [--lora-r LORA_R] [--lora-alpha LORA_ALPHA]
       [--lora-dropout LORA_DROPOUT]
       [--lora-target-modules LORA_TARGET_MODULES]
       [--train-lora-modules TRAIN_LORA_MODULES]
       [--logging-steps LOGGING_STEPS] [--eval-steps EVAL_STEPS]
       [--eval-n EVAL_N] [--save-steps SAVE_STEPS]
       [--save-total-limit SAVE_TOTAL_LIMIT] [--resume]
       [--resume-from-checkpoint RESUME_FROM_CHECKPOINT] [--shuffle]
       [--seed SEED]

options:
  -h, --help            show this help message and exit
  --tavr-script TAVR_SCRIPT
  --model-path MODEL_PATH
  --init-adapter-path INIT_ADAPTER_PATH
  --text-train-file TEXT_TRAIN_FILE
  --pair-train-file PAIR_TRAIN_FILE
  --output-dir OUTPUT_DIR
  --target-lang-name TARGET_LANG_NAME
  --target-lang-code TARGET_LANG_CODE
  --max-text-samples MAX_TEXT_SAMPLES
  --max-pair-samples MAX_PAIR_SAMPLES
  --dedup-pairs
  --allow-legacy-pair-target
                        Disable the explicit
                        target_target_text/pair_target_text requirement.
  --allow-missing-pair-lang-code
                        Disable target_lang_code equality checking for pair
                        rows.
  --max-updates MAX_UPDATES
  --per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE
  --per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE
  --gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS
  --learning-rate LEARNING_RATE
  --weight-decay WEIGHT_DECAY
  --warmup-ratio WARMUP_RATIO
  --max-grad-norm MAX_GRAD_NORM
  --max-length MAX_LENGTH
  --resize-long-edge RESIZE_LONG_EDGE
  --alpha ALPHA
  --load-4bit
  --fp16
  --bf16
  --gradient-checkpointing
  --freeze-visual
  --device-map DEVICE_MAP
  --lora-r LORA_R
  --lora-alpha LORA_ALPHA
  --lora-dropout LORA_DROPOUT
  --lora-target-modules LORA_TARGET_MODULES
  --train-lora-modules TRAIN_LORA_MODULES
  --logging-steps LOGGING_STEPS
  --eval-steps EVAL_STEPS
  --eval-n EVAL_N
  --save-steps SAVE_STEPS
  --save-total-limit SAVE_TOTAL_LIMIT
  --resume
  --resume-from-checkpoint RESUME_FROM_CHECKPOINT
  --shuffle
  --seed SEED
```

## `src/training/25_train_qwen3vl_lora_text_direct_sft_v1.py`

```text
usage: 25_train_qwen3vl_lora_text_direct_sft_v1.py [-h] --model-path
                                                   MODEL_PATH
                                                   [--init-adapter-path INIT_ADAPTER_PATH]
                                                   --train-file TRAIN_FILE
                                                   [--dev-file DEV_FILE]
                                                   --output-dir OUTPUT_DIR
                                                   [--target-lang-name TARGET_LANG_NAME]
                                                   [--max-train-samples MAX_TRAIN_SAMPLES]
                                                   [--max-dev-samples MAX_DEV_SAMPLES]
                                                   [--num-train-epochs NUM_TRAIN_EPOCHS]
                                                   [--max-updates MAX_UPDATES]
                                                   [--per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE]
                                                   [--per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE]
                                                   [--gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS]
                                                   [--learning-rate LEARNING_RATE]
                                                   [--weight-decay WEIGHT_DECAY]
                                                   [--warmup-ratio WARMUP_RATIO]
                                                   [--max-grad-norm MAX_GRAD_NORM]
                                                   [--max-length MAX_LENGTH]
                                                   [--load-4bit] [--fp16]
                                                   [--bf16]
                                                   [--gradient-checkpointing]
                                                   [--freeze-visual]
                                                   [--device-map DEVICE_MAP]
                                                   [--lora-r LORA_R]
                                                   [--lora-alpha LORA_ALPHA]
                                                   [--lora-dropout LORA_DROPOUT]
                                                   [--lora-target-modules LORA_TARGET_MODULES]
                                                   [--logging-steps LOGGING_STEPS]
                                                   [--eval-steps EVAL_STEPS]
                                                   [--save-steps SAVE_STEPS]
                                                   [--save-total-limit SAVE_TOTAL_LIMIT]
                                                   [--resume]
                                                   [--resume-from-checkpoint RESUME_FROM_CHECKPOINT]
                                                   [--shuffle]
                                                   [--shuffle-each-epoch]
                                                   [--seed SEED]

options:
  -h, --help            show this help message and exit
  --model-path MODEL_PATH
  --init-adapter-path INIT_ADAPTER_PATH
  --train-file TRAIN_FILE
  --dev-file DEV_FILE
  --output-dir OUTPUT_DIR
  --target-lang-name TARGET_LANG_NAME
  --max-train-samples MAX_TRAIN_SAMPLES
  --max-dev-samples MAX_DEV_SAMPLES
  --num-train-epochs NUM_TRAIN_EPOCHS
  --max-updates MAX_UPDATES
  --per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE
  --per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE
  --gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS
  --learning-rate LEARNING_RATE
  --weight-decay WEIGHT_DECAY
  --warmup-ratio WARMUP_RATIO
  --max-grad-norm MAX_GRAD_NORM
  --max-length MAX_LENGTH
  --load-4bit
  --fp16
  --bf16
  --gradient-checkpointing
  --freeze-visual
  --device-map DEVICE_MAP
  --lora-r LORA_R
  --lora-alpha LORA_ALPHA
  --lora-dropout LORA_DROPOUT
  --lora-target-modules LORA_TARGET_MODULES
  --logging-steps LOGGING_STEPS
  --eval-steps EVAL_STEPS
  --save-steps SAVE_STEPS
  --save-total-limit SAVE_TOTAL_LIMIT
  --resume
  --resume-from-checkpoint RESUME_FROM_CHECKPOINT
  --shuffle
  --shuffle-each-epoch
  --seed SEED
```

## `src/training/31_train_qwen3vl_lora_image_direct_sft_v1.py`

```text
usage: 31_train_qwen3vl_lora_image_direct_sft_v1.py [-h]
                                                    [--tavr-script TAVR_SCRIPT]
                                                    --model-path MODEL_PATH
                                                    [--init-adapter-path INIT_ADAPTER_PATH]
                                                    --train-file TRAIN_FILE
                                                    --output-dir OUTPUT_DIR
                                                    --target-lang-name
                                                    TARGET_LANG_NAME
                                                    --target-lang-code
                                                    TARGET_LANG_CODE
                                                    [--max-train-samples MAX_TRAIN_SAMPLES]
                                                    [--max-updates MAX_UPDATES]
                                                    [--per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE]
                                                    [--per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE]
                                                    [--gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS]
                                                    [--learning-rate LEARNING_RATE]
                                                    [--weight-decay WEIGHT_DECAY]
                                                    [--warmup-ratio WARMUP_RATIO]
                                                    [--max-grad-norm MAX_GRAD_NORM]
                                                    [--max-length MAX_LENGTH]
                                                    [--resize-long-edge RESIZE_LONG_EDGE]
                                                    [--load-4bit] [--fp16]
                                                    [--bf16]
                                                    [--gradient-checkpointing]
                                                    [--freeze-visual]
                                                    [--device-map DEVICE_MAP]
                                                    [--lora-r LORA_R]
                                                    [--lora-alpha LORA_ALPHA]
                                                    [--lora-dropout LORA_DROPOUT]
                                                    [--lora-target-modules LORA_TARGET_MODULES]
                                                    [--train-lora-modules TRAIN_LORA_MODULES]
                                                    [--logging-steps LOGGING_STEPS]
                                                    [--eval-steps EVAL_STEPS]
                                                    [--eval-n EVAL_N]
                                                    [--save-steps SAVE_STEPS]
                                                    [--resume]
                                                    [--resume-from-checkpoint RESUME_FROM_CHECKPOINT]
                                                    [--shuffle] [--seed SEED]

options:
  -h, --help            show this help message and exit
  --tavr-script TAVR_SCRIPT
  --model-path MODEL_PATH
  --init-adapter-path INIT_ADAPTER_PATH
  --train-file TRAIN_FILE
  --output-dir OUTPUT_DIR
  --target-lang-name TARGET_LANG_NAME
  --target-lang-code TARGET_LANG_CODE
  --max-train-samples MAX_TRAIN_SAMPLES
  --max-updates MAX_UPDATES
  --per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE
  --per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE
  --gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS
  --learning-rate LEARNING_RATE
  --weight-decay WEIGHT_DECAY
  --warmup-ratio WARMUP_RATIO
  --max-grad-norm MAX_GRAD_NORM
  --max-length MAX_LENGTH
  --resize-long-edge RESIZE_LONG_EDGE
  --load-4bit
  --fp16
  --bf16
  --gradient-checkpointing
  --freeze-visual
  --device-map DEVICE_MAP
  --lora-r LORA_R
  --lora-alpha LORA_ALPHA
  --lora-dropout LORA_DROPOUT
  --lora-target-modules LORA_TARGET_MODULES
  --train-lora-modules TRAIN_LORA_MODULES
  --logging-steps LOGGING_STEPS
  --eval-steps EVAL_STEPS
  --eval-n EVAL_N
  --save-steps SAVE_STEPS
  --resume
  --resume-from-checkpoint RESUME_FROM_CHECKPOINT
  --shuffle
  --seed SEED
```

## `src/training/31_train_qwen3vl_lora_image_direct_sft_vg_bn_danda_v1.py`

```text
usage: 31_train_qwen3vl_lora_image_direct_sft_vg_bn_danda_v1.py
       [-h] [--tavr-script TAVR_SCRIPT] --model-path MODEL_PATH
       [--init-adapter-path INIT_ADAPTER_PATH] --train-file TRAIN_FILE
       --output-dir OUTPUT_DIR --target-lang-name TARGET_LANG_NAME
       --target-lang-code TARGET_LANG_CODE
       [--max-train-samples MAX_TRAIN_SAMPLES] [--max-updates MAX_UPDATES]
       [--per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE]
       [--per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE]
       [--gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS]
       [--learning-rate LEARNING_RATE] [--weight-decay WEIGHT_DECAY]
       [--warmup-ratio WARMUP_RATIO] [--max-grad-norm MAX_GRAD_NORM]
       [--max-length MAX_LENGTH] [--resize-long-edge RESIZE_LONG_EDGE]
       [--load-4bit] [--fp16] [--bf16] [--gradient-checkpointing]
       [--freeze-visual] [--device-map DEVICE_MAP] [--lora-r LORA_R]
       [--lora-alpha LORA_ALPHA] [--lora-dropout LORA_DROPOUT]
       [--lora-target-modules LORA_TARGET_MODULES]
       [--train-lora-modules TRAIN_LORA_MODULES]
       [--logging-steps LOGGING_STEPS] [--eval-steps EVAL_STEPS]
       [--eval-n EVAL_N] [--save-steps SAVE_STEPS] [--resume]
       [--resume-from-checkpoint RESUME_FROM_CHECKPOINT] [--shuffle]
       [--seed SEED]

options:
  -h, --help            show this help message and exit
  --tavr-script TAVR_SCRIPT
  --model-path MODEL_PATH
  --init-adapter-path INIT_ADAPTER_PATH
  --train-file TRAIN_FILE
  --output-dir OUTPUT_DIR
  --target-lang-name TARGET_LANG_NAME
  --target-lang-code TARGET_LANG_CODE
  --max-train-samples MAX_TRAIN_SAMPLES
  --max-updates MAX_UPDATES
  --per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE
  --per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE
  --gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS
  --learning-rate LEARNING_RATE
  --weight-decay WEIGHT_DECAY
  --warmup-ratio WARMUP_RATIO
  --max-grad-norm MAX_GRAD_NORM
  --max-length MAX_LENGTH
  --resize-long-edge RESIZE_LONG_EDGE
  --load-4bit
  --fp16
  --bf16
  --gradient-checkpointing
  --freeze-visual
  --device-map DEVICE_MAP
  --lora-r LORA_R
  --lora-alpha LORA_ALPHA
  --lora-dropout LORA_DROPOUT
  --lora-target-modules LORA_TARGET_MODULES
  --train-lora-modules TRAIN_LORA_MODULES
  --logging-steps LOGGING_STEPS
  --eval-steps EVAL_STEPS
  --eval-n EVAL_N
  --save-steps SAVE_STEPS
  --resume
  --resume-from-checkpoint RESUME_FROM_CHECKPOINT
  --shuffle
  --seed SEED
```

## `src/training/ablations/29_train_qwen3vl_lora_vcvt_wo_lverify_exact_v1.py`

```text
usage: 29_train_qwen3vl_lora_vcvt_wo_lverify_exact_v1.py [-h]
                                                         [--tavr-script TAVR_SCRIPT]
                                                         --model-path
                                                         MODEL_PATH
                                                         [--init-adapter-path INIT_ADAPTER_PATH]
                                                         --text-train-file
                                                         TEXT_TRAIN_FILE
                                                         --pair-train-file
                                                         PAIR_TRAIN_FILE
                                                         --output-dir
                                                         OUTPUT_DIR
                                                         --target-lang-name
                                                         TARGET_LANG_NAME
                                                         --target-lang-code
                                                         TARGET_LANG_CODE
                                                         [--max-text-samples MAX_TEXT_SAMPLES]
                                                         [--max-pair-samples MAX_PAIR_SAMPLES]
                                                         [--dedup-pairs]
                                                         [--allow-legacy-pair-target]
                                                         [--allow-missing-pair-lang-code]
                                                         [--max-updates MAX_UPDATES]
                                                         [--per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE]
                                                         [--per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE]
                                                         [--gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS]
                                                         [--learning-rate LEARNING_RATE]
                                                         [--weight-decay WEIGHT_DECAY]
                                                         [--warmup-ratio WARMUP_RATIO]
                                                         [--max-grad-norm MAX_GRAD_NORM]
                                                         [--max-length MAX_LENGTH]
                                                         [--resize-long-edge RESIZE_LONG_EDGE]
                                                         [--alpha ALPHA]
                                                         [--load-4bit]
                                                         [--fp16] [--bf16]
                                                         [--gradient-checkpointing]
                                                         [--freeze-visual]
                                                         [--device-map DEVICE_MAP]
                                                         [--lora-r LORA_R]
                                                         [--lora-alpha LORA_ALPHA]
                                                         [--lora-dropout LORA_DROPOUT]
                                                         [--lora-target-modules LORA_TARGET_MODULES]
                                                         [--train-lora-modules TRAIN_LORA_MODULES]
                                                         [--logging-steps LOGGING_STEPS]
                                                         [--eval-steps EVAL_STEPS]
                                                         [--eval-n EVAL_N]
                                                         [--save-steps SAVE_STEPS]
                                                         [--save-total-limit SAVE_TOTAL_LIMIT]
                                                         [--resume]
                                                         [--resume-from-checkpoint RESUME_FROM_CHECKPOINT]
                                                         [--shuffle]
                                                         [--seed SEED]

options:
  -h, --help            show this help message and exit
  --tavr-script TAVR_SCRIPT
  --model-path MODEL_PATH
  --init-adapter-path INIT_ADAPTER_PATH
  --text-train-file TEXT_TRAIN_FILE
  --pair-train-file PAIR_TRAIN_FILE
  --output-dir OUTPUT_DIR
  --target-lang-name TARGET_LANG_NAME
  --target-lang-code TARGET_LANG_CODE
  --max-text-samples MAX_TEXT_SAMPLES
  --max-pair-samples MAX_PAIR_SAMPLES
  --dedup-pairs
  --allow-legacy-pair-target
                        Disable the explicit
                        target_target_text/pair_target_text requirement.
  --allow-missing-pair-lang-code
                        Disable target_lang_code equality checking for pair
                        rows.
  --max-updates MAX_UPDATES
  --per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE
  --per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE
  --gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS
  --learning-rate LEARNING_RATE
  --weight-decay WEIGHT_DECAY
  --warmup-ratio WARMUP_RATIO
  --max-grad-norm MAX_GRAD_NORM
  --max-length MAX_LENGTH
  --resize-long-edge RESIZE_LONG_EDGE
  --alpha ALPHA
  --load-4bit
  --fp16
  --bf16
  --gradient-checkpointing
  --freeze-visual
  --device-map DEVICE_MAP
  --lora-r LORA_R
  --lora-alpha LORA_ALPHA
  --lora-dropout LORA_DROPOUT
  --lora-target-modules LORA_TARGET_MODULES
  --train-lora-modules TRAIN_LORA_MODULES
  --logging-steps LOGGING_STEPS
  --eval-steps EVAL_STEPS
  --eval-n EVAL_N
  --save-steps SAVE_STEPS
  --save-total-limit SAVE_TOTAL_LIMIT
  --resume
  --resume-from-checkpoint RESUME_FROM_CHECKPOINT
  --shuffle
  --seed SEED
```

## `src/training/ablations/29_train_qwen3vl_lora_vcvt_wo_evidence_v2_coeffpreserve.py`

```text
usage: 29_train_qwen3vl_lora_vcvt_wo_evidence_v2_coeffpreserve.py
       [-h] [--tavr-script TAVR_SCRIPT] --model-path MODEL_PATH
       [--init-adapter-path INIT_ADAPTER_PATH] --text-train-file
       TEXT_TRAIN_FILE --pair-train-file PAIR_TRAIN_FILE --output-dir
       OUTPUT_DIR --target-lang-name TARGET_LANG_NAME --target-lang-code
       TARGET_LANG_CODE [--max-text-samples MAX_TEXT_SAMPLES]
       [--max-pair-samples MAX_PAIR_SAMPLES] [--dedup-pairs]
       [--allow-legacy-pair-target] [--allow-missing-pair-lang-code]
       [--max-updates MAX_UPDATES]
       [--per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE]
       [--per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE]
       [--gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS]
       [--learning-rate LEARNING_RATE] [--weight-decay WEIGHT_DECAY]
       [--warmup-ratio WARMUP_RATIO] [--max-grad-norm MAX_GRAD_NORM]
       [--max-length MAX_LENGTH] [--resize-long-edge RESIZE_LONG_EDGE]
       [--alpha ALPHA] [--load-4bit] [--fp16] [--bf16]
       [--gradient-checkpointing] [--freeze-visual] [--device-map DEVICE_MAP]
       [--lora-r LORA_R] [--lora-alpha LORA_ALPHA]
       [--lora-dropout LORA_DROPOUT]
       [--lora-target-modules LORA_TARGET_MODULES]
       [--train-lora-modules TRAIN_LORA_MODULES]
       [--logging-steps LOGGING_STEPS] [--eval-steps EVAL_STEPS]
       [--eval-n EVAL_N] [--save-steps SAVE_STEPS]
       [--save-total-limit SAVE_TOTAL_LIMIT] [--resume]
       [--resume-from-checkpoint RESUME_FROM_CHECKPOINT] [--shuffle]
       [--seed SEED]

options:
  -h, --help            show this help message and exit
  --tavr-script TAVR_SCRIPT
  --model-path MODEL_PATH
  --init-adapter-path INIT_ADAPTER_PATH
  --text-train-file TEXT_TRAIN_FILE
  --pair-train-file PAIR_TRAIN_FILE
  --output-dir OUTPUT_DIR
  --target-lang-name TARGET_LANG_NAME
  --target-lang-code TARGET_LANG_CODE
  --max-text-samples MAX_TEXT_SAMPLES
  --max-pair-samples MAX_PAIR_SAMPLES
  --dedup-pairs
  --allow-legacy-pair-target
                        Disable the explicit
                        target_target_text/pair_target_text requirement.
  --allow-missing-pair-lang-code
                        Disable target_lang_code equality checking for pair
                        rows.
  --max-updates MAX_UPDATES
  --per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE
  --per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE
  --gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS
  --learning-rate LEARNING_RATE
  --weight-decay WEIGHT_DECAY
  --warmup-ratio WARMUP_RATIO
  --max-grad-norm MAX_GRAD_NORM
  --max-length MAX_LENGTH
  --resize-long-edge RESIZE_LONG_EDGE
  --alpha ALPHA
  --load-4bit
  --fp16
  --bf16
  --gradient-checkpointing
  --freeze-visual
  --device-map DEVICE_MAP
  --lora-r LORA_R
  --lora-alpha LORA_ALPHA
  --lora-dropout LORA_DROPOUT
  --lora-target-modules LORA_TARGET_MODULES
  --train-lora-modules TRAIN_LORA_MODULES
  --logging-steps LOGGING_STEPS
  --eval-steps EVAL_STEPS
  --eval-n EVAL_N
  --save-steps SAVE_STEPS
  --save-total-limit SAVE_TOTAL_LIMIT
  --resume
  --resume-from-checkpoint RESUME_FROM_CHECKPOINT
  --shuffle
  --seed SEED
```

## `src/training/ablations/29_train_qwen3vl_lora_vcvt_wo_cfneg_v1_positiveonly.py`

```text
usage: 29_train_qwen3vl_lora_vcvt_wo_cfneg_v1_positiveonly.py
       [-h] [--tavr-script TAVR_SCRIPT] --model-path MODEL_PATH
       [--init-adapter-path INIT_ADAPTER_PATH] --text-train-file
       TEXT_TRAIN_FILE --pair-train-file PAIR_TRAIN_FILE --output-dir
       OUTPUT_DIR --target-lang-name TARGET_LANG_NAME --target-lang-code
       TARGET_LANG_CODE [--max-text-samples MAX_TEXT_SAMPLES]
       [--max-pair-samples MAX_PAIR_SAMPLES] [--dedup-pairs]
       [--allow-legacy-pair-target] [--allow-missing-pair-lang-code]
       [--max-updates MAX_UPDATES]
       [--per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE]
       [--per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE]
       [--gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS]
       [--learning-rate LEARNING_RATE] [--weight-decay WEIGHT_DECAY]
       [--warmup-ratio WARMUP_RATIO] [--max-grad-norm MAX_GRAD_NORM]
       [--max-length MAX_LENGTH] [--resize-long-edge RESIZE_LONG_EDGE]
       [--alpha ALPHA] [--load-4bit] [--fp16] [--bf16]
       [--gradient-checkpointing] [--freeze-visual] [--device-map DEVICE_MAP]
       [--lora-r LORA_R] [--lora-alpha LORA_ALPHA]
       [--lora-dropout LORA_DROPOUT]
       [--lora-target-modules LORA_TARGET_MODULES]
       [--train-lora-modules TRAIN_LORA_MODULES]
       [--logging-steps LOGGING_STEPS] [--eval-steps EVAL_STEPS]
       [--eval-n EVAL_N] [--save-steps SAVE_STEPS]
       [--save-total-limit SAVE_TOTAL_LIMIT] [--resume]
       [--resume-from-checkpoint RESUME_FROM_CHECKPOINT] [--shuffle]
       [--seed SEED]

options:
  -h, --help            show this help message and exit
  --tavr-script TAVR_SCRIPT
  --model-path MODEL_PATH
  --init-adapter-path INIT_ADAPTER_PATH
  --text-train-file TEXT_TRAIN_FILE
  --pair-train-file PAIR_TRAIN_FILE
  --output-dir OUTPUT_DIR
  --target-lang-name TARGET_LANG_NAME
  --target-lang-code TARGET_LANG_CODE
  --max-text-samples MAX_TEXT_SAMPLES
  --max-pair-samples MAX_PAIR_SAMPLES
  --dedup-pairs
  --allow-legacy-pair-target
                        Disable the explicit
                        target_target_text/pair_target_text requirement.
  --allow-missing-pair-lang-code
                        Disable target_lang_code equality checking for pair
                        rows.
  --max-updates MAX_UPDATES
  --per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE
  --per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE
  --gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS
  --learning-rate LEARNING_RATE
  --weight-decay WEIGHT_DECAY
  --warmup-ratio WARMUP_RATIO
  --max-grad-norm MAX_GRAD_NORM
  --max-length MAX_LENGTH
  --resize-long-edge RESIZE_LONG_EDGE
  --alpha ALPHA
  --load-4bit
  --fp16
  --bf16
  --gradient-checkpointing
  --freeze-visual
  --device-map DEVICE_MAP
  --lora-r LORA_R
  --lora-alpha LORA_ALPHA
  --lora-dropout LORA_DROPOUT
  --lora-target-modules LORA_TARGET_MODULES
  --train-lora-modules TRAIN_LORA_MODULES
  --logging-steps LOGGING_STEPS
  --eval-steps EVAL_STEPS
  --eval-n EVAL_N
  --save-steps SAVE_STEPS
  --save-total-limit SAVE_TOTAL_LIMIT
  --resume
  --resume-from-checkpoint RESUME_FROM_CHECKPOINT
  --shuffle
  --seed SEED
```

## `src/training/ablations/29_train_qwen3vl_lora_vcvt_wo_cfneg_v3_positiveonly_fr.py`

```text
usage: 29_train_qwen3vl_lora_vcvt_wo_cfneg_v3_positiveonly_fr.py
       [-h] [--tavr-script TAVR_SCRIPT] --model-path MODEL_PATH
       [--init-adapter-path INIT_ADAPTER_PATH] --text-train-file
       TEXT_TRAIN_FILE --pair-train-file PAIR_TRAIN_FILE --output-dir
       OUTPUT_DIR --target-lang-name TARGET_LANG_NAME --target-lang-code
       TARGET_LANG_CODE [--max-text-samples MAX_TEXT_SAMPLES]
       [--max-pair-samples MAX_PAIR_SAMPLES] [--dedup-pairs]
       [--allow-legacy-pair-target] [--allow-missing-pair-lang-code]
       [--max-updates MAX_UPDATES]
       [--per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE]
       [--per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE]
       [--gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS]
       [--learning-rate LEARNING_RATE] [--weight-decay WEIGHT_DECAY]
       [--warmup-ratio WARMUP_RATIO] [--max-grad-norm MAX_GRAD_NORM]
       [--max-length MAX_LENGTH] [--resize-long-edge RESIZE_LONG_EDGE]
       [--alpha ALPHA] [--load-4bit] [--fp16] [--bf16]
       [--gradient-checkpointing] [--freeze-visual] [--device-map DEVICE_MAP]
       [--lora-r LORA_R] [--lora-alpha LORA_ALPHA]
       [--lora-dropout LORA_DROPOUT]
       [--lora-target-modules LORA_TARGET_MODULES]
       [--train-lora-modules TRAIN_LORA_MODULES]
       [--logging-steps LOGGING_STEPS] [--eval-steps EVAL_STEPS]
       [--eval-n EVAL_N] [--save-steps SAVE_STEPS]
       [--save-total-limit SAVE_TOTAL_LIMIT] [--resume]
       [--resume-from-checkpoint RESUME_FROM_CHECKPOINT] [--shuffle]
       [--seed SEED]

options:
  -h, --help            show this help message and exit
  --tavr-script TAVR_SCRIPT
  --model-path MODEL_PATH
  --init-adapter-path INIT_ADAPTER_PATH
  --text-train-file TEXT_TRAIN_FILE
  --pair-train-file PAIR_TRAIN_FILE
  --output-dir OUTPUT_DIR
  --target-lang-name TARGET_LANG_NAME
  --target-lang-code TARGET_LANG_CODE
  --max-text-samples MAX_TEXT_SAMPLES
  --max-pair-samples MAX_PAIR_SAMPLES
  --dedup-pairs
  --allow-legacy-pair-target
                        Disable the explicit
                        target_target_text/pair_target_text requirement.
  --allow-missing-pair-lang-code
                        Disable target_lang_code equality checking for pair
                        rows.
  --max-updates MAX_UPDATES
  --per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE
  --per-device-eval-batch-size PER_DEVICE_EVAL_BATCH_SIZE
  --gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS
  --learning-rate LEARNING_RATE
  --weight-decay WEIGHT_DECAY
  --warmup-ratio WARMUP_RATIO
  --max-grad-norm MAX_GRAD_NORM
  --max-length MAX_LENGTH
  --resize-long-edge RESIZE_LONG_EDGE
  --alpha ALPHA
  --load-4bit
  --fp16
  --bf16
  --gradient-checkpointing
  --freeze-visual
  --device-map DEVICE_MAP
  --lora-r LORA_R
  --lora-alpha LORA_ALPHA
  --lora-dropout LORA_DROPOUT
  --lora-target-modules LORA_TARGET_MODULES
  --train-lora-modules TRAIN_LORA_MODULES
  --logging-steps LOGGING_STEPS
  --eval-steps EVAL_STEPS
  --eval-n EVAL_N
  --save-steps SAVE_STEPS
  --save-total-limit SAVE_TOTAL_LIMIT
  --resume
  --resume-from-checkpoint RESUME_FROM_CHECKPOINT
  --shuffle
  --seed SEED
```

## `src/inference/30_eval_qwen3vl_vcvt_aligned_dev_v2_stablevision.py`

```text
usage: 30_eval_qwen3vl_vcvt_aligned_dev_v2_stablevision.py [-h] --model-path
                                                           MODEL_PATH
                                                           [--adapter-path ADAPTER_PATH]
                                                           --input INPUT
                                                           --output OUTPUT
                                                           [--error-output ERROR_OUTPUT]
                                                           [--score-output SCORE_OUTPUT]
                                                           [--target-lang-name TARGET_LANG_NAME]
                                                           [--max-samples MAX_SAMPLES]
                                                           [--max-claims-per-sample MAX_CLAIMS_PER_SAMPLE]
                                                           [--max-supported-claims MAX_SUPPORTED_CLAIMS]
                                                           [--verify-max-new-tokens VERIFY_MAX_NEW_TOKENS]
                                                           [--translate-max-new-tokens TRANSLATE_MAX_NEW_TOKENS]
                                                           [--max-length MAX_LENGTH]
                                                           [--resize-long-edge RESIZE_LONG_EDGE]
                                                           [--image-min-pixels IMAGE_MIN_PIXELS]
                                                           [--image-max-pixels IMAGE_MAX_PIXELS]
                                                           [--temperature TEMPERATURE]
                                                           [--top-p TOP_P]
                                                           [--load-4bit]
                                                           [--fp16] [--bf16]
                                                           [--device-map {single,auto}]
                                                           [--resume]
                                                           [--shuffle]
                                                           [--seed SEED]
                                                           [--log-every LOG_EVERY]
                                                           [--print-each]

options:
  -h, --help            show this help message and exit
  --model-path MODEL_PATH
  --adapter-path ADAPTER_PATH
  --input INPUT
  --output OUTPUT
  --error-output ERROR_OUTPUT
  --score-output SCORE_OUTPUT
  --target-lang-name TARGET_LANG_NAME
  --max-samples MAX_SAMPLES
  --max-claims-per-sample MAX_CLAIMS_PER_SAMPLE
  --max-supported-claims MAX_SUPPORTED_CLAIMS
  --verify-max-new-tokens VERIFY_MAX_NEW_TOKENS
  --translate-max-new-tokens TRANSLATE_MAX_NEW_TOKENS
  --max-length MAX_LENGTH
  --resize-long-edge RESIZE_LONG_EDGE
  --image-min-pixels IMAGE_MIN_PIXELS
  --image-max-pixels IMAGE_MAX_PIXELS
  --temperature TEMPERATURE
  --top-p TOP_P
  --load-4bit
  --fp16
  --bf16
  --device-map {single,auto}
  --resume
  --shuffle
  --seed SEED
  --log-every LOG_EVERY
  --print-each
```

## `src/inference/61_eval_qwen3vl_lora_text_sft_official_v1.py`

```text
usage: 61_eval_qwen3vl_lora_text_sft_official_v1.py [-h] --model-path
                                                    MODEL_PATH --adapter-path
                                                    ADAPTER_PATH --input INPUT
                                                    --output OUTPUT
                                                    --error-output
                                                    ERROR_OUTPUT
                                                    --audit-output
                                                    AUDIT_OUTPUT
                                                    --score-output
                                                    SCORE_OUTPUT --model-label
                                                    MODEL_LABEL
                                                    --target-lang-name
                                                    TARGET_LANG_NAME
                                                    --target-lang-code
                                                    TARGET_LANG_CODE
                                                    [--max-length MAX_LENGTH]
                                                    [--max-new-tokens MAX_NEW_TOKENS]
                                                    [--load-4bit] [--fp16]
                                                    [--device-map DEVICE_MAP]
                                                    [--resume]
                                                    [--require-complete]

options:
  -h, --help            show this help message and exit
  --model-path MODEL_PATH
  --adapter-path ADAPTER_PATH
  --input INPUT
  --output OUTPUT
  --error-output ERROR_OUTPUT
  --audit-output AUDIT_OUTPUT
  --score-output SCORE_OUTPUT
  --model-label MODEL_LABEL
  --target-lang-name TARGET_LANG_NAME
  --target-lang-code TARGET_LANG_CODE
  --max-length MAX_LENGTH
  --max-new-tokens MAX_NEW_TOKENS
  --load-4bit
  --fp16
  --device-map DEVICE_MAP
  --resume
  --require-complete
```

## `src/inference/42_eval_qwen3vl_lora_image_direct_official_v1.py`

```text
usage: 42_eval_qwen3vl_lora_image_direct_official_v1.py [-h] --model-path
                                                        MODEL_PATH
                                                        --adapter-path
                                                        ADAPTER_PATH --input
                                                        INPUT --output OUTPUT
                                                        [--error-output ERROR_OUTPUT]
                                                        [--audit-output AUDIT_OUTPUT]
                                                        [--score-output SCORE_OUTPUT]
                                                        [--model-label MODEL_LABEL]
                                                        --target-lang-name
                                                        TARGET_LANG_NAME
                                                        --target-lang-code
                                                        TARGET_LANG_CODE
                                                        [--max-samples MAX_SAMPLES]
                                                        [--max-new-tokens MAX_NEW_TOKENS]
                                                        [--image-min-pixels IMAGE_MIN_PIXELS]
                                                        [--image-max-pixels IMAGE_MAX_PIXELS]
                                                        [--temperature TEMPERATURE]
                                                        [--top-p TOP_P]
                                                        [--load-4bit] [--fp16]
                                                        [--bf16]
                                                        [--device-map {single,auto}]
                                                        [--resume] [--shuffle]
                                                        [--seed SEED]
                                                        [--log-every LOG_EVERY]
                                                        [--require-complete]

options:
  -h, --help            show this help message and exit
  --model-path MODEL_PATH
  --adapter-path ADAPTER_PATH
  --input INPUT
  --output OUTPUT
  --error-output ERROR_OUTPUT
  --audit-output AUDIT_OUTPUT
  --score-output SCORE_OUTPUT
  --model-label MODEL_LABEL
  --target-lang-name TARGET_LANG_NAME
  --target-lang-code TARGET_LANG_CODE
  --max-samples MAX_SAMPLES
  --max-new-tokens MAX_NEW_TOKENS
  --image-min-pixels IMAGE_MIN_PIXELS
  --image-max-pixels IMAGE_MAX_PIXELS
  --temperature TEMPERATURE
  --top-p TOP_P
  --load-4bit
  --fp16
  --bf16
  --device-map {single,auto}
  --resume
  --shuffle
  --seed SEED
  --log-every LOG_EVERY
  --require-complete
```

## `src/inference/61_eval_qwen3vl_vcvt_always_evidence_v1.py`

```text
usage: 61_eval_qwen3vl_vcvt_always_evidence_v1.py [-h] --model-path MODEL_PATH
                                                  [--adapter-path ADAPTER_PATH]
                                                  --input INPUT --output
                                                  OUTPUT
                                                  [--error-output ERROR_OUTPUT]
                                                  [--score-output SCORE_OUTPUT]
                                                  [--target-lang-name TARGET_LANG_NAME]
                                                  [--max-samples MAX_SAMPLES]
                                                  [--max-claims-per-sample MAX_CLAIMS_PER_SAMPLE]
                                                  [--max-supported-claims MAX_SUPPORTED_CLAIMS]
                                                  [--always-evidence]
                                                  [--verify-max-new-tokens VERIFY_MAX_NEW_TOKENS]
                                                  [--translate-max-new-tokens TRANSLATE_MAX_NEW_TOKENS]
                                                  [--max-length MAX_LENGTH]
                                                  [--resize-long-edge RESIZE_LONG_EDGE]
                                                  [--image-min-pixels IMAGE_MIN_PIXELS]
                                                  [--image-max-pixels IMAGE_MAX_PIXELS]
                                                  [--temperature TEMPERATURE]
                                                  [--top-p TOP_P]
                                                  [--load-4bit] [--fp16]
                                                  [--bf16]
                                                  [--device-map {single,auto}]
                                                  [--resume] [--shuffle]
                                                  [--seed SEED]
                                                  [--log-every LOG_EVERY]
                                                  [--print-each]

options:
  -h, --help            show this help message and exit
  --model-path MODEL_PATH
  --adapter-path ADAPTER_PATH
  --input INPUT
  --output OUTPUT
  --error-output ERROR_OUTPUT
  --score-output SCORE_OUTPUT
  --target-lang-name TARGET_LANG_NAME
  --max-samples MAX_SAMPLES
  --max-claims-per-sample MAX_CLAIMS_PER_SAMPLE
  --max-supported-claims MAX_SUPPORTED_CLAIMS
  --always-evidence     Bypass visual verification. For each has_visual_claim
                        sample, force the first max-supported-claims
                        candidates into evidence translation.
  --verify-max-new-tokens VERIFY_MAX_NEW_TOKENS
  --translate-max-new-tokens TRANSLATE_MAX_NEW_TOKENS
  --max-length MAX_LENGTH
  --resize-long-edge RESIZE_LONG_EDGE
  --image-min-pixels IMAGE_MIN_PIXELS
  --image-max-pixels IMAGE_MAX_PIXELS
  --temperature TEMPERATURE
  --top-p TOP_P
  --load-4bit
  --fp16
  --bf16
  --device-map {single,auto}
  --resume
  --shuffle
  --seed SEED
  --log-every LOG_EVERY
  --print-each
```

## `src/evaluation/57_score_m3_sixlangs_bleu_chrf_comet_local_gpu1_v1.py`

```text
usage: 57_score_m3_sixlangs_bleu_chrf_comet_local_gpu1_v1.py
       [-h] [--output-root OUTPUT_ROOT] [--comet-model COMET_MODEL]
       [--comet-batch-size COMET_BATCH_SIZE] [--force-lexical-rescore]

options:
  -h, --help            show this help message and exit
  --output-root OUTPUT_ROOT
  --comet-model COMET_MODEL
  --comet-batch-size COMET_BATCH_SIZE
  --force-lexical-rescore
                        Ignore predictions.score.json and recompute BLEU /
                        chrF++ from predictions.
```

## `src/evaluation/56_score_m3_sixlangs_bleu_chrf_comet_gpu1_v1.py`

```text
usage: 56_score_m3_sixlangs_bleu_chrf_comet_gpu1_v1.py [-h]
                                                       [--output-root OUTPUT_ROOT]
                                                       [--comet-model COMET_MODEL]
                                                       [--comet-batch-size COMET_BATCH_SIZE]
                                                       [--force-lexical-rescore]

options:
  -h, --help            show this help message and exit
  --output-root OUTPUT_ROOT
  --comet-model COMET_MODEL
  --comet-batch-size COMET_BATCH_SIZE
  --force-lexical-rescore
                        Ignore predictions.score.json and recompute BLEU /
                        chrF++ from predictions.
```

## `src/evaluation/58_score_m30k_three_langs_bleu_chrf_comet_local_gpu1_v1.py`

```text
usage: 58_score_m30k_three_langs_bleu_chrf_comet_local_gpu1_v1.py
       [-h] --output-root OUTPUT_ROOT --comet-checkpoint COMET_CHECKPOINT
       [--comet-batch-size COMET_BATCH_SIZE] [--force-lexical-rescore]

options:
  -h, --help            show this help message and exit
  --output-root OUTPUT_ROOT
  --comet-checkpoint COMET_CHECKPOINT
  --comet-batch-size COMET_BATCH_SIZE
  --force-lexical-rescore
```

## `src/evaluation/63_score_vg_four_langs_bleu_chrf_comet_local_gpu2_v1.py`

```text
usage: 63_score_vg_four_langs_bleu_chrf_comet_local_gpu2_v1.py
       [-h] [--run-root RUN_ROOT] --output-root OUTPUT_ROOT --comet-checkpoint
       COMET_CHECKPOINT [--comet-batch-size COMET_BATCH_SIZE]
       [--force-lexical-rescore]

options:
  -h, --help            show this help message and exit
  --run-root RUN_ROOT
  --output-root OUTPUT_ROOT
  --comet-checkpoint COMET_CHECKPOINT
  --comet-batch-size COMET_BATCH_SIZE
  --force-lexical-rescore
                        Ignore evaluator-generated predictions.score.json and
                        recompute BLEU / chrF++ from predictions.jsonl.
```

## `src/evaluation/ccda/72_build_counterfactual_diagnostic_input_v1.py`

```text
usage: 72_build_counterfactual_diagnostic_input_v1.py [-h] --pairs PAIRS
                                                      --selected-output
                                                      SELECTED_OUTPUT
                                                      --verification-input-output
                                                      VERIFICATION_INPUT_OUTPUT
                                                      --summary-output
                                                      SUMMARY_OUTPUT
                                                      [--max-pairs MAX_PAIRS]
                                                      [--seed SEED]

options:
  -h, --help            show this help message and exit
  --pairs PAIRS
  --selected-output SELECTED_OUTPUT
  --verification-input-output VERIFICATION_INPUT_OUTPUT
  --summary-output SUMMARY_OUTPUT
  --max-pairs MAX_PAIRS
  --seed SEED
```

## `src/evaluation/ccda/76_build_m30k_fr_testonly_ccda_pairs_v1.py`

```text
usage: 76_build_m30k_fr_testonly_ccda_pairs_v1.py [-h] --input INPUT --output
                                                  OUTPUT --audit-output
                                                  AUDIT_OUTPUT --errors-output
                                                  ERRORS_OUTPUT
                                                  --summary-output
                                                  SUMMARY_OUTPUT --model-path
                                                  MODEL_PATH
                                                  [--device-map DEVICE_MAP]
                                                  [--load-4bit]
                                                  [--min-confidence MIN_CONFIDENCE]
                                                  [--max-claims-per-sample MAX_CLAIMS_PER_SAMPLE]
                                                  [--max-pairs-per-sample MAX_PAIRS_PER_SAMPLE]
                                                  [--max-samples MAX_SAMPLES]
                                                  [--seed SEED]
                                                  [--max-new-tokens MAX_NEW_TOKENS]
                                                  [--image-min-pixels IMAGE_MIN_PIXELS]
                                                  [--image-max-pixels IMAGE_MAX_PIXELS]
                                                  [--log-every LOG_EVERY]

options:
  -h, --help            show this help message and exit
  --input INPUT
  --output OUTPUT
  --audit-output AUDIT_OUTPUT
  --errors-output ERRORS_OUTPUT
  --summary-output SUMMARY_OUTPUT
  --model-path MODEL_PATH
  --device-map DEVICE_MAP
  --load-4bit
  --min-confidence MIN_CONFIDENCE
  --max-claims-per-sample MAX_CLAIMS_PER_SAMPLE
  --max-pairs-per-sample MAX_PAIRS_PER_SAMPLE
  --max-samples MAX_SAMPLES
  --seed SEED
  --max-new-tokens MAX_NEW_TOKENS
  --image-min-pixels IMAGE_MIN_PIXELS
  --image-max-pixels IMAGE_MAX_PIXELS
  --log-every LOG_EVERY
```

## `src/evaluation/ccda/76_build_m30k_fr_testonly_ccda_pairs_v2_signed_confidence.py`

```text
usage: 76_build_m30k_fr_testonly_ccda_pairs_v2_signed_confidence.py
       [-h] --input INPUT --output OUTPUT --audit-output AUDIT_OUTPUT
       --errors-output ERRORS_OUTPUT --summary-output SUMMARY_OUTPUT
       --model-path MODEL_PATH [--device-map DEVICE_MAP] [--load-4bit]
       [--min-confidence MIN_CONFIDENCE]
       [--max-claims-per-sample MAX_CLAIMS_PER_SAMPLE]
       [--max-pairs-per-sample MAX_PAIRS_PER_SAMPLE]
       [--max-samples MAX_SAMPLES] [--seed SEED]
       [--max-new-tokens MAX_NEW_TOKENS] [--image-min-pixels IMAGE_MIN_PIXELS]
       [--image-max-pixels IMAGE_MAX_PIXELS] [--log-every LOG_EVERY]

options:
  -h, --help            show this help message and exit
  --input INPUT
  --output OUTPUT
  --audit-output AUDIT_OUTPUT
  --errors-output ERRORS_OUTPUT
  --summary-output SUMMARY_OUTPUT
  --model-path MODEL_PATH
  --device-map DEVICE_MAP
  --load-4bit
  --min-confidence MIN_CONFIDENCE
  --max-claims-per-sample MAX_CLAIMS_PER_SAMPLE
  --max-pairs-per-sample MAX_PAIRS_PER_SAMPLE
  --max-samples MAX_SAMPLES
  --seed SEED
  --max-new-tokens MAX_NEW_TOKENS
  --image-min-pixels IMAGE_MIN_PIXELS
  --image-max-pixels IMAGE_MAX_PIXELS
  --log-every LOG_EVERY
```

## `src/evaluation/ccda/75_eval_counterfactual_diagnostics_qwen3vl_v1.py`

```text
usage: 75_eval_counterfactual_diagnostics_qwen3vl_v1.py [-h] --pairs PAIRS
                                                        --selected-pairs
                                                        SELECTED_PAIRS
                                                        --output-dir
                                                        OUTPUT_DIR
                                                        --model-path
                                                        MODEL_PATH
                                                        [--adapter-path ADAPTER_PATH]
                                                        --model-label
                                                        MODEL_LABEL
                                                        [--max-pairs MAX_PAIRS]
                                                        [--seed SEED]
                                                        [--max-new-tokens MAX_NEW_TOKENS]
                                                        [--image-min-pixels IMAGE_MIN_PIXELS]
                                                        [--image-max-pixels IMAGE_MAX_PIXELS]
                                                        [--load-4bit]
                                                        [--device-map DEVICE_MAP]
                                                        [--resume]
                                                        [--log-every LOG_EVERY]

options:
  -h, --help            show this help message and exit
  --pairs PAIRS
  --selected-pairs SELECTED_PAIRS
  --output-dir OUTPUT_DIR
  --model-path MODEL_PATH
  --adapter-path ADAPTER_PATH
  --model-label MODEL_LABEL
  --max-pairs MAX_PAIRS
  --seed SEED
  --max-new-tokens MAX_NEW_TOKENS
  --image-min-pixels IMAGE_MIN_PIXELS
  --image-max-pixels IMAGE_MAX_PIXELS
  --load-4bit
  --device-map DEVICE_MAP
  --resume
  --log-every LOG_EVERY
```

## `src/evaluation/ccda/73_score_counterfactual_diagnostics_v1.py`

```text
usage: 73_score_counterfactual_diagnostics_v1.py [-h] --selected-pairs
                                                 SELECTED_PAIRS
                                                 --verification-output
                                                 VERIFICATION_OUTPUT --output
                                                 OUTPUT --per-pair-output
                                                 PER_PAIR_OUTPUT --model-label
                                                 MODEL_LABEL
                                                 [--accept-threshold ACCEPT_THRESHOLD]

options:
  -h, --help            show this help message and exit
  --selected-pairs SELECTED_PAIRS
  --verification-output VERIFICATION_OUTPUT
  --output OUTPUT
  --per-pair-output PER_PAIR_OUTPUT
  --model-label MODEL_LABEL
  --accept-threshold ACCEPT_THRESHOLD
```

## `src/evaluation/perturbation/69_prepare_cwz_claim_routed_manifests_v1.py`

```text
usage: 69_prepare_cwz_claim_routed_manifests_v1.py [-h] --source-manifest
                                                   SOURCE_MANIFEST
                                                   --route-predictions
                                                   ROUTE_PREDICTIONS
                                                   --output-dir OUTPUT_DIR
                                                   [--expected-routed-rows EXPECTED_ROUTED_ROWS]
                                                   [--seed SEED]
                                                   [--blank-size BLANK_SIZE]

options:
  -h, --help            show this help message and exit
  --source-manifest SOURCE_MANIFEST
  --route-predictions ROUTE_PREDICTIONS
  --output-dir OUTPUT_DIR
  --expected-routed-rows EXPECTED_ROUTED_ROWS
                        Optional strict expected subset size; 0 disables
                        strict count.
  --seed SEED
  --blank-size BLANK_SIZE
```

## `src/evaluation/perturbation/71_prepare_m30k_fr_cwz_claimrouted_v1.py`

```text
usage: 71_prepare_m30k_fr_cwz_claimrouted_v1.py [-h] --source-manifest
                                                SOURCE_MANIFEST
                                                --vcvt-correct-pred
                                                VCVT_CORRECT_PRED --output-dir
                                                OUTPUT_DIR
                                                [--expected-source-rows EXPECTED_SOURCE_ROWS]
                                                [--expected-claim-routed-rows EXPECTED_CLAIM_ROUTED_ROWS]
                                                [--seed SEED]
                                                [--blank-size BLANK_SIZE]

options:
  -h, --help            show this help message and exit
  --source-manifest SOURCE_MANIFEST
  --vcvt-correct-pred VCVT_CORRECT_PRED
  --output-dir OUTPUT_DIR
  --expected-source-rows EXPECTED_SOURCE_ROWS
  --expected-claim-routed-rows EXPECTED_CLAIM_ROUTED_ROWS
  --seed SEED
  --blank-size BLANK_SIZE
```

## `src/evaluation/perturbation/87_prepare_m30k_fr_nativeclaim_cwz_v3.py`

```text
usage: 87_prepare_m30k_fr_nativeclaim_cwz_v3.py [-h] --native-input
                                                NATIVE_INPUT
                                                --reference-final-pred
                                                REFERENCE_FINAL_PRED
                                                --image-anchor-manifest
                                                IMAGE_ANCHOR_MANIFEST
                                                --output-dir OUTPUT_DIR
                                                [--expected-native-rows EXPECTED_NATIVE_ROWS]
                                                [--expected-claim-routed-rows EXPECTED_CLAIM_ROUTED_ROWS]
                                                [--seed SEED]
                                                [--blank-size BLANK_SIZE]

options:
  -h, --help            show this help message and exit
  --native-input NATIVE_INPUT
  --reference-final-pred REFERENCE_FINAL_PRED
  --image-anchor-manifest IMAGE_ANCHOR_MANIFEST
  --output-dir OUTPUT_DIR
  --expected-native-rows EXPECTED_NATIVE_ROWS
  --expected-claim-routed-rows EXPECTED_CLAIM_ROUTED_ROWS
  --seed SEED
  --blank-size BLANK_SIZE
```

## `src/evaluation/perturbation/84_prepare_m30k_fr_nativeclaim_cwz_v2.py`

```text
usage: 84_prepare_m30k_fr_nativeclaim_cwz_v2.py [-h] --native-input
                                                NATIVE_INPUT
                                                --reference-final-pred
                                                REFERENCE_FINAL_PRED
                                                --existing-image-sft-correct
                                                EXISTING_IMAGE_SFT_CORRECT
                                                --output-dir OUTPUT_DIR
                                                [--expected-native-rows EXPECTED_NATIVE_ROWS]
                                                [--expected-claim-routed-rows EXPECTED_CLAIM_ROUTED_ROWS]
                                                [--seed SEED]
                                                [--blank-size BLANK_SIZE]

options:
  -h, --help            show this help message and exit
  --native-input NATIVE_INPUT
  --reference-final-pred REFERENCE_FINAL_PRED
  --existing-image-sft-correct EXISTING_IMAGE_SFT_CORRECT
  --output-dir OUTPUT_DIR
  --expected-native-rows EXPECTED_NATIVE_ROWS
  --expected-claim-routed-rows EXPECTED_CLAIM_ROUTED_ROWS
  --seed SEED
  --blank-size BLANK_SIZE
```

## `src/evaluation/perturbation/90_prepare_m3_hi_nativeclaim_cwz_v1.py`

```text
usage: 90_prepare_m3_hi_nativeclaim_cwz_v1.py [-h] --native-input NATIVE_INPUT
                                              --output-dir OUTPUT_DIR
                                              [--expected-native-rows EXPECTED_NATIVE_ROWS]
                                              [--expected-claim-routed-rows EXPECTED_CLAIM_ROUTED_ROWS]
                                              [--seed SEED]
                                              [--blank-size BLANK_SIZE]

options:
  -h, --help            show this help message and exit
  --native-input NATIVE_INPUT
  --output-dir OUTPUT_DIR
  --expected-native-rows EXPECTED_NATIVE_ROWS
  --expected-claim-routed-rows EXPECTED_CLAIM_ROUTED_ROWS
  --seed SEED
  --blank-size BLANK_SIZE
```

## `src/evaluation/perturbation/93_prepare_m3_hi_image_direct_nativeclaim_cwz_resize448_v1.py`

```text
usage: 93_prepare_m3_hi_image_direct_nativeclaim_cwz_resize448_v1.py
       [-h] --vcvt-root VCVT_ROOT --output-root OUTPUT_ROOT
       [--max-long-edge MAX_LONG_EDGE]

options:
  -h, --help            show this help message and exit
  --vcvt-root VCVT_ROOT
  --output-root OUTPUT_ROOT
  --max-long-edge MAX_LONG_EDGE
```

## `src/evaluation/perturbation/90_audit_visual_perturbation_v3_m3hi_m30kfr_v1.py`

```text
usage: 90_audit_visual_perturbation_v3_m3hi_m30kfr_v1.py [-h] --root ROOT
                                                         --output-dir
                                                         OUTPUT_DIR
                                                         [--expected-rows EXPECTED_ROWS]

options:
  -h, --help            show this help message and exit
  --root ROOT           Visual perturbation V3 root.
  --output-dir OUTPUT_DIR
  --expected-rows EXPECTED_ROWS
```

## `src/evaluation/perturbation/80_score_cwz_triplet_wmt22comet_v1.py`

```text
usage: 80_score_cwz_triplet_wmt22comet_v1.py [-h] --input-root INPUT_ROOT
                                             --prediction-filename
                                             PREDICTION_FILENAME --output-root
                                             OUTPUT_ROOT --method METHOD
                                             --dataset DATASET --lang LANG
                                             --expected-rows EXPECTED_ROWS
                                             --comet-checkpoint
                                             COMET_CHECKPOINT
                                             [--comet-batch-size COMET_BATCH_SIZE]

options:
  -h, --help            show this help message and exit
  --input-root INPUT_ROOT
  --prediction-filename PREDICTION_FILENAME
  --output-root OUTPUT_ROOT
  --method METHOD
  --dataset DATASET
  --lang LANG
  --expected-rows EXPECTED_ROWS
  --comet-checkpoint COMET_CHECKPOINT
  --comet-batch-size COMET_BATCH_SIZE
```

## `src/evaluation/perturbation/91_score_nativeclaim_cwz_m3hi_m30kfr_v1.py`

```text
usage: 91_score_nativeclaim_cwz_m3hi_m30kfr_v1.py [-h] --output-dir OUTPUT_DIR
                                                  --comet-checkpoint
                                                  COMET_CHECKPOINT
                                                  [--comet-batch-size COMET_BATCH_SIZE]
                                                  [--comet-gpus COMET_GPUS]
                                                  [--bootstrap-samples BOOTSTRAP_SAMPLES]
                                                  [--seed SEED]

options:
  -h, --help            show this help message and exit
  --output-dir OUTPUT_DIR
  --comet-checkpoint COMET_CHECKPOINT
  --comet-batch-size COMET_BATCH_SIZE
  --comet-gpus COMET_GPUS
  --bootstrap-samples BOOTSTRAP_SAMPLES
  --seed SEED
```

## `src/evaluation/perturbation/92_score_image_text_sft_nativeclaim_cwz_v1.py`

```text
usage: 92_score_image_text_sft_nativeclaim_cwz_v1.py [-h] --output-dir
                                                     OUTPUT_DIR
                                                     [--comet-checkpoint COMET_CHECKPOINT]
                                                     [--comet-batch-size COMET_BATCH_SIZE]
                                                     [--comet-gpus COMET_GPUS]
                                                     [--bootstrap-samples BOOTSTRAP_SAMPLES]
                                                     [--seed SEED]
                                                     [--discover-only]

options:
  -h, --help            show this help message and exit
  --output-dir OUTPUT_DIR
  --comet-checkpoint COMET_CHECKPOINT
  --comet-batch-size COMET_BATCH_SIZE
  --comet-gpus COMET_GPUS
  --bootstrap-samples BOOTSTRAP_SAMPLES
  --seed SEED
  --discover-only
```

## `src/evaluation/perturbation/96_score_m30k_fr_image_text_sft_cwz_v1.py`

```text
usage: 96_score_m30k_fr_image_text_sft_cwz_v1.py [-h] --correct CORRECT
                                                 --wrong WRONG --zero ZERO
                                                 --output-dir OUTPUT_DIR
                                                 --comet-checkpoint
                                                 COMET_CHECKPOINT
                                                 [--comet-batch-size COMET_BATCH_SIZE]
                                                 [--comet-gpus COMET_GPUS]
                                                 [--bootstrap-samples BOOTSTRAP_SAMPLES]
                                                 [--seed SEED]

options:
  -h, --help            show this help message and exit
  --correct CORRECT
  --wrong WRONG
  --zero ZERO
  --output-dir OUTPUT_DIR
  --comet-checkpoint COMET_CHECKPOINT
  --comet-batch-size COMET_BATCH_SIZE
  --comet-gpus COMET_GPUS
  --bootstrap-samples BOOTSTRAP_SAMPLES
  --seed SEED
```

## `src/evaluation/perturbation/98_score_m3_hi_image_direct_sft_cwz_v1.py`

```text
usage: 98_score_m3_hi_image_direct_sft_cwz_v1.py [-h] --correct CORRECT
                                                 --wrong WRONG --zero ZERO
                                                 --output-dir OUTPUT_DIR
                                                 --comet-checkpoint
                                                 COMET_CHECKPOINT
                                                 [--comet-batch-size COMET_BATCH_SIZE]
                                                 [--comet-gpus COMET_GPUS]
                                                 [--bootstrap-samples BOOTSTRAP_SAMPLES]
                                                 [--seed SEED]

options:
  -h, --help            show this help message and exit
  --correct CORRECT
  --wrong WRONG
  --zero ZERO
  --output-dir OUTPUT_DIR
  --comet-checkpoint COMET_CHECKPOINT
  --comet-batch-size COMET_BATCH_SIZE
  --comet-gpus COMET_GPUS
  --bootstrap-samples BOOTSTRAP_SAMPLES
  --seed SEED
```

## `src/analysis/113_analyze_vcvt_defined_four_claim_types_v2.py`

```text
usage: 113_analyze_vcvt_defined_four_claim_types_v2.py [-h]
                                                       --selection-manifest
                                                       SELECTION_MANIFEST
                                                       --output-dir OUTPUT_DIR
                                                       [--max-used-claims MAX_USED_CLAIMS]

options:
  -h, --help            show this help message and exit
  --selection-manifest SELECTION_MANIFEST
  --output-dir OUTPUT_DIR
  --max-used-claims MAX_USED_CLAIMS
```

## `src/analysis/109_analyze_vcvt_four_claim_types_official_test_v2.py`

```text
usage: 109_analyze_vcvt_four_claim_types_official_test_v2.py
       [-h] [--root ROOT] --output-dir OUTPUT_DIR
       [--max-used-claims MAX_USED_CLAIMS] [--audit-only]
       [--fail-on-unknown-type]

options:
  -h, --help            show this help message and exit
  --root ROOT           Directory recursively searched for Full VCVT
                        predictions. May be repeated.
  --output-dir OUTPUT_DIR
  --max-used-claims MAX_USED_CLAIMS
                        Maximum verified claims actually passed to the
                        translation prompt.
  --audit-only
  --fail-on-unknown-type
```

## `src/analysis/108_diagnose_vcvt_claim_schema_v1.py`

```text
Traceback (most recent call last):
  File "/path/to/user/VVT_AAAI27_Code_and_Data/vvt-aaai27-anonymous/src/analysis/108_diagnose_vcvt_claim_schema_v1.py", line 238, in <module>
    main()
  File "/path/to/user/VVT_AAAI27_Code_and_Data/vvt-aaai27-anonymous/src/analysis/108_diagnose_vcvt_claim_schema_v1.py", line 78, in main
    MANIFEST.read_text(encoding="utf-8")
  File "/path/to/user/d2/lib/python3.10/pathlib.py", line 1134, in read_text
    with self.open(mode='r', encoding=encoding, errors=errors) as f:
  File "/path/to/user/d2/lib/python3.10/pathlib.py", line 1119, in open
    return self._accessor.open(self, mode, buffering, encoding, errors,
FileNotFoundError: [Errno 2] No such file or directory: '/path/to/VVT/outputs/analysis/vcvt_four_claim_types_official_test_v1/selected_prediction_files.json'
```

## `src/analysis/human_eval/90_build_three_benchmark_manual_audit_v4_fourtypes.py`

```text
usage: 90_build_three_benchmark_manual_audit_v4_fourtypes.py
       [-h] --m3-eval M3_EVAL --m3-image-root M3_IMAGE_ROOT --m30k-eval
       M30K_EVAL --m30k-image-root M30K_IMAGE_ROOT --vg-eval VG_EVAL
       --vg-image-root VG_IMAGE_ROOT --output-dir OUTPUT_DIR [--rate RATE]
       [--seed SEED]

options:
  -h, --help            show this help message and exit
  --m3-eval M3_EVAL
  --m3-image-root M3_IMAGE_ROOT
  --m30k-eval M30K_EVAL
  --m30k-image-root M30K_IMAGE_ROOT
  --vg-eval VG_EVAL
  --vg-image-root VG_IMAGE_ROOT
  --output-dir OUTPUT_DIR
  --rate RATE
  --seed SEED
```

## `src/analysis/human_eval/94_build_counterfactual_manual_audit_xlsx.py`

```text
[ERROR] 当前Python环境缺少xlsxwriter。
请切换到服务器上已有xlsxwriter的Python环境。
原始错误：No module named 'xlsxwriter'
```

## `src/analysis/human_eval/94_build_counterfactual_audit_xlsx_stdlib.py`

```text
usage: 94_build_counterfactual_audit_xlsx_stdlib.py [-h] --input INPUT
                                                    --image-root IMAGE_ROOT
                                                    --output-dir OUTPUT_DIR
                                                    [--n-per-dataset N_PER_DATASET]
                                                    [--seed SEED]

options:
  -h, --help            show this help message and exit
  --input INPUT         数据集名称=/path/to/pairs.full.jsonl
  --image-root IMAGE_ROOT
                        数据集名称=/path/to/image/root
  --output-dir OUTPUT_DIR
  --n-per-dataset N_PER_DATASET
  --seed SEED
```

## `src/evaluation/runtime/102_profile_existing_evaluator_runtime_v1.py`

```text
usage: 102_profile_existing_evaluator_runtime_v1.py [-h] --method
                                                    {text_sft,image_text_sft,vcvt}
                                                    --evaluator EVALUATOR
                                                    --prediction-output
                                                    PREDICTION_OUTPUT
                                                    --profile-dir PROFILE_DIR
                                                    [--warmup-samples WARMUP_SAMPLES]
                                                    [--verify-max-new-tokens VERIFY_MAX_NEW_TOKENS]
                                                    ...

positional arguments:
  evaluator_args

options:
  -h, --help            show this help message and exit
  --method {text_sft,image_text_sft,vcvt}
  --evaluator EVALUATOR
  --prediction-output PREDICTION_OUTPUT
  --profile-dir PROFILE_DIR
  --warmup-samples WARMUP_SAMPLES
  --verify-max-new-tokens VERIFY_MAX_NEW_TOKENS
```

## `src/evaluation/runtime/110_profile_evaluator_runtime_clean_v1.py`

```text
usage: 110_profile_evaluator_runtime_clean_v1.py [-h] --method
                                                 {text_sft,image_text_sft,vcvt}
                                                 --evaluator EVALUATOR
                                                 --profile-dir PROFILE_DIR
                                                 --prediction-output
                                                 PREDICTION_OUTPUT
                                                 [--warmup-samples WARMUP_SAMPLES]
                                                 ...

Profile an existing evaluator without changing its generation logic. Per-
sample latency is measured around the evaluator's main tqdm loop.

positional arguments:
  evaluator_args        Arguments passed unchanged to the evaluator after --.

options:
  -h, --help            show this help message and exit
  --method {text_sft,image_text_sft,vcvt}
  --evaluator EVALUATOR
  --profile-dir PROFILE_DIR
  --prediction-output PREDICTION_OUTPUT
  --warmup-samples WARMUP_SAMPLES
```

## `src/backbones/internvl3/121_train_internvl3_8b_vcvt_multilang_v3_noautocast_all.py`

```text
usage: 121_train_internvl3_8b_vcvt_multilang_v3_noautocast_all.py
       [-h] --model-path MODEL_PATH --text-train TEXT_TRAIN --pair-train
       PAIR_TRAIN --output-dir OUTPUT_DIR --target-lang-code TARGET_LANG_CODE
       --target-lang-name TARGET_LANG_NAME [--max-updates MAX_UPDATES]
       [--per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE]
       [--gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS]
       [--learning-rate LEARNING_RATE] [--weight-decay WEIGHT_DECAY]
       [--warmup-steps WARMUP_STEPS] [--max-grad-norm MAX_GRAD_NORM]
       [--alpha ALPHA] [--lora-r LORA_R] [--lora-alpha LORA_ALPHA]
       [--lora-dropout LORA_DROPOUT] [--max-length MAX_LENGTH]
       [--image-size IMAGE_SIZE] [--max-num-patches MAX_NUM_PATCHES]
       [--eval-size EVAL_SIZE] [--eval-every EVAL_EVERY]
       [--save-every SAVE_EVERY] [--log-every LOG_EVERY] [--seed SEED]
       [--resume RESUME] [--audit-all-images]

InternVL3-8B multilingual Full VCVT QLoRA training.

options:
  -h, --help            show this help message and exit
  --model-path MODEL_PATH
  --text-train TEXT_TRAIN
  --pair-train PAIR_TRAIN
  --output-dir OUTPUT_DIR
  --target-lang-code TARGET_LANG_CODE
  --target-lang-name TARGET_LANG_NAME
  --max-updates MAX_UPDATES
  --per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE
  --gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS
  --learning-rate LEARNING_RATE
  --weight-decay WEIGHT_DECAY
  --warmup-steps WARMUP_STEPS
  --max-grad-norm MAX_GRAD_NORM
  --alpha ALPHA
  --lora-r LORA_R
  --lora-alpha LORA_ALPHA
  --lora-dropout LORA_DROPOUT
  --max-length MAX_LENGTH
  --image-size IMAGE_SIZE
  --max-num-patches MAX_NUM_PATCHES
  --eval-size EVAL_SIZE
  --eval-every EVAL_EVERY
  --save-every SAVE_EVERY
  --log-every LOG_EVERY
  --seed SEED
  --resume RESUME       'auto', 'none', or an explicit checkpoint directory.
  --audit-all-images
```

## `src/backbones/internvl3/118_train_internvl3_8b_vcvt_multilang_v2_noautocast_lang.py`

```text
usage: 118_train_internvl3_8b_vcvt_multilang_v2_noautocast_lang.py
       [-h] --model-path MODEL_PATH --text-train TEXT_TRAIN --pair-train
       PAIR_TRAIN --output-dir OUTPUT_DIR --target-lang-code TARGET_LANG_CODE
       --target-lang-name TARGET_LANG_NAME [--max-updates MAX_UPDATES]
       [--per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE]
       [--gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS]
       [--learning-rate LEARNING_RATE] [--weight-decay WEIGHT_DECAY]
       [--warmup-steps WARMUP_STEPS] [--max-grad-norm MAX_GRAD_NORM]
       [--alpha ALPHA] [--lora-r LORA_R] [--lora-alpha LORA_ALPHA]
       [--lora-dropout LORA_DROPOUT] [--max-length MAX_LENGTH]
       [--image-size IMAGE_SIZE] [--max-num-patches MAX_NUM_PATCHES]
       [--eval-size EVAL_SIZE] [--eval-every EVAL_EVERY]
       [--save-every SAVE_EVERY] [--log-every LOG_EVERY] [--seed SEED]
       [--resume RESUME] [--audit-all-images]

InternVL3-8B multilingual Full VCVT QLoRA training.

options:
  -h, --help            show this help message and exit
  --model-path MODEL_PATH
  --text-train TEXT_TRAIN
  --pair-train PAIR_TRAIN
  --output-dir OUTPUT_DIR
  --target-lang-code TARGET_LANG_CODE
  --target-lang-name TARGET_LANG_NAME
  --max-updates MAX_UPDATES
  --per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE
  --gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS
  --learning-rate LEARNING_RATE
  --weight-decay WEIGHT_DECAY
  --warmup-steps WARMUP_STEPS
  --max-grad-norm MAX_GRAD_NORM
  --alpha ALPHA
  --lora-r LORA_R
  --lora-alpha LORA_ALPHA
  --lora-dropout LORA_DROPOUT
  --max-length MAX_LENGTH
  --image-size IMAGE_SIZE
  --max-num-patches MAX_NUM_PATCHES
  --eval-size EVAL_SIZE
  --eval-every EVAL_EVERY
  --save-every SAVE_EVERY
  --log-every LOG_EVERY
  --seed SEED
  --resume RESUME       'auto', 'none', or an explicit checkpoint directory.
  --audit-all-images
```

## `src/backbones/internvl3/114_train_internvl3_8b_vcvt_multilang_v1.py`

```text
usage: 114_train_internvl3_8b_vcvt_multilang_v1.py [-h] --model-path
                                                   MODEL_PATH --text-train
                                                   TEXT_TRAIN --pair-train
                                                   PAIR_TRAIN --output-dir
                                                   OUTPUT_DIR
                                                   --target-lang-code
                                                   TARGET_LANG_CODE
                                                   --target-lang-name
                                                   TARGET_LANG_NAME
                                                   [--max-updates MAX_UPDATES]
                                                   [--per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE]
                                                   [--gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS]
                                                   [--learning-rate LEARNING_RATE]
                                                   [--weight-decay WEIGHT_DECAY]
                                                   [--warmup-steps WARMUP_STEPS]
                                                   [--max-grad-norm MAX_GRAD_NORM]
                                                   [--alpha ALPHA]
                                                   [--lora-r LORA_R]
                                                   [--lora-alpha LORA_ALPHA]
                                                   [--lora-dropout LORA_DROPOUT]
                                                   [--max-length MAX_LENGTH]
                                                   [--image-size IMAGE_SIZE]
                                                   [--max-num-patches MAX_NUM_PATCHES]
                                                   [--eval-size EVAL_SIZE]
                                                   [--eval-every EVAL_EVERY]
                                                   [--save-every SAVE_EVERY]
                                                   [--log-every LOG_EVERY]
                                                   [--seed SEED]
                                                   [--resume RESUME]
                                                   [--audit-all-images]

InternVL3-8B multilingual Full VCVT QLoRA training.

options:
  -h, --help            show this help message and exit
  --model-path MODEL_PATH
  --text-train TEXT_TRAIN
  --pair-train PAIR_TRAIN
  --output-dir OUTPUT_DIR
  --target-lang-code TARGET_LANG_CODE
  --target-lang-name TARGET_LANG_NAME
  --max-updates MAX_UPDATES
  --per-device-train-batch-size PER_DEVICE_TRAIN_BATCH_SIZE
  --gradient-accumulation-steps GRADIENT_ACCUMULATION_STEPS
  --learning-rate LEARNING_RATE
  --weight-decay WEIGHT_DECAY
  --warmup-steps WARMUP_STEPS
  --max-grad-norm MAX_GRAD_NORM
  --alpha ALPHA
  --lora-r LORA_R
  --lora-alpha LORA_ALPHA
  --lora-dropout LORA_DROPOUT
  --max-length MAX_LENGTH
  --image-size IMAGE_SIZE
  --max-num-patches MAX_NUM_PATCHES
  --eval-size EVAL_SIZE
  --eval-every EVAL_EVERY
  --save-every SAVE_EVERY
  --log-every LOG_EVERY
  --seed SEED
  --resume RESUME       'auto', 'none', or an explicit checkpoint directory.
  --audit-all-images
```

## `src/backbones/internvl3/126_eval_internvl3_8b_vcvt_m3_fourlangs_v2_adapterfix.py`

```text
usage: 126_eval_internvl3_8b_vcvt_m3_fourlangs_v2_adapterfix.py
       [-h] --model-path MODEL_PATH --adapter-path ADAPTER_PATH --input INPUT
       --output-dir OUTPUT_DIR --lang {cs,de,fr,hi,lv,tr}
       [--max-samples MAX_SAMPLES] [--max-claims MAX_CLAIMS]
       [--max-supported MAX_SUPPORTED]
       [--verify-max-new-tokens VERIFY_MAX_NEW_TOKENS]
       [--translate-max-new-tokens TRANSLATE_MAX_NEW_TOKENS]
       [--image-size IMAGE_SIZE] [--log-every LOG_EVERY] [--resume]

options:
  -h, --help            show this help message and exit
  --model-path MODEL_PATH
  --adapter-path ADAPTER_PATH
  --input INPUT
  --output-dir OUTPUT_DIR
  --lang {cs,de,fr,hi,lv,tr}
  --max-samples MAX_SAMPLES
  --max-claims MAX_CLAIMS
  --max-supported MAX_SUPPORTED
  --verify-max-new-tokens VERIFY_MAX_NEW_TOKENS
  --translate-max-new-tokens TRANSLATE_MAX_NEW_TOKENS
  --image-size IMAGE_SIZE
  --log-every LOG_EVERY
  --resume
```

## `src/backbones/internvl3/126_eval_internvl3_8b_vcvt_m3_fourlangs_v1.py`

```text
usage: 126_eval_internvl3_8b_vcvt_m3_fourlangs_v1.py [-h] --model-path
                                                     MODEL_PATH --adapter-path
                                                     ADAPTER_PATH --input
                                                     INPUT --output-dir
                                                     OUTPUT_DIR --lang
                                                     {cs,de,fr,hi,lv,tr}
                                                     [--max-samples MAX_SAMPLES]
                                                     [--max-claims MAX_CLAIMS]
                                                     [--max-supported MAX_SUPPORTED]
                                                     [--verify-max-new-tokens VERIFY_MAX_NEW_TOKENS]
                                                     [--translate-max-new-tokens TRANSLATE_MAX_NEW_TOKENS]
                                                     [--image-size IMAGE_SIZE]
                                                     [--log-every LOG_EVERY]
                                                     [--resume]

options:
  -h, --help            show this help message and exit
  --model-path MODEL_PATH
  --adapter-path ADAPTER_PATH
  --input INPUT
  --output-dir OUTPUT_DIR
  --lang {cs,de,fr,hi,lv,tr}
  --max-samples MAX_SAMPLES
  --max-claims MAX_CLAIMS
  --max-supported MAX_SUPPORTED
  --verify-max-new-tokens VERIFY_MAX_NEW_TOKENS
  --translate-max-new-tokens TRANSLATE_MAX_NEW_TOKENS
  --image-size IMAGE_SIZE
  --log-every LOG_EVERY
  --resume
```

## `src/backbones/qwen3vl8b/135_score_qwen3vl8b_vcvt_m3_explicit_files_bleu_comet_v2.py`

```text
Traceback (most recent call last):
  File "/path/to/user/VVT_AAAI27_Code_and_Data/vvt-aaai27-anonymous/src/backbones/qwen3vl8b/135_score_qwen3vl8b_vcvt_m3_explicit_files_bleu_comet_v2.py", line 25, in <module>
    from comet import load_from_checkpoint
ImportError: cannot import name 'load_from_checkpoint' from 'comet' (/path/to/user/d2/lib/python3.10/site-packages/comet/__init__.py)
```

## `src/backbones/qwen3vl8b/133_score_qwen3vl8b_vcvt_m3_split_roots_bleu_comet_v1.py`

```text
Traceback (most recent call last):
  File "/path/to/user/VVT_AAAI27_Code_and_Data/vvt-aaai27-anonymous/src/backbones/qwen3vl8b/133_score_qwen3vl8b_vcvt_m3_split_roots_bleu_comet_v1.py", line 38, in <module>
    from comet import load_from_checkpoint
ImportError: cannot import name 'load_from_checkpoint' from 'comet' (/path/to/user/d2/lib/python3.10/site-packages/comet/__init__.py)
```

## `src/backbones/qwen3vl8b/131_score_qwen3vl8b_vcvt_m3_sixlangs_bleu_comet_v1.py`

```text
Traceback (most recent call last):
  File "/path/to/user/VVT_AAAI27_Code_and_Data/vvt-aaai27-anonymous/src/backbones/qwen3vl8b/131_score_qwen3vl8b_vcvt_m3_sixlangs_bleu_comet_v1.py", line 19, in <module>
    from comet import load_from_checkpoint
ImportError: cannot import name 'load_from_checkpoint' from 'comet' (/path/to/user/d2/lib/python3.10/site-packages/comet/__init__.py)
```
