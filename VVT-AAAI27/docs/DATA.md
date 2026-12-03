# Data

This repository does not redistribute full image corpora, benchmark files, or model checkpoints. Download the datasets from their official sources and comply with their respective licenses and terms.

## Benchmarks and splits

| Benchmark | Directions | Training | Development | Test |
|---|---|---:|---:|---:|
| M3-AmbigCaps | en-hi, en-tr, en-lv, en-cs, en-de, en-fr | 89,601 | 1,000 | 1,000 |
| Multi30K Task 1 | en-cs, en-de, en-fr | 29,000 | — | 1,000 (`test_2016`) |
| WMT Visual Genome | en-hi, en-ml, en-ha, en-bn | 28,930 | 998 | 1,595 |

The WMT-VG challenge split is excluded from the reported test evaluation. The experiments use complete images; bounding boxes are retained only for data traceability and are not provided to the model as cropped visual inputs.

## JSONL conventions

The preprocessing and training scripts use JSONL manifests with stable sample identifiers and fields such as:

- `sample_id`
- `split`
- `src_text`
- `target_text` or reference text
- `image_path`
- `target_lang_code`

Individual scripts accept their exact input/output paths as command-line arguments. Use `--help` to inspect script-specific required fields and options. Replace image paths with valid local paths before running image-dependent stages.

## Models and weights

Pretrained model weights and trained LoRA adapters are not included. Supply local model and adapter paths to the relevant scripts.
