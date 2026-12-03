# VVT: Verified Selective Visual Conditioning for Multimodal Translation

Official code release candidate for the AAAI-27 paper:

**Seeing Is Not Always Believing: Verified Selective Visual Conditioning for Multimodal Translation**

VVT separates visual evidence verification from translation generation. It extracts source-grounded visual claims, verifies each claim against the paired image, and transfers only image-supported claims as compact textual evidence. If no claim is extracted or no claim is verified as supported, translation falls back to the source-only route.

## Method overview

The operational claim types are **Color, Quantity, Action, and Relation**. Source-grounded claim extraction is deterministic preprocessing. The image is used by the verifier, but the raw image is not passed to final translation generation.

The joint objective is:

\[
\mathcal{L}=(1-\alpha)\frac{\mathcal{L}_{\mathrm{text}}+\mathcal{L}_{\mathrm{evidence}}}{2}
+\alpha\mathcal{L}_{\mathrm{verify}},
\qquad \alpha=0.15.
\]

## Benchmarks

The experiments cover 13 English-to-target directions:

- **M3-AmbigCaps:** Hindi, Turkish, Latvian, Czech, German, and French.
- **WMT Visual Genome:** Hindi, Malayalam, Hausa, and Bengali.
- **Multi30K Task 1:** Czech, German, and French.

The primary backbone is Qwen3-VL-4B. Backbone generalization experiments use Qwen3-VL-8B and InternVL3-8B.

## Repository structure

```text
VVT-AAAI27/
├── configs/
│   └── paper_config.json
├── docs/
│   ├── CLI_REFERENCE.md
│   ├── DATA.md
│   ├── EXPECTED_RESULTS.md
│   ├── PUBLIC_RELEASE_CHECKLIST.md
│   ├── RELEASE_AUDIT.md
│   └── REPRODUCIBILITY.md
├── scripts/
│   ├── print_reproduction_plan.sh
│   └── run_smoke_test.sh
├── src/
│   ├── analysis/
│   ├── backbones/
│   ├── claims/
│   ├── evaluation/
│   ├── inference/
│   ├── preprocess/
│   └── training/
├── tests/
├── validate_release.py
├── PROVENANCE.json
└── SOURCE_MANIFEST.json
```

## Environment

The reported primary environment used Python 3.10.16, PyTorch 2.5.1 with CUDA 12.4, Transformers 4.57.1, PEFT 0.17.1, bitsandbytes 0.48.1, Accelerate 1.11.0, Datasets 4.2.0, and SacreBLEU 2.5.1.

Install a CUDA-compatible PyTorch and matching torchvision build first. Then install the remaining dependencies:

```bash
pip install -r requirements.txt
python -c "import stanza; stanza.download('en')"
```

## Training configuration

The reported VVT and matched SFT experiments use a **2,500-update budget**, with evaluation and checkpoint saving every 500 updates. The final checkpoint is `checkpoint-2500`. The verification weight is fixed at **alpha = 0.15**, selected on the M3-AmbigCaps English-to-Hindi development set and then kept unchanged across the remaining directions and datasets.

A separate development-only checkpoint-selection diagnostic was extended to 3,000 updates; this is not the training budget used for the reported experiments.

The main training scripts expose their complete arguments through `--help`. Example:

```bash
python src/training/29_train_qwen3vl_lora_vcvt_from_base_v2_multilang_safe.py --help
```

A representative command template is:

```bash
python src/training/29_train_qwen3vl_lora_vcvt_from_base_v2_multilang_safe.py \
  --model-path /path/to/Qwen3-VL-4B \
  --text-train-file /path/to/text_train.jsonl \
  --pair-train-file /path/to/verified_claim_pairs.jsonl \
  --output-dir ./runs/vvt/en-hi \
  --target-lang-name Hindi \
  --target-lang-code hi \
  --max-updates 2500 \
  --alpha 0.15 \
  --eval-steps 500 \
  --save-steps 500 \
  --load-4bit \
  --fp16 \
  --freeze-visual
```

Replace all `/path/to/...` values with local dataset and checkpoint locations. The scripts do not assume a particular server, username, or directory layout.

## Reproduction order

1. Normalize the public benchmark data into the JSONL schemas described in `docs/DATA.md`.
2. Extract source-grounded claims with the Stanza-based preprocessing script.
3. Retain the four operational claim types: Color, Quantity, Action, and Relation.
4. Build image-verification inputs and verify candidate claims.
5. Construct same-image counterfactual claim pairs.
6. Align source-side claim structures with each target-language training manifest.
7. Train the matched Text-SFT, Image-Text-SFT, and VVT systems.
8. Run official-test inference using the selected checkpoint.
9. Compute BLEU, chrF++, COMET, CCDA, perturbation, routing, and runtime analyses.

This is a staged research pipeline, not a single one-command training job. Use `docs/CLI_REFERENCE.md` and each script's `--help` output for exact arguments. `scripts/print_reproduction_plan.sh` prints the stage order; it does not launch GPU jobs.

## Validation

Run the static release checks:

```bash
bash scripts/run_smoke_test.sh
```

Run the helper unit tests:

```bash
python -m unittest discover -s tests -v
```

## Data, weights, and licensing

The repository does **not** redistribute full benchmark datasets, image corpora, pretrained model weights, or trained LoRA checkpoints. Follow the dataset providers' terms and supply local paths to the scripts.

A public code license has not yet been selected. See `LICENSE_PENDING.md` and resolve it with all authors before public release.

## Release status

This archive is a **GitHub release candidate**, not yet a fully verified final public release. The remaining author-side items are listed in `docs/RELEASE_AUDIT.md`, including the exact paired-significance, human-evaluation aggregation, and checkpoint/alpha-analysis scripts. Do not describe those missing analysis scripts as included until they have been added and validated.
