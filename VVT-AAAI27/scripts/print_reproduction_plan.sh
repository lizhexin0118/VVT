#!/usr/bin/env bash
set -euo pipefail
cat <<'EOF'
VVT reproduction plan (this script only prints the order; it does not launch jobs)

1. Normalize public datasets into the JSONL schemas in docs/DATA.md.
2. Extract source-grounded claims with Stanza.
3. Filter to Color, Quantity, Action, and Relation.
4. Build image-verification inputs and verify each candidate claim.
5. Construct same-image counterfactual claim pairs.
6. Align source-side claim structures with target-language manifests.
7. Train Text-SFT, Image-Text-SFT, and VVT using the frozen paper settings.
8. Select checkpoint-2500; the reported training budget is 2,500 updates.
9. Run official-test inference with selective routing and source-only fallback.
10. Score BLEU, chrF++, COMET, CCDA, perturbation, routing, and runtime.

Use docs/CLI_REFERENCE.md and each script's --help output for exact arguments.
EOF
