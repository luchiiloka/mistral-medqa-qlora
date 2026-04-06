#!/usr/bin/env bash
# =============================================================================
#  mistral-medqa-qlora — End-to-end Training Pipeline
#
#  Usage (run from repo root):
#    bash scripts/train.sh
#
#  What this does:
#    1. Install Python dependencies
#    2. Download and preprocess MedQA dataset
#    3. Run QLoRA fine-tuning (~2-3 hours on T4)
#    4. Evaluate before/after accuracy on test set
#
#  Requirements:
#    - CUDA GPU with 16 GB+ VRAM (Google Colab T4 or better)
#    - .env file with HF_TOKEN, WANDB_API_KEY, HF_ADAPTER_REPO
# =============================================================================

set -euo pipefail  # Exit on error, undefined vars, pipe failures

# ── Colors for output ─────────────────────────────────────────────────────────
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'  # No color

log_step() { echo -e "\n${GREEN}[$(date +%H:%M:%S)] $1${NC}"; }
log_warn() { echo -e "${YELLOW}[WARN] $1${NC}"; }
log_error() { echo -e "${RED}[ERROR] $1${NC}"; }

# ── Check CUDA ────────────────────────────────────────────────────────────────
log_step "Checking GPU availability..."
if ! python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'" 2>/dev/null; then
    log_error "CUDA not available. This project requires a CUDA-enabled GPU."
    log_error "On Google Colab: Runtime → Change runtime type → T4 GPU"
    exit 1
fi
python -c "
import torch
gpu = torch.cuda.get_device_name(0)
vram = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f'  GPU: {gpu}')
print(f'  VRAM: {vram:.1f} GB')
if vram < 14:
    print('  WARNING: Less than 14 GB VRAM detected — may encounter OOM errors')
"

echo ""
echo "============================================================"
echo "  mistral-medqa-qlora  |  QLoRA Training Pipeline"
echo "============================================================"

# ── Step 1: Install dependencies ─────────────────────────────────────────────
log_step "[1/4] Installing dependencies..."
pip install -q -r requirements.txt
echo -e "  ${GREEN}✓ Dependencies installed${NC}"

# ── Step 2: Preprocess dataset ────────────────────────────────────────────────
log_step "[2/4] Downloading and preprocessing MedQA dataset..."
echo "  This downloads ~50 MB from HuggingFace Hub..."
python -m src.data.preprocess

if [ ! -f "data/processed/train.jsonl" ]; then
    log_error "Preprocessing failed — data/processed/train.jsonl not found"
    exit 1
fi
TRAIN_COUNT=$(wc -l < data/processed/train.jsonl)
echo -e "  ${GREEN}✓ Dataset ready: ${TRAIN_COUNT} training examples${NC}"

# ── Step 3: QLoRA fine-tuning ─────────────────────────────────────────────────
log_step "[3/4] Starting QLoRA fine-tuning..."
echo "  Model    : mistralai/Mistral-7B-Instruct-v0.2"
echo "  Precision: 4-bit NF4 (bitsandbytes QLoRA)"
echo "  LoRA rank: 16, alpha: 32"
echo "  Optimizer: paged_adamw_8bit"
echo "  Estimated time on T4: ~2-3 hours for 3 epochs"
echo ""

python -m src.training.trainer \
    --training_config configs/training_config.yaml \
    --lora_config configs/lora_config.yaml

if [ ! -d "outputs/mistral-medqa-qlora/final_adapter" ]; then
    log_error "Training failed — adapter weights not found"
    exit 1
fi
echo -e "\n  ${GREEN}✓ Training complete. Adapter saved to: outputs/mistral-medqa-qlora/final_adapter${NC}"

# ── Step 4: Evaluation ───────────────────────────────────────────────────────
log_step "[4/4] Evaluating on USMLE test set..."
echo "  Running full evaluation on ${TRAIN_COUNT} test examples..."
echo "  (Use --max_samples 200 for a faster ~15 min evaluation)"

python -m src.evaluation.evaluate \
    --mode both \
    --adapter_path outputs/mistral-medqa-qlora/final_adapter \
    --test_data data/processed/test.jsonl \
    --output outputs/evaluation_results.json

echo ""
echo "============================================================"
echo "  Pipeline complete!"
echo "  Adapter weights : outputs/mistral-medqa-qlora/final_adapter"
echo "  Eval results    : outputs/evaluation_results.json"
echo ""
echo "  Next steps:"
echo "  1. Push adapter to HuggingFace Hub:"
echo "     Set HF_ADAPTER_REPO in .env, then re-run trainer.py"
echo "  2. Run local chat demo:"
echo "     OPENAI_API_KEY=sk-... python app/app.py"
echo "  3. Deploy to HuggingFace Spaces:"
echo "     See README.md → Deployment section"
echo "============================================================"
