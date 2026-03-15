#!/bin/bash
# Forge Training Pipeline
# Downloads JSONL from S3, trains LoRA adapters using Unsloth, uploads adapters to S3
# Triggered via IoT: forge/training/new (after extraction completes)

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$SCRIPT_DIR"
TRAINING_DATA_DIR="$ROOT_DIR/training_data"
OUTPUT_DIR="$ROOT_DIR/output_adapters"

# --- Configuration from IoT payload ---
TRAINING_MODEL="${TRAINING_MODEL:-meta-llama/Llama-3.1-8B}"
EXTRACTION_JOB_ID="${EXTRACTION_JOB_ID:-}"
S3_BUCKET="${S3_BUCKET:-phiskel-extraction-data}"
S3_PREFIX="${S3_PREFIX:-extraction-jobs}"
AUTHENTICATED_USER_ID="${AUTHENTICATED_USER_ID:-nosana-user}"

# Training hyperparameters
NUM_EPOCHS="${NUM_EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRADIENT_ACCUMULATION="${GRADIENT_ACCUMULATION:-4}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-2048}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-16}"

if [ -z "$EXTRACTION_JOB_ID" ]; then
    echo "Error: EXTRACTION_JOB_ID must be provided via environment variable."
    echo "Usage: EXTRACTION_JOB_ID=\"job-id\" ./run_training.sh"
    exit 1
fi

echo "============================================="
echo "   Forge Training Pipeline"
echo "============================================="
echo "Training Model: $TRAINING_MODEL"
echo "Extraction Job ID: $EXTRACTION_JOB_ID"
echo "S3 Bucket: $S3_BUCKET"
echo "============================================="

# =============================================
# PHASE 0: Initial Cleanup
# =============================================
echo "============================================="
echo "PHASE 0: Initial Cleanup"
echo "============================================="

echo "Cleaning up any leftover files from previous runs..."

if [ -d "$TRAINING_DATA_DIR" ] && [ "$(ls -A $TRAINING_DATA_DIR 2>/dev/null)" ]; then
    rm -f "$TRAINING_DATA_DIR"/*
    echo " + Deleted files in training_data"
fi

if [ -d "$OUTPUT_DIR" ] && [ "$(ls -A $OUTPUT_DIR 2>/dev/null)" ]; then
    rm -f "$OUTPUT_DIR"/*
    echo " + Deleted files in output_adapters"
fi

# =============================================
# PHASE 1: Download JSONL from S3
# =============================================
echo "============================================="
echo "PHASE 1: Downloading JSONL from S3"
echo "============================================="

mkdir -p "$TRAINING_DATA_DIR"

echo "Downloading from s3://$S3_BUCKET/$S3_PREFIX/$EXTRACTION_JOB_ID/..."

python3 -m src.download_from_s3 \
    --job-id "$EXTRACTION_JOB_ID" \
    --bucket "$S3_BUCKET" \
    --prefix "$S3_PREFIX" \
    --output-dir "$TRAINING_DATA_DIR"

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to download training data from S3"
    exit 1
fi

# Verify files were downloaded
JSONL_COUNT=$(ls -1 "$TRAINING_DATA_DIR"/*.jsonl 2>/dev/null | wc -l)
if [ "$JSONL_COUNT" -eq 0 ]; then
    echo "ERROR: No JSONL files found in $TRAINING_DATA_DIR"
    exit 1
fi

echo " + Downloaded $JSONL_COUNT JSONL file(s)"

# =============================================
# PHASE 2: QLoRA Training with Unsloth
# =============================================
echo "============================================="
echo "PHASE 2: QLoRA Training with Unsloth"
echo "============================================="

echo "Starting training..."
echo "  Model: $TRAINING_MODEL"
echo "  Epochs: $NUM_EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Gradient Accumulation: $GRADIENT_ACCUMULATION"
echo "  Learning Rate: $LEARNING_RATE"
echo "  Max Seq Length: $MAX_SEQ_LENGTH"
echo "  LoRA R: $LORA_R"
echo "  LoRA Alpha: $LORA_ALPHA"

cd "$ROOT_DIR" || exit 1

python3 -m src.train_unsloth \
    --model-name "$TRAINING_MODEL" \
    --data-dir "$TRAINING_DATA_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --num-epochs "$NUM_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --gradient-accumulation "$GRADIENT_ACCUMULATION" \
    --learning-rate "$LEARNING_RATE" \
    --max-seq-length "$MAX_SEQ_LENGTH" \
    --lora-r "$LORA_R" \
    --lora-alpha "$LORA_ALPHA" \
    --job-id "$EXTRACTION_JOB_ID"

if [ $? -ne 0 ]; then
    echo "ERROR: Training failed"
    exit 1
fi

echo " + Training complete! Adapters saved to $OUTPUT_DIR"

# =============================================
# PHASE 3: Upload Adapters to S3
# =============================================
echo "============================================="
echo "PHASE 3: Uploading Adapters to S3"
echo "============================================="

# Generate adapter ID
TIMESTAMP=$(date +"%Y%m%d-%H%M%S")
ADAPTER_ID="${EXTRACTION_JOB_ID}-trained-${TIMESTAMP}"

echo "Adapter ID: $ADAPTER_ID"
echo "Uploading to S3: s3://$S3_BUCKET/adapters/$ADAPTER_ID/"

# Upload adapters
python3 -m src.upload_adapters \
    --adapter-dir "$OUTPUT_DIR" \
    --adapter-id "$ADAPTER_ID" \
    --bucket "$S3_BUCKET" \
    --prefix "adapters" \
    --user-id "$AUTHENTICATED_USER_ID" \
    --training-model "$TRAINING_MODEL" \
    --extraction-job-id "$EXTRACTION_JOB_ID"

if [ $? -eq 0 ]; then
    echo " + Adapters uploaded successfully!"
    echo "[TRAINING_COMPLETE] s3://$S3_BUCKET/adapters/$ADAPTER_ID/"
    echo "[PIPELINE_RESULT_ADAPTER_ID] $ADAPTER_ID"
else
    echo " !!Error: Failed to upload adapters to S3"
    exit 1
fi

# =============================================
# PHASE 4: Cleanup
# =============================================
echo "============================================="
echo "PHASE 4: Cleanup"
echo "============================================="

echo "Cleaning up temporary files..."

# Archive logs
LOGS_DIR="$ROOT_DIR/logs/training_jobs/$ADAPTER_ID"
mkdir -p "$LOGS_DIR"

if [ -d "$TRAINING_DATA_DIR" ] && [ "$(ls -A $TRAINING_DATA_DIR 2>/dev/null)" ]; then
    cp -r "$TRAINING_DATA_DIR"/* "$LOGS_DIR/" 2>/dev/null || true
    echo " + Archived training data"
fi

# Clean directories
if [ -d "$TRAINING_DATA_DIR" ] && [ "$(ls -A $TRAINING_DATA_DIR 2>/dev/null)" ]; then
    rm -f "$TRAINING_DATA_DIR"/*
    echo " + Cleaned training_data directory"
fi

echo "============================================="
echo "Training Pipeline Complete!"
echo "============================================="
echo "Adapter ID: $ADAPTER_ID"
echo "Logs saved to: $LOGS_DIR"
echo "============================================="
