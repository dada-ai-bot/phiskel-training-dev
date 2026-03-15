#!/bin/bash
set -e

echo "========================================="
echo "  Forge Training Service                "
echo "========================================="

# Decrypt certs if provided
if [ -n "$IOT_CERT_BASE64" ]; then
    mkdir -p /workspace/certs
    echo "$IOT_CERT_BASE64" | base64 -d > /workspace/certs/certificate.pem.crt
    echo "$IOT_PRIVATE_KEY_BASE64" | base64 -d > /workspace/certs/private.pem.key
    echo "$IOT_CA_BASE64" | base64 -d > /workspace/certs/AmazonRootCA1.pem
    export IOT_CERT_PATH="/workspace/certs/certificate.pem.crt"
    export IOT_PRIVATE_KEY_PATH="/workspace/certs/private.pem.key"
    export IOT_CA_PATH="/workspace/certs/AmazonRootCA1.pem"
fi

cd /workspace

export JOB_TYPE=training

# Nosana mode: decode payload and run training pipeline
if [ "$NOSANA_MODE" = "true" ]; then
    echo "Running in Nosana mode - executing training pipeline..."
    
    if [ -n "$FORGE_PAYLOAD" ]; then
        echo "$FORGE_PAYLOAD" | base64 -d > /tmp/forge_payload.json
        echo "Decoded forge payload"
        
        # Extract env vars from payload
        eval $(python3 -c "
import json, os
with open('/tmp/forge_payload.json') as f:
    data = json.load(f)
p = data.get('payload', {})
print(f'export EXTRACTION_JOB_ID=\"{p.get(\"extractionJobId\", \"\")}\"')
print(f'export CHAR_NAME=\"{p.get(\"char_name\", \"\")}\"')
print(f'export TRAINING_MODEL=\"{p.get(\"trainingModel\", \"\")}\"')
print(f'export S3_BUCKET=\"{p.get(\"s3Bucket\", \"phiskel-extraction-data\")}\"')
print(f'export S3_PREFIX=\"{p.get(\"s3Prefix\", \"extraction-jobs\")}\"')
print(f'export AUTHENTICATED_USER_ID=\"{data.get(\"authenticatedUserId\", \"nosana-user\")}\"')
hp = p.get('hyperparams', {})
if hp.get('numEpochs'): print(f'export NUM_EPOCHS=\"{hp[\"numEpochs\"]}\"')
if hp.get('batchSize'): print(f'export BATCH_SIZE=\"{hp[\"batchSize\"]}\"')
if hp.get('gradientAccumulation'): print(f'export GRADIENT_ACCUMULATION=\"{hp[\"gradientAccumulation\"]}\"')
if hp.get('learningRate'): print(f'export LEARNING_RATE=\"{hp[\"learningRate\"]}\"')
if hp.get('maxSeqLength'): print(f'export MAX_SEQ_LENGTH=\"{hp[\"maxSeqLength\"]}\"')
if hp.get('loraR'): print(f'export LORA_R=\"{hp[\"loraR\"]}\"')
if hp.get('loraAlpha'): print(f'export LORA_ALPHA=\"{hp[\"loraAlpha\"]}\"')
")
    fi
    
    # Run training and capture output
    set +e
    OUTPUT=$(./run_training.sh 2>&1)
    EXIT_CODE=$?
    set -e
    
    echo "$OUTPUT"
    
    # Parse adapter ID from output
    ADAPTER_ID=$(echo "$OUTPUT" | grep "\[PIPELINE_RESULT_ADAPTER_ID\]" | awk '{print $2}')
    
    if [ $EXIT_CODE -eq 0 ] && [ -n "$ADAPTER_ID" ]; then
        echo "Training completed successfully! Adapter ID: $ADAPTER_ID"
        
        # Callback to API to trigger model record creation
        if [ -n "$API_CALLBACK_URL" ]; then
            echo "Notifying API of training completion..."
            python3 -c "
import json
import urllib.request
import os

url = '$API_CALLBACK_URL'
payload = {
    'userId': os.environ.get('AUTHENTICATED_USER_ID', 'unknown'),
    'characterName': os.environ.get('CHAR_NAME', 'Unknown'),
    'extractionJobId': os.environ.get('EXTRACTION_JOB_ID', ''),
    'trainingJobId': os.environ.get('EXTRACTION_JOB_ID', '') + '-train',
    'adapterPath': 's3://' + os.environ.get('S3_BUCKET', 'phiskel-extraction-data') + '/adapters/$ADAPTER_ID/',
    'qualityLevel': int(os.environ.get('QUALITY_LEVEL', '0')),
    's3Bucket': os.environ.get('S3_BUCKET', 'phiskel-extraction-data'),
    's3Prefix': 'adapters',
    'status': 'success'
}

req = urllib.request.Request(
    url,
    data=json.dumps(payload).encode('utf-8'),
    headers={'Content-Type': 'application/json'},
    method='POST'
)
try:
    with urllib.request.urlopen(req, timeout=30) as response:
        print(f'API callback successful: {response.status}')
except Exception as e:
    print(f'API callback failed: {e}')
"
        else
            echo "API_CALLBACK_URL not set - skipping API notification"
        fi
    else
        echo "Training failed or no adapter ID captured (exit code: $EXIT_CODE)"
    fi
    
    exit $EXIT_CODE
fi

# Otherwise, start MQTT listener for IoT commands
echo "Starting MQTT listener for IoT commands..."
python3 -m src.main &
MQTT_PID=$!
wait $MQTT_PID
