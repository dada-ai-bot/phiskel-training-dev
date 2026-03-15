"""
Adapter Uploader

Uploads trained LoRA adapters to S3 after pipeline completion using MQTT presigned URLs.
"""

import os
import glob
import json
import logging
import time
import requests
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class AdapterUploader:
    """Handles uploading LoRA adapter files to S3 via MQTT presigned URLs."""

    def __init__(
        self,
        mqtt_client,
        user_id: str,
        model_name: str,
        character_name: str,
        adapter_id: str,
        specifications: Optional[Dict] = None,
    ):
        """
        Initialize adapter uploader.

        Args:
            mqtt_client: MQTT client instance for communication
            user_id: User ID for S3 folder structure
            model_name: Model name for folder structure
            character_name: Character name for metadata
            specifications: Optional specifications for metadata
        """
        self.mqtt = mqtt_client
        self.user_id = user_id
        self.model_name = model_name
        self.character_name = character_name
        self.adapter_id = adapter_id
        self.specifications = specifications or {}
        self.output_dir = Path("/workspace/output_adapters")

    def upload_adapters(self) -> bool:
        """
        Main upload flow: find files, request URLs, upload, notify completion.

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Find adapter files
            adapter_files = self.find_adapter_files()

            if not adapter_files:
                logger.error("No adapter files found in %s", self.output_dir)
                return False

            logger.info(f"Found {len(adapter_files)} adapter files to upload")

            # Request upload URLs via MQTT
            # Use full model name (e.g. "Qwen/Qwen3-8B") for S3 path
            # S3 path: {model_name}/{adapter_id}/
            folder_key = f"{self.model_name}/{self.adapter_id}"
            upload_urls = self.request_upload_urls(folder_key, adapter_files)

            if not upload_urls or len(upload_urls) != len(adapter_files):
                logger.error("Failed to get all upload URLs")
                return False

            # Upload each file
            for file_path, url_info in zip(adapter_files, upload_urls):
                logger.info(f"Uploading {os.path.basename(file_path)}...")
                self.upload_file(file_path, url_info)

            logger.info("All adapters uploaded successfully!")

            return True

        except Exception as e:
            logger.error(f"Adapter upload failed: {e}", exc_info=True)
            return False

    def find_adapter_files(self) -> List[str]:
        """
        Find all LoRA adapter files in the output directory.

        Returns:
            List of file paths
        """
        if not self.output_dir.exists():
            logger.warning(f"Output directory does not exist: {self.output_dir}")
            return []

        # Only upload files required for vLLM LoRA serving
        # Tokenizer files (tokenizer.json, tokenizer_config.json, special_tokens_map.json)
        # are NOT needed — vLLM loads them from the base model
        patterns = [
            "adapter_model.safetensors",  # LoRA weights (safetensors format)
            "adapter_config.json",  # LoRA config (rank, alpha, target modules)
            "adapter_model.bin",  # Alternative weight format (PyTorch)
        ]

        files = []
        for pattern in patterns:
            found = glob.glob(str(self.output_dir / pattern))
            files.extend(found)
            logger.debug(f"Pattern {pattern}: found {len(found)} files")

        return sorted(files)

    def request_upload_urls(self, folder_key: str, file_paths: List[str]) -> List[Dict]:
        """
        Request presigned upload URLs from Lambda via MQTT.

        Args:
            folder_key: S3 folder path
            file_paths: List of local file paths

        Returns:
            List of upload URL info dicts
        """
        request_id = f"upload-{int(time.time() * 1000)}"
        filenames = [os.path.basename(f) for f in file_paths]

        logger.info(
            f"Requesting upload URLs for {len(filenames)} files (request_id: {request_id})"
        )

        # Publish MQTT request
        request_payload = {
            "requestId": request_id,
            "folderKey": folder_key,
            "files": filenames,
            "expiresIn": 3600,
            "metadata": {
                "userId": self.user_id,
                "modelName": self.model_name,
                "characterName": self.character_name,
                "adapterName": self.adapter_id,
                "specifications": self.specifications,
            },
        }

        # Publish to upload-request topic
        # Use stage-prefixed topic: {stage}/external/upload-request
        stage = self.mqtt.config.stage
        request_topic = f"{stage}/external/upload-request"

        # Use specific response topic: {stage}/external/upload-response/{requestId}
        # This matches the updated logic in upload-processor.ts
        response_topic = f"{stage}/external/upload-response/{request_id}"

        # Add replyTo to payload
        request_payload["replyTo"] = response_topic

        # Subscribe specifically to our response topic BEFORE publishing
        logger.info(f"Subscribing to response topic: {response_topic}")
        self.mqtt.subscribe_to_topic(response_topic)

        self.mqtt.publish(request_topic, json.dumps(request_payload))
        logger.info(f"➡️ Published upload request to {request_topic}")
        logger.info(f"   Payload size: {len(json.dumps(request_payload))} bytes")

        # Wait for response on upload-response topic
        response = self.mqtt.wait_for_message(response_topic, request_id, timeout=30)

        if not response or not response.get("success"):
            error = (
                response.get("error", "Unknown error")
                if response
                else "No response received"
            )
            raise RuntimeError(f"Upload URL request failed: {error}")

        return response.get("uploadUrls", [])

    def upload_file(self, file_path: str, upload_info: Dict) -> None:
        """
        Upload a file to S3 using presigned URL.

        Args:
            file_path: Local file path
            upload_info: Dict with uploadUrl and key
        """
        upload_url = upload_info["uploadUrl"]

        with open(file_path, "rb") as f:
            file_data = f.read()

        response = requests.put(
            upload_url,
            data=file_data,
            headers={"Content-Type": "application/octet-stream"},
        )

        response.raise_for_status()
        logger.info(
            f"✓ Uploaded {os.path.basename(file_path)} ({len(file_data)} bytes)"
        )


if __name__ == "__main__":
    import argparse
    import sys

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Upload trained adapters to S3 via MQTT"
    )
    parser.add_argument(
        "--adapter-dir", required=True, help="Directory containing adapter files"
    )
    parser.add_argument(
        "--adapter-id",
        required=True,
        help="Unique ID for the adapter (unused, kept for compat)",
    )
    parser.add_argument(
        "--user-id", required=True, help="User ID for S3 folder structure"
    )
    parser.add_argument("--char-name", required=True, help="Character name")
    parser.add_argument("--model-name", required=True, help="Base model name")
    parser.add_argument("--description", help="User description for character")
    parser.add_argument("--values", help="User values for character")
    parser.add_argument("--perspective", help="User perspective for character")
    parser.add_argument("--tasks", help="User tasks for character")

    args = parser.parse_args()

    # Collect specifications from args
    specifications = {}
    if args.description:
        specifications["description"] = args.description
    if args.values:
        specifications["values"] = args.values
    if args.perspective:
        specifications["perspective"] = args.perspective
    if args.tasks:
        specifications["tasks"] = args.tasks

    # Try to import MqttClient and Config relative to package structure
    try:
        from src.mqtt_client import MqttClient
        from src.config import Config
    except ImportError:
        # Fallback: add project root to path
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        try:
            from src.mqtt_client import MqttClient
            from src.config import Config
        except ImportError:
            logger.error(
                "Could not import MqttClient. Ensure project root is in PYTHONPATH"
            )
            sys.exit(1)

    logger.info(f"Starting adapter upload for {args.char_name}")

    # Initialize MQTT client with unique suffix to avoid client ID conflicts
    config = Config()
    # Override client_id to avoid conflicts with other connections (e.g., forge executor)
    original_client_id = config.client_id
    # Ensure uniqueness even if run multiple times rapidly
    unique_suffix = f"upload-script-{int(time.time())}-{os.urandom(4).hex()}"
    # Construct ID manually to ensure it follows policy: {app}-{stage}-external-system-{rest}
    # original_client_id is already {app}-{stage}-external-system-{device_id}
    # We want to replace {device_id} with our unique suffix OR append to it if allowed.
    # Policy: arn:aws:iot:*:*:client/${iot:Connection.Thing.ThingName}*
    # Usually strictly enforces matching ThingName for some policies, but here we seem to have flexibility with "-external-system-"

    # Let's use the standard "external-system" prefix but with our unique suffix
    config._upload_client_id = (
        f"{config.app_name}-{config.stage}-external-system-{unique_suffix}"
    )

    mqtt_client = MqttClient(config)

    try:
        mqtt_client.connect()
    except Exception as e:
        logger.error(f"Failed to connect to MQTT broker: {e}")
        sys.exit(1)

    try:
        uploader = AdapterUploader(
            mqtt_client=mqtt_client,
            user_id=args.user_id,
            model_name=args.model_name,
            character_name=args.char_name,
            adapter_id=args.adapter_id,
            specifications=specifications,
        )

        # Override output_dir if provided
        if args.adapter_dir:
            uploader.output_dir = Path(args.adapter_dir)

        uploader.upload_adapters()

    except Exception as e:
        logger.error(f"Upload process failed: {e}")
        sys.exit(1)
    finally:
        mqtt_client.disconnect()
