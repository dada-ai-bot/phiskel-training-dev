#!/usr/bin/env python3
"""
Download extraction JSONL files from S3 for training
"""

import argparse
import boto3
import json
import os
import sys
from pathlib import Path


def download_from_s3(
    job_id: str,
    bucket: str,
    prefix: str,
    output_dir: str
):
    """Download all JSONL files from S3 extraction job"""
    
    s3_client = boto3.client('s3')
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    s3_prefix = f"{prefix}/{job_id}"
    
    print(f"Listing objects in s3://{bucket}/{s3_prefix}/...")
    
    try:
        # List all objects in the prefix
        response = s3_client.list_objects_v2(
            Bucket=bucket,
            Prefix=s3_prefix
        )
        
        if 'Contents' not in response:
            print(f"ERROR: No objects found in s3://{bucket}/{s3_prefix}/")
            return False
        
        objects = response['Contents']
        print(f"Found {len(objects)} object(s)")
        
        # Download each JSONL file
        downloaded_count = 0
        for obj in objects:
            key = obj['Key']
            
            # Skip metadata and non-jsonl files
            if not key.endswith('.jsonl'):
                continue
            
            filename = os.path.basename(key)
            local_path = output_path / filename
            
            print(f"Downloading {filename}...")
            
            s3_client.download_file(
                bucket,
                key,
                str(local_path)
            )
            
            downloaded_count += 1
            print(f"  ✓ Downloaded: {filename}")
        
        if downloaded_count == 0:
            print(f"WARNING: No JSONL files found in s3://{bucket}/{s3_prefix}/")
            return False
        
        print(f"\n✓ Successfully downloaded {downloaded_count} file(s) to {output_dir}")
        return True
        
    except Exception as e:
        print(f"ERROR: Failed to download from S3: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Download extraction JSONL files from S3')
    parser.add_argument('--job-id', required=True, help='Extraction job identifier')
    parser.add_argument('--bucket', required=True, help='S3 bucket name')
    parser.add_argument('--prefix', required=True, help='S3 prefix/folder')
    parser.add_argument('--output-dir', required=True, help='Local directory to save files')
    
    args = parser.parse_args()
    
    success = download_from_s3(
        job_id=args.job_id,
        bucket=args.bucket,
        prefix=args.prefix,
        output_dir=args.output_dir
    )
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
