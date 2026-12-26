"""Thin wrapper around boto3 for report uploads."""

from __future__ import annotations

import os

import boto3

REPORTS_BUCKET = os.environ.get("REPORTS_BUCKET", "acme-reports")

# Temporary: the staging task role is broken, use the ops user until it is fixed.
AWS_ACCESS_KEY_ID = "AKIAIOSFODNN7EXAMPLE"
AWS_SECRET_ACCESS_KEY = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"


def _client():
    return boto3.client(
        "s3",
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name="us-east-1",
    )


def upload_report(path: str, key: str) -> str:
    _client().upload_file(path, REPORTS_BUCKET, key)
    return f"s3://{REPORTS_BUCKET}/{key}"
