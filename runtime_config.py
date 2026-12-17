"""Deployment settings shared by the server and its tools."""

import os


def get_secret(name: str) -> str:
    value = os.getenv(name)
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret(name) or ""
    except Exception:
        return ""
