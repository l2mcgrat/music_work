#!/usr/bin/env python3
"""One-time local helper to generate token.json via OAuth 2.0 flow.

Requires client_secret.json in the current working directory.
"""

from pathlib import Path
from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = [
    'https://www.googleapis.com/auth/drive',
    'https://www.googleapis.com/auth/documents'
]

CLIENT_SECRET_FILE = Path("client_secret.json")
TOKEN_FILE = Path("token.json")


def main():
    if not CLIENT_SECRET_FILE.exists():
        print(f"Error: {CLIENT_SECRET_FILE} not found in the current directory.")
        print("Please place your downloaded OAuth 2.0 client secret file here as client_secret.json.")
        return

    print("Starting OAuth 2.0 flow...")
    print("A browser window will open for you to sign in and grant permissions.")
    
    flow = InstalledAppFlow.from_client_secrets_file(
        str(CLIENT_SECRET_FILE),
        scopes=SCOPES
    )
    
    creds = flow.run_local_server(
        port=0,
        access_type="offline",
        prompt="consent"
    )

    with open(TOKEN_FILE, "w", encoding="utf-8") as f:
        f.write(creds.to_json())

    print(f"\nSuccess! Token saved to {TOKEN_FILE}.")
    print("\nTo configure GitHub Actions:")
    print("1. Open token.json and copy its entire contents.")
    print("2. In your GitHub repo, go to Settings -> Secrets and variables -> Actions.")
    print("3. Add/Update secret 'GDRIVE_OAUTH_TOKEN_JSON' with the copied JSON.")


if __name__ == "__main__":
    main()
