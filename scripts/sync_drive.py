#!/usr/bin/env python3
import argparse
import base64
import datetime
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any, List

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseUpload, MediaIoBaseDownload

SCOPES = [
    'https://www.googleapis.com/auth/drive',
    'https://www.googleapis.com/auth/documents'
]

SYNC_STATE_FILE = Path(".sync_state.json")
EXCLUDE_DIRS = {'.git', '.github', '.vscode', 'scripts', '.venv', 'visualizer_exports', 'visualizer_exports_test', 'visualizer_exports_test2', '__pycache__'}

def get_credentials() -> Credentials:
    raw = os.environ.get("GDRIVE_OAUTH_TOKEN_JSON")
    token_data = None
    token_file_path = None

    if raw:
        if os.path.isfile(raw):
            token_file_path = raw
            with open(raw, "r", encoding="utf-8") as f:
                token_data = json.load(f)
        else:
            try:
                token_data = json.loads(raw)
            except json.JSONDecodeError:
                try:
                    decoded = base64.b64decode(raw).decode('utf-8')
                    token_data = json.loads(decoded)
                except Exception as e:
                    raise ValueError(f"Failed to parse GDRIVE_OAUTH_TOKEN_JSON: {e}")
    elif Path("token.json").exists():
        token_file_path = "token.json"
        with open("token.json", "r", encoding="utf-8") as f:
            token_data = json.load(f)
    else:
        raise ValueError("Neither GDRIVE_OAUTH_TOKEN_JSON environment variable nor token.json file was found.")

    creds = Credentials.from_authorized_user_info(token_data, scopes=SCOPES)
    if not creds.valid:
        if creds.expired and creds.refresh_token:
            print("OAuth token expired, refreshing...")
            creds.refresh(Request())
            save_path = token_file_path if token_file_path else ("token.json" if Path("token.json").exists() else None)
            if save_path:
                with open(save_path, "w", encoding="utf-8") as f:
                    f.write(creds.to_json())
                print(f"Updated refreshed token in {save_path}")
        else:
            raise ValueError("Credentials are not valid and cannot be refreshed.")

    return creds

def load_sync_state() -> Dict[str, Any]:
    if SYNC_STATE_FILE.exists():
        with open(SYNC_STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"version": 1, "files": {}, "audio_files": {}}

def save_sync_state(state: Dict[str, Any]):
    state["last_sync"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(SYNC_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)

def sha256_text(text: str) -> str:
    # Normalize line endings to \n before hashing
    normalized = "\n".join(text.splitlines())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

def count_non_empty_lines(text: str) -> int:
    return sum(1 for line in text.splitlines() if line.strip())

def count_words(text: str) -> int:
    return len(text.split())

def get_repo_albums() -> List[Path]:
    root = Path(".")
    albums = []
    for p in root.iterdir():
        if p.is_dir() and p.name not in EXCLUDE_DIRS and not p.name.startswith("."):
            albums.append(p)
    return sorted(albums)

def build_tree(dir_path: Path, prefix: str = "") -> str:
    tree_str = ""
    items = sorted([p for p in dir_path.iterdir() if p.name not in EXCLUDE_DIRS and not p.name.startswith(".")], key=lambda x: (not x.is_dir(), x.name))
    for i, item in enumerate(items):
        connector = "└── " if i == len(items) - 1 else "├── "
        tree_str += f"{prefix}{connector}{item.name}\n"
        if item.is_dir():
            extension = "    " if i == len(items) - 1 else "│   "
            tree_str += build_tree(item, prefix + extension)
    return tree_str

def get_git_commits() -> str:
    try:
        res = subprocess.run(
            ["git", "log", "-n", "15", "--pretty=format:%h - %cd - %s (%an)", "--date=short"],
            capture_output=True, text=True, check=True
        )
        return res.stdout
    except Exception as e:
        return f"Error fetching git commits: {e}"

class DriveSync:
    def __init__(self, folder_id: str):
        self.folder_id = folder_id
        creds = get_credentials()
        self.drive_service = build('drive', 'v3', credentials=creds)
        self.docs_service = build('docs', 'v1', credentials=creds)
        self.state = load_sync_state()

    def get_drive_folder(self, name: str, parent_id: str) -> str:
        q = f"'{parent_id}' in parents and name = '{name}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
        res = self.drive_service.files().list(q=q, fields="files(id, name)").execute()
        files = res.get('files', [])
        if files:
            return files[0]['id']
        # Create folder
        metadata = {'name': name, 'mimeType': 'application/vnd.google-apps.folder', 'parents': [parent_id]}
        folder = self.drive_service.files().create(body=metadata, fields='id').execute()
        return folder['id']

    def update_pm_status(self):
        print("Updating Vagabond_PM_Status...")
        # Search for PM status doc
        q = f"name = 'Vagabond_PM_Status' and trashed = false and '{self.folder_id}' in parents"
        res = self.drive_service.files().list(q=q, fields="files(id)").execute()
        files = res.get('files', [])
        
        if not files:
            metadata = {'name': 'Vagabond_PM_Status', 'mimeType': 'application/vnd.google-apps.document', 'parents': [self.folder_id]}
            doc = self.drive_service.files().create(body=metadata, fields='id').execute()
            doc_id = doc['id']
        else:
            doc_id = files[0]['id']
            
        albums = get_repo_albums()
        summary = f"Vagabond PM Status\nLast Synced: {datetime.datetime.now(datetime.timezone.utc).isoformat()}\n\n"
        summary += "ALBUM SUMMARY:\n"
        
        for album in albums:
            txt_count = len(list(album.rglob("*.txt")))
            audio_count = len(list(album.rglob("*.mp3"))) + len(list(album.rglob("*.wav")))
            summary += f"- {album.name}: {txt_count} lyrics, {audio_count} audio files\n"
            
        summary += "\nCURRENT REPO TREE:\n"
        summary += build_tree(Path("."))
        
        summary += "\n\nLAST 15 GIT COMMITS:\n"
        summary += get_git_commits()
        
        # Update doc content
        try:
            document = self.docs_service.documents().get(documentId=doc_id).execute()
            content = document.get('body', {}).get('content', [])
            end_index = content[-1].get('endIndex', 1) if content else 1
            requests = []
            if end_index > 2:
                requests.append({
                    'deleteContentRange': {
                        'range': {'startIndex': 1, 'endIndex': end_index - 1}
                    }
                })
            if summary:
                requests.append({
                    'insertText': {
                        'location': {'index': 1},
                        'text': summary
                    }
                })
            if requests:
                self.docs_service.documents().batchUpdate(documentId=doc_id, body={'requests': requests}).execute()
        except Exception as e:
            print(f"Failed to update Vagabond_PM_Status: {e}")

    def list_files_in_folder(self, folder_id: str) -> List[Dict]:
        q = f"'{folder_id}' in parents and trashed = false"
        all_files: List[Dict] = []
        page_token = None
        while True:
            res = self.drive_service.files().list(
                q=q,
                pageSize=1000,
                pageToken=page_token,
                fields="nextPageToken, files(id, name, mimeType, modifiedTime, size, md5Checksum)"
            ).execute()
            all_files.extend(res.get('files', []))
            page_token = res.get('nextPageToken')
            if not page_token:
                break
        return all_files

    def download_doc_text(self, file_id: str) -> str:
        request = self.drive_service.files().export(fileId=file_id, mimeType='text/plain')
        content = request.execute()
        return content.decode('utf-8', errors='replace').lstrip('\ufeff')

    def write_doc_text(self, file_id: str, text: str):
        # Update using Docs API to preserve formatting (though replacing all)
        document = self.docs_service.documents().get(documentId=file_id).execute()
        content = document.get('body', {}).get('content', [])
        end_index = content[-1].get('endIndex', 1) if content else 1
        requests = []
        if end_index > 2:
            requests.append({'deleteContentRange': {'range': {'startIndex': 1, 'endIndex': end_index - 1}}})
        if text:
            requests.append({'insertText': {'location': {'index': 1}, 'text': text}})
        if requests:
            self.docs_service.documents().batchUpdate(documentId=file_id, body={'requests': requests}).execute()

    def sync_push(self):
        print("Starting Mode A (Push)")
        albums = get_repo_albums()
        for album in albums:
            txt_files = [f for f in album.rglob("*.txt") if not f.name.startswith("._") and not f.name.endswith("_conflict.txt") and f.name != "_Album Order.txt" and f.name != "Section_1_Review.txt"]
            # Also include special txt files if they exist directly
            special_files = [f for f in album.rglob("*.txt") if f.name in ("_Album Order.txt", "Section_1_Review.txt")]
            txt_files.extend(special_files)
            
            if not txt_files:
                continue
                
            drive_album_id = self.get_drive_folder(album.name, self.folder_id)
            drive_files = self.list_files_in_folder(drive_album_id)
            
            for local_file in txt_files:
                rel_path = local_file.as_posix()
                with open(local_file, "r", encoding="utf-8") as f:
                    local_text = f.read()
                    
                local_hash = sha256_text(local_text)
                local_lines = count_non_empty_lines(local_text)
                local_words = count_words(local_text)
                
                # Match in drive
                doc_file = next((f for f in drive_files if f['name'] in (local_file.stem, local_file.name) and f['mimeType'] == 'application/vnd.google-apps.document'), None)
                
                prev_state = self.state["files"].get(rel_path)
                
                if not doc_file:
                    print(f"Creating new Google Doc for {rel_path}")
                    metadata = {'name': local_file.stem, 'mimeType': 'application/vnd.google-apps.document', 'parents': [drive_album_id]}
                    media = MediaIoBaseUpload(io.BytesIO(local_text.encode('utf-8')), mimetype='text/plain', resumable=True)
                    created = self.drive_service.files().create(body=metadata, media_body=media, fields='id, modifiedTime').execute()
                    self.state["files"][rel_path] = {
                        "drive_file_id": created['id'],
                        "drive_modified_time": created.get('modifiedTime', ''),
                        "drive_hash": local_hash,
                        "drive_non_empty_lines": local_lines,
                        "drive_words": local_words,
                        "local_hash": local_hash,
                        "local_non_empty_lines": local_lines,
                        "local_words": local_words
                    }
                    continue
                
                drive_text = self.download_doc_text(doc_file['id'])
                drive_hash = sha256_text(drive_text)
                drive_lines = count_non_empty_lines(drive_text)
                drive_words = count_words(drive_text)
                
                if prev_state:
                    github_changed = (local_hash != prev_state.get("local_hash"))
                    drive_changed = (drive_hash != prev_state.get("drive_hash"))
                else:
                    github_changed = (local_hash != drive_hash)
                    drive_changed = (local_hash != drive_hash)
                    
                if not github_changed and not drive_changed:
                    # Sync state update
                    self.state["files"][rel_path] = {
                        "drive_file_id": doc_file['id'],
                        "drive_modified_time": doc_file.get('modifiedTime', ''),
                        "drive_hash": drive_hash,
                        "drive_non_empty_lines": drive_lines,
                        "drive_words": drive_words,
                        "local_hash": local_hash,
                        "local_non_empty_lines": local_lines,
                        "local_words": local_words
                    }
                    continue
                    
                if local_hash != drive_hash:
                    if local_words > drive_words:
                        print(f"Updating Drive doc for {rel_path}: GitHub ({local_words} words) > Drive ({drive_words} words). GitHub wins.")
                        if github_changed and drive_changed:
                            conflict_path = local_file.with_name(f"{local_file.stem}_conflict.txt")
                            with open(conflict_path, "w", encoding="utf-8") as f:
                                f.write(drive_text)
                        self.write_doc_text(doc_file['id'], local_text)
                        updated_file = self.drive_service.files().get(fileId=doc_file['id'], fields='modifiedTime').execute()
                        self.state["files"][rel_path] = {
                            "drive_file_id": doc_file['id'],
                            "drive_modified_time": updated_file.get('modifiedTime', ''),
                            "drive_hash": local_hash,
                            "drive_non_empty_lines": local_lines,
                            "drive_words": local_words,
                            "local_hash": local_hash,
                            "local_non_empty_lines": local_lines,
                            "local_words": local_words
                        }
                    elif drive_words > local_words:
                        print(f"Skipping push overwrite for {rel_path}: Drive ({drive_words} words) > GitHub ({local_words} words). Drive wins.")
                        if github_changed and drive_changed:
                            conflict_path = local_file.with_name(f"{local_file.stem}_conflict.txt")
                            with open(conflict_path, "w", encoding="utf-8") as f:
                                f.write(local_text)
                        with open(local_file, "w", encoding="utf-8") as f:
                            f.write(drive_text)
                        self.state["files"][rel_path] = {
                            "drive_file_id": doc_file['id'],
                            "drive_modified_time": doc_file.get('modifiedTime', ''),
                            "drive_hash": drive_hash,
                            "drive_non_empty_lines": drive_lines,
                            "drive_words": drive_words,
                            "local_hash": drive_hash,
                            "local_non_empty_lines": drive_lines,
                            "local_words": drive_words
                        }
                    else:
                        # Equal word count: update Drive only if GitHub alone changed; preserve local on dual conflict
                        if github_changed and not drive_changed:
                            print(f"Updating Drive doc for {rel_path} (equal word count: {local_words}; only GitHub changed)")
                            self.write_doc_text(doc_file['id'], local_text)
                            updated_file = self.drive_service.files().get(fileId=doc_file['id'], fields='modifiedTime').execute()
                            self.state["files"][rel_path] = {
                                "drive_file_id": doc_file['id'],
                                "drive_modified_time": updated_file.get('modifiedTime', ''),
                                "drive_hash": local_hash,
                                "drive_non_empty_lines": local_lines,
                                "drive_words": local_words,
                                "local_hash": local_hash,
                                "local_non_empty_lines": local_lines,
                                "local_words": local_words
                            }
                        else:
                            print(f"Conflict on {rel_path} (equal word count: {local_words}): preserving GitHub and saving Drive to _conflict.txt.")
                            conflict_path = local_file.with_name(f"{local_file.stem}_conflict.txt")
                            with open(conflict_path, "w", encoding="utf-8") as f:
                                f.write(drive_text)
        
        self.upload_initial_recordings(albums)
        self.update_pm_status()
        save_sync_state(self.state)
        print("Push complete.")

    def upload_initial_recordings(self, albums: List[Path]):
        print("Scanning Initial_Recordings for WAV uploads...")
        drive_in_progress_id = None
        in_progress_names = None

        for album in albums:
            initial_dir = album / "Initial_Recordings"
            if not initial_dir.is_dir():
                continue

            wav_files = sorted(
                p for p in initial_dir.iterdir()
                if p.is_file() and p.suffix.lower() == ".wav" and not p.name.startswith("._")
            )
            if not wav_files:
                continue

            drive_album_id = self.get_drive_folder(album.name, self.folder_id)
            drive_initial_id = self.get_drive_folder("Initial_Recordings", drive_album_id)
            existing_names = {f['name'] for f in self.list_files_in_folder(drive_initial_id)}

            for wav_file in wav_files:
                if wav_file.name in existing_names:
                    print(f"Skipping existing WAV in Drive: {album.name}/Initial_Recordings/{wav_file.name}")
                    continue

                print(f"Uploading WAV as binary audio/wav: {album.name}/Initial_Recordings/{wav_file.name}")
                metadata = {
                    'name': wav_file.name,
                    'parents': [drive_initial_id]
                }
                media = MediaFileUpload(str(wav_file), mimetype='audio/wav', resumable=True)
                created = self.drive_service.files().create(
                    body=metadata,
                    media_body=media,
                    fields='id, name, modifiedTime, size, md5Checksum'
                ).execute()
                existing_names.add(wav_file.name)

                rel_path = wav_file.as_posix()
                self.state.setdefault("audio_files", {})[rel_path] = {
                    "drive_file_id": created['id'],
                    "drive_modified_time": created.get('modifiedTime', ''),
                    "size": created.get('size', wav_file.stat().st_size),
                    "md5": created.get('md5Checksum', ''),
                    "last_synced_at": datetime.datetime.now(datetime.timezone.utc).isoformat()
                }

                # Mirror newly uploaded WAV to Albums/_In_Progress for Pixel DriveSync
                if drive_in_progress_id is None:
                    drive_in_progress_id = self.get_drive_folder("_In_Progress", self.folder_id)
                    in_progress_names = {f['name'] for f in self.list_files_in_folder(drive_in_progress_id)}

                if wav_file.name in in_progress_names:
                    print(f"Skipping existing WAV in Albums/_In_Progress: {wav_file.name}")
                else:
                    print(f"Mirroring WAV to Albums/_In_Progress: {wav_file.name}")
                    self.drive_service.files().copy(
                        fileId=created['id'],
                        body={'name': wav_file.name, 'parents': [drive_in_progress_id]},
                        fields='id, name'
                    ).execute()
                    in_progress_names.add(wav_file.name)

    def sync_pull(self):
        print("Starting Mode B (Pull)")
        
        # Pull updated text files and audio files
        albums = get_repo_albums()
        drive_albums = self.list_files_in_folder(self.folder_id)
        
        for album in albums:
            drive_album = next((f for f in drive_albums if f['name'] == album.name and f['mimeType'] == 'application/vnd.google-apps.folder'), None)
            if not drive_album:
                continue
                
            def process_folder(folder_id: str, local_dir: Path):
                files = self.list_files_in_folder(folder_id)
                for f in files:
                    if f['mimeType'] == 'application/vnd.google-apps.folder':
                        sub_dir = local_dir / f['name']
                        sub_dir.mkdir(exist_ok=True)
                        process_folder(f['id'], sub_dir)
                    elif f['mimeType'] == 'application/vnd.google-apps.document':
                        # Google doc
                        local_file = local_dir / (f['name'] if f['name'].endswith('.txt') else f"{f['name']}.txt")
                        rel_path = local_file.as_posix()
                        
                        drive_text = self.download_doc_text(f['id'])
                        drive_hash = sha256_text(drive_text)
                        drive_lines = count_non_empty_lines(drive_text)
                        drive_words = count_words(drive_text)
                        
                        local_text = ""
                        if local_file.exists():
                            with open(local_file, "r", encoding="utf-8") as lf:
                                local_text = lf.read()
                        
                        local_hash = sha256_text(local_text) if local_text else ""
                        local_lines = count_non_empty_lines(local_text) if local_text else 0
                        local_words = count_words(local_text) if local_text else 0
                        
                        prev_state = self.state["files"].get(rel_path)
                        if not prev_state or (drive_hash != prev_state.get("drive_hash")):
                            if local_hash == drive_hash:
                                pass # In sync
                            elif local_file.exists() and local_words > drive_words:
                                print(f"Pull skipped for {rel_path}: GitHub ({local_words} words) > Drive ({drive_words} words). GitHub wins.")
                                if prev_state and local_hash != prev_state.get("local_hash"):
                                    conflict_path = local_file.with_name(f"{local_file.stem}_conflict.txt")
                                    with open(conflict_path, "w", encoding="utf-8") as lf:
                                        lf.write(drive_text)
                            elif not prev_state or local_hash == prev_state.get("local_hash") or drive_words > local_words:
                                if prev_state and local_hash != prev_state.get("local_hash") and local_text:
                                    print(f"Pull conflict {rel_path}: Drive ({drive_words} words) > GitHub ({local_words} words). Saving GitHub version to _conflict.")
                                    conflict_path = local_file.with_name(f"{local_file.stem}_conflict.txt")
                                    with open(conflict_path, "w", encoding="utf-8") as lf:
                                        lf.write(local_text)
                                else:
                                    print(f"Pulling updated doc: {rel_path} (Drive: {drive_words} words, GitHub: {local_words} words)")
                                with open(local_file, "w", encoding="utf-8") as lf:
                                    lf.write(drive_text)
                                self.state["files"][rel_path] = {
                                    "drive_file_id": f['id'],
                                    "drive_modified_time": f.get('modifiedTime', ''),
                                    "drive_hash": drive_hash,
                                    "drive_non_empty_lines": drive_lines,
                                    "drive_words": drive_words,
                                    "local_hash": drive_hash,
                                    "local_non_empty_lines": drive_lines,
                                    "local_words": drive_words
                                }
                            else:
                                # Equal word count and both changed: preserve GitHub and save Drive version to _conflict.txt
                                print(f"Pull conflict {rel_path} (equal word count: {local_words}): preserving GitHub and saving Drive version to _conflict.")
                                conflict_path = local_file.with_name(f"{local_file.stem}_conflict.txt")
                                with open(conflict_path, "w", encoding="utf-8") as lf:
                                    lf.write(drive_text)
                                    
                    elif f['name'].endswith('.mp3') or f['name'].endswith('.wav'):
                        # Audio file
                        local_file = local_dir / f['name']
                        rel_path = local_file.as_posix()
                        
                        # Check if new
                        is_new = False
                        if not local_file.exists():
                            is_new = True
                        else:
                            # if local file is very small (<1000 bytes) it might be an LFS pointer, download anyway if not in sync state
                            state_audio = self.state["audio_files"].get(rel_path)
                            if not state_audio or state_audio.get("md5") != f.get('md5Checksum'):
                                is_new = True
                                
                        if is_new:
                            print(f"Downloading new audio file: {rel_path} ({f.get('size', 0)} bytes)")
                            request = self.drive_service.files().get_media(fileId=f['id'])
                            fh = io.FileIO(local_file, 'wb')
                            downloader = MediaIoBaseDownload(fh, request)
                            done = False
                            while not done:
                                status, done = downloader.next_chunk()
                            
                            self.state["audio_files"][rel_path] = {
                                "drive_file_id": f['id'],
                                "drive_modified_time": f.get('modifiedTime', ''),
                                "size": f.get('size', 0),
                                "md5": f.get('md5Checksum', ''),
                                "last_synced_at": datetime.datetime.now(datetime.timezone.utc).isoformat()
                            }
                            
            process_folder(drive_album['id'], album)

        self.update_pm_status()
        save_sync_state(self.state)
        print("Pull complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Google Drive Sync for Music Workspace")
    parser.add_argument("--direction", choices=["push", "pull"], required=True, help="Direction of sync")
    args = parser.parse_args()
    
    folder_id = os.environ.get("GDRIVE_ALBUMS_FOLDER_ID")
    if not folder_id:
        print("Error: GDRIVE_ALBUMS_FOLDER_ID is not set.")
        sys.exit(1)
        
    syncer = DriveSync(folder_id)
    if args.direction == "push":
        syncer.sync_push()
    else:
        syncer.sync_pull()
