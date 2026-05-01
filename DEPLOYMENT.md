# DriveRAG — Full Deployment Guide

---

## Part 1: Run Locally (Finish This First)

Before deploying anywhere, get it working locally. Everything else depends on this.

---

### Step 1 — Verify your credentials.json is in the right place

```bash
ls /Users/udaykumarchoudhary/Desktop/DriveRAG/credentials.json
```

If it's missing, download it from Google Cloud Console:
1. Go to [console.cloud.google.com](https://console.cloud.google.com)
2. Select your project
3. APIs & Services > Credentials
4. Find your OAuth 2.0 Client ID > click the download icon
5. Save the file as `credentials.json` in the DriveRAG folder

---

### Step 2 — Verify your .env file

Open `.env` and confirm these values are set:

```env
GOOGLE_CREDENTIALS_PATH=credentials.json
GOOGLE_TOKEN_PATH=token.json
GDRIVE_FOLDER_ID=18LT27ZANAQRJQeGvsh6acVQL951lzCLz
GROQ_API_KEY=gsk_your_key_here
GROQ_MODEL=llama-3.3-70b-versatile
TOP_K=5
CACHE_TTL=3600
TRANSFORMERS_VERBOSITY=error
```

---

### Step 3 — Delete any stale token.json

```bash
rm -f /Users/udaykumarchoudhary/Desktop/DriveRAG/token.json
```

This forces a clean OAuth flow with the correct `drive.readonly` scope.

---

### Step 4 — Run Streamlit

```bash
cd /Users/udaykumarchoudhary/Desktop/DriveRAG
source venv/bin/activate
TRANSFORMERS_VERBOSITY=error streamlit run streamlit_app.py
```

Open http://localhost:8501

---

### Step 5 — First sync (OAuth consent)

1. Enter your Groq API Key and Folder ID in the sidebar (if not pre-filled from .env)
2. Click **Sync Drive Now**
3. A browser window opens automatically — sign in with your Google account
4. Click **Allow** on the permissions screen
5. The browser closes, and sync proceeds automatically
6. `token.json` is saved — you won't need to do this again

> If you get "Access blocked: DriveRAG has not completed Google verification":
> Go to Google Cloud Console > APIs & Services > OAuth consent screen > Test users
> Add your Gmail address, then retry.

---

## Part 2: Deploy to Streamlit Community Cloud (Free)

Streamlit Cloud is the easiest cloud deployment for this app.

> **Important:** Google OAuth requires a browser for the first login.
> On Streamlit Cloud you cannot open a browser, so you must pre-generate
> `token.json` locally and store it as a secret.

---

### Step 1 — Generate token.json locally (required before cloud deploy)

Run the app locally and complete the OAuth flow (Part 1 above).
After a successful sync, verify the token exists:

```bash
ls -la /Users/udaykumarchoudhary/Desktop/DriveRAG/token.json
```

Keep the contents of this file — you'll need it in Step 5.

---

### Step 2 — Create a GitHub repository

```bash
cd /Users/udaykumarchoudhary/Desktop/DriveRAG

# Initialize git
git init
git add .
git commit -m "Initial DriveRAG deployment"

# Create repo on GitHub (visit github.com/new), then:
git remote add origin https://github.com/YOUR_USERNAME/DriveRAG.git
git branch -M main
git push -u origin main
```

**Critical — your .gitignore must exclude secrets:**

```gitignore
.env
credentials.json
token.json
store/
venv/
__pycache__/
*.pyc
.DS_Store
```

Verify none of your secrets were pushed:
```bash
git log --oneline
```

---

### Step 3 — Deploy on Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click **New app**
4. Fill in:
   - **Repository:** `YOUR_USERNAME/DriveRAG`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
5. Click **Advanced settings**

---

### Step 4 — Add environment variables as Secrets

In Advanced settings, paste into the **Secrets** box (TOML format):

```toml
GROQ_API_KEY = "gsk_your_actual_key_here"
GROQ_MODEL = "llama-3.3-70b-versatile"
GDRIVE_FOLDER_ID = "18LT27ZANAQRJQeGvsh6acVQL951lzCLz"
GOOGLE_CREDENTIALS_PATH = "credentials.json"
GOOGLE_TOKEN_PATH = "token.json"
TOP_K = "5"
CACHE_TTL = "3600"
TRANSFORMERS_VERBOSITY = "error"
```

---

### Step 5 — Store credentials.json and token.json as secrets

Since you cannot upload files directly to Streamlit Cloud, store them as secrets
and write them to disk at startup using a startup helper.

**In Streamlit secrets, add:**

```toml
[google]
credentials_json = """
PASTE THE ENTIRE CONTENTS OF credentials.json HERE
"""

token_json = """
PASTE THE ENTIRE CONTENTS OF token.json HERE
"""
```

**Add a startup block at the top of streamlit_app.py** (after `load_dotenv`):

```python
# Write Google credentials from Streamlit secrets (cloud deployment only)
import json as _json
if hasattr(st, "secrets") and "google" in st.secrets:
    _creds_path = ROOT / "credentials.json"
    _token_path = ROOT / "token.json"
    if not _creds_path.exists() and st.secrets.google.get("credentials_json"):
        _creds_path.write_text(st.secrets.google.credentials_json)
    if not _token_path.exists() and st.secrets.google.get("token_json"):
        _token_path.write_text(st.secrets.google.token_json)
```

---

### Step 6 — Deploy

Click **Deploy** on Streamlit Cloud. The build will:
1. Install all packages from `requirements.txt` (~2-3 minutes)
2. Start the Streamlit server
3. Load credentials from secrets on first run

Your app will be live at: `https://YOUR_USERNAME-driverag-streamlit-app-XXXX.streamlit.app`

---

### Step 7 — Re-sync after deployment

The FAISS index (`store/drive.index`) is NOT deployed — it only lives locally.

On Streamlit Cloud, the index is rebuilt each time the app cold-starts.
To fix this properly, either:

**Option A (simple):** Click Sync Drive Now in the live app — it will re-index from Drive.

**Option B (persistent):** Use a cloud storage backend for the index (e.g. Google Cloud Storage or Supabase). This is an advanced enhancement.

---

## Part 3: Deploy to Render (Native Python Web Service)

Use this if you want to deploy on Render.com instead of Streamlit Cloud or Docker.

---

### Step 1 — Create `render.yaml` (Optional but recommended)

You can deploy directly via the Render Dashboard, or by committing a `render.yaml` file to your repository:

```yaml
services:
  - type: web
    name: driverag
    env: python
    buildCommand: "pip install -r requirements.txt"
    startCommand: "streamlit run streamlit_app.py --server.port $PORT"
    envVars:
      - key: PYTHON_VERSION
        value: 3.11.0
      - key: GROQ_API_KEY
        sync: false
      - key: GDRIVE_FOLDER_ID
        sync: false
```

### Step 2 — Create the Web Service on Render

1. Go to [dashboard.render.com](https://dashboard.render.com)
2. Click **New +** > **Web Service**
3. Connect your GitHub repository (`YOUR_USERNAME/DriveRAG`)
4. Configure the service:
   - **Environment:** Python
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run streamlit_app.py --server.port $PORT`

---

### Step 3 — Add Environment Variables

In the Render Dashboard for your service, go to **Environment** and add the following variables:

```text
GROQ_API_KEY = gsk_your_actual_key_here
GROQ_MODEL = llama-3.3-70b-versatile
GDRIVE_FOLDER_ID = 18LT27ZANAQRJQeGvsh6acVQL951lzCLz
TOP_K = 5
CACHE_TTL = 3600
TRANSFORMERS_VERBOSITY = error
```

---

### Step 4 — Handle credentials.json and token.json on Render

Just like Streamlit Cloud, Render Native Python doesn't let you upload files easily after deployment.
You have two options:

**Option A (Using Environment Variables):**
1. Open `credentials.json` and compress it to a single line. Add it as an environment variable `GOOGLE_CREDENTIALS_JSON`.
2. Do the same for `token.json` as `GOOGLE_TOKEN_JSON`.
3. The existing Streamlit startup script will automatically create the files if you update it to read from `os.environ` instead of `st.secrets` (since Render uses standard environment variables, not `st.secrets`).

**Option B (Render Secret Files):**
Render has a "Secret Files" feature.
1. Go to your Render Web Service > **Environment** > **Secret Files**.
2. Add a new file named `credentials.json` and paste your credentials content.
3. Add another file named `token.json` and paste your token content.
4. Render will automatically mount these files in your app directory.

**Option B** is the easiest and most secure for Render.

---

### Step 5 — Deploy and Add Persistent Disk (Optional)

Render will automatically build and start your application.

If you are on a paid Render plan, you can add a **Disk** to persist the FAISS index:
1. Go to **Disks** in your Web Service settings.
2. Create a disk named `store` and set the Mount Path to `/opt/render/project/src/store`.
3. This ensures you don't have to re-sync your entire Google Drive folder on every deployment.

Your app will be live at: `https://driverag-xxxx.onrender.com`

---

## Common Errors and Fixes

| Error | Cause | Fix |
|---|---|---|
| `invalid_scope: Bad Request` | Stale token.json with wrong scopes | Delete token.json, re-sync |
| `Your default credentials were not found` | credentials.json path wrong or missing | Verify GOOGLE_CREDENTIALS_PATH in .env |
| `Access blocked: DriveRAG has not completed verification` | Gmail not in OAuth test users | Add email at: Cloud Console > OAuth consent screen > Test users |
| `0 documents found` | Folder has no Google Docs or PDFs | Click Force Re-Index; check folder contents |
| `ModuleNotFoundError: torchvision` | Harmless watcher noise from transformers | Set TRANSFORMERS_VERBOSITY=error |
| `Groq RateLimitError` | Too many requests to free tier | Wait 30s or switch to llama3-8b-8192 |
| Index empty after cloud deploy | store/ is not persisted on Streamlit Cloud | Click Sync Drive Now in the live app |

---

## Quick Reference — Local Commands

```bash
# Activate environment
source venv/bin/activate

# Run app
TRANSFORMERS_VERBOSITY=error streamlit run streamlit_app.py

# Force fresh OAuth (if auth errors)
rm -f token.json

# Clear index (force full re-index next sync)
echo '{}' > store/sync_state.json

# Check what's in the index
python3 -c "
import sqlite3
conn = sqlite3.connect('store/metadata.db')
rows = conn.execute('SELECT file_name, COUNT(*) FROM chunks GROUP BY file_name').fetchall()
for name, count in rows:
    print(f'{count:4d} chunks  {name}')
"

# Check index size
python3 -c "
import faiss
idx = faiss.read_index('store/drive.index')
print(f'{idx.ntotal} vectors in FAISS index')
"
```
