# 🚀 Hosting & Cloud Deployment Guide — CardioGuard CDSS

This guide provides step-by-step instructions to host the **CardioGuard CDSS** on any cloud platform.

---

## 🎯 Recommended Free / Low-Cost Hosting Options

| Platform | Best For | Free Tier / Trial | Setup Time |
| :--- | :--- | :---: | :---: |
| **[Render](https://render.com/)** | Easiest zero-config deploy | ✅ Free Web Service | 3 minutes |
| **[Railway](https://railway.app/)** | Instant GitHub integration | ✅ $5 credit | 2 minutes |
| **[Fly.io](https://fly.io/)** | Global edge container deploy | ✅ Free allowance | 5 minutes |
| **[Google Cloud Run](https://cloud.google.com/run)** | Serverless container scale-to-zero | ✅ Free tier (2M req/mo)| 5 minutes |
| **[Docker / VPS](https://digitalocean.com)** | Complete dedicated control | Standard VM | 5 minutes |

---

## Option 1: Deploy to Render (Recommended — Easiest & Free)

Render automatically detects Python applications and uses the included `render.yaml` or `Procfile`.

### Steps:
1. Push your folder to a **GitHub** repository:
   ```bash
   git init
   git add .
   git commit -m "Initial commit of CardioGuard CDSS"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/cardioguard-cdss.git
   git push -u origin main
   ```
2. Log in to **[Render.com](https://render.com/)**.
3. Click **"New +"** $\rightarrow$ **"Web Service"**.
4. Connect your GitHub repository.
5. Set the following configuration (Render fills most automatically):
   - **Name**: `cardioguard-cdss`
   - **Environment**: `Python`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `python clinical_api_server.py`
   - **Plan**: `Free`
6. Click **"Create Web Service"**.
7. Once deployed, Render will provide a public URL like:
   `https://cardioguard-cdss.onrender.com`

---

## Option 2: Deploy to Railway

1. Go to **[Railway.app](https://railway.app/)**.
2. Click **"Start a New Project"** $\rightarrow$ **"Deploy from GitHub repo"**.
3. Select your repository.
4. Railway automatically detects `requirements.txt` and `Procfile` and binds to `$PORT`.
5. Under service settings, click **"Generate Domain"** to get your public URL (e.g. `https://cardioguard.up.railway.app`).

---

## Option 3: Deploy with Docker (Any Cloud / VPS / AWS / GCP)

The included `Dockerfile` packages the application into an optimized Linux container.

### Local or VPS Build & Run:
```bash
# 1. Build the image
docker build -t cardioguard-cdss .

# 2. Run the container on port 8080
docker run -d -p 8080:8080 --name cardio-app cardioguard-cdss

# 3. Access in browser
http://localhost:8080/
```

### Deploy to Google Cloud Run:
```bash
gcloud run deploy cardioguard \
  --source . \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

---

## Option 4: Deploy to Fly.io

1. Install the flyctl CLI (`winget install flyctl` or `curl -L https://fly.io/install.sh | sh`).
2. Run in the project folder:
   ```bash
   fly launch
   fly deploy
   ```

---

## 🛡️ Pre-Flight Verification Checklist

Before hosting, all required files have been verified:
- [x] `requirements.txt` present with complete dependencies.
- [x] `Dockerfile` and `.dockerignore` for container deployments.
- [x] `$PORT` environment variable binding enabled in `clinical_api_server.py`.
- [x] `ThreadedHTTPServer` enabled for concurrent multi-user web traffic.
- [x] `/health` endpoint enabled for cloud container probes.
- [x] Alternative WSGI Flask runner `app.py` for `gunicorn` deployments.
- [x] `Procfile` and `render.yaml` present.
