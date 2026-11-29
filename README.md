# VeriNews24 — Fake News Detection & Live Fact-Check Platform

**VeriNews24** is a B.Tech CSE NLP & Machine Learning web application built with **Python, Flask, scikit-learn, and live news feeds**. It analyzes news headlines, claims, or article URLs to predict whether a claim resembles fake or real news, checks live news coverage, estimates **how much of the news is correct (`0%–100%`)**, and displays **verified facts**.

---

## Preview

![VeriNews24 Desktop Preview](assets/home-preview.jpg)

### Full Page Overview

![VeriNews24 Full Page Screenshot](assets/screenshot.png)

---

## Project Credits

- **Project Mentor:** Ms. Nidhi Sharma *(Assistant Professor, Manav Rachna International Institute of Research and Studies)*
- **Developer:** SUNDARAM PANDEY (`1/23/SET/BCS/290`, `7CS E2`, *Manav Rachna International Institute of Research and Studies*)
- **Contributor 01:** SATYAM MISHRA (`1/23/SET/BCS/285`, `7CS E2`, *Manav Rachna International Institute of Research and Studies*)
- **Contributor 02:** KARTIK SHARMA (`1/23/SET/BCS/279`, `7CS E2`, *Manav Rachna International Institute of Research and Studies*)

---

## Key Features

- **Truthfulness Percentage & Verified Facts:** Shows a `0%–100%` correctness meter, verdict badge (`REAL`, `PARTIALLY TRUE`, `FAKE`, `UNVERIFIED`), and a concise verified facts summary.
- **NLP / ML Prediction:** Uses a **TF-IDF Vectorizer** (`max_features=5000`) and **Logistic Regression** (`C=100.0`) classifier to predict `REAL NEWS` or `FAKE NEWS` with model confidence.
- **Continuous Self-Learning:** Automatically appends verified claims, factual summaries, and live news headlines to `dataset.csv` and retrains `model.pkl` and `vectorizer.pkl` in real time. Also includes **Teach: REAL** and **Teach: FAKE** buttons for manual corrections.
- **Live News Coverage & Category Tabs:** Fetches real-time headlines via **Google News India RSS** and **NewsAPI** with category filtering (**Top**, **Business**, **Tech**, **Science**, **Sports**) via `/api/news`.
- **URL Verification & Productivity Tools:**
  - Paste a public `http://` or `https://` news URL to extract and verify its headline/summary.
  - **Voice Input** using the browser Web Speech API (`SpeechRecognition`).
  - **Copy Result** button for formatted fact-check sharing.
  - **Recently Checked** history strip (`localStorage`).
- **Animated Platen Newsroom UI:** Single-page smooth-scroll layout (`Home`, `Fact-Checker`, `About the Product`), **System / Light / Dark** theme modes, live **analog + digital clock and date**, and custom SVG logo & favicon.

---

## Tech Stack

- **Backend:** Python, Flask
- **NLP / ML:** scikit-learn (`TfidfVectorizer`, `LogisticRegression`), Pandas
- **Live News & Verification:** NewsAPI, Google News RSS (XML), OpenRouter Free Tier (`openrouter/free` & active `:free` models) with live-news fallback
- **Frontend:** HTML5 (Jinja2), CSS3 (Platen theme & animations), Vanilla JavaScript

---

## Project Structure

```text
fake-news-detector/
├── app.py                  # Flask server, live news fetchers, OpenRouter verifier, continuous learning
├── train.py                # Reusable TF-IDF + Logistic Regression training script
├── dataset.csv             # Labeled news dataset (text, label)
├── model.pkl               # Trained Logistic Regression model
├── vectorizer.pkl          # Trained TF-IDF Vectorizer
├── requirements.txt        # Python dependencies (including gunicorn)
├── Procfile                # Production Gunicorn process definition
├── render.yaml             # One-click free Render blueprint
├── netlify.toml            # Netlify reverse-proxy config to Render backend
├── public/
│   └── index.html          # Netlify publish placeholder
├── .env.example            # Environment variable template
├── .gitignore              # Keeps .env and cache files out of Git
├── assets/
│   ├── home-preview.jpg    # Desktop preview screenshot
│   └── screenshot.png      # Full-page VeriNews24 preview screenshot
├── templates/
│   └── index.html          # Single-page VeriNews24 web UI
└── static/
    ├── style.css           # Platen theme (Light/Dark/System) & animations
    ├── favicon.svg         # Browser tab favicon
    └── logo.svg            # VeriNews24 masthead emblem
```

---

## Setup & Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Create a `.env` file based on `.env.example`:
   ```env
   NEWS_API_KEY=your_newsapi_key_here
   OPENROUTER_API_KEY=your_openrouter_api_key_here
   OPENROUTER_MODEL=
   ```

3. **Train the model (optional if `model.pkl` and `vectorizer.pkl` are already present):**
   ```bash
   python train.py
   ```

4. **Run the Flask application:**
   ```bash
   python app.py
   ```

5. **Open in browser:**
   Visit `http://127.0.0.1:5000`.

---

## Free Cloud Hosting & Custom Domain (`dnshe.com`)

You can host **VeriNews24** completely free using **Render** (Free Web Service + free automatic SSL/HTTPS):

1. Create a free account at [render.com](https://render.com/) and click **New → Web Service** (or **New → Blueprint** using `render.yaml`).
2. Connect the GitHub repo `pandey-sundaram/fake-news-detection`.
3. Select the **Free** instance plan (`$0/month`):
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 60`
4. Under **Environment**, add:
   - `NEWS_API_KEY`
   - `OPENROUTER_API_KEY`
5. Once deployed, go to **Settings → Custom Domains → Add Custom Domain**, enter your `dnshe.com` domain, and add the `CNAME` / `A` DNS records shown by Render inside your **dnshe.com** DNS panel. Render automatically issues a free SSL certificate once DNS propagates.

### Option B: Route Through Netlify + `dnshe.com` (Free)

Because Netlify does not run persistent Python/scikit-learn servers, keep the Python backend on **Render (Free)** and proxy through **Netlify (Free)**:

1. Deploy the backend on Render first (steps above) and copy your `https://<your-app>.onrender.com` URL.
2. If your Render URL differs from `https://verinews24.onrender.com`, update it inside `netlify.toml`.
3. Sign in at [app.netlify.com](https://app.netlify.com/) → **Add new site → Import an existing project** → select `pandey-sundaram/fake-news-detection`.
4. Netlify automatically reads `netlify.toml` (`publish = "public"` and `200` proxy rule).
5. Go to **Domain management → Add a domain**, enter your `dnshe.com` domain, and point your `dnshe.com` DNS records (`CNAME` / `A`) to Netlify.

---

## Academic Scope & Limitation

The local Machine Learning classifier predicts whether a submitted text resembles fake or real news patterns in its training dataset, while the live verification step cross-checks available news articles and AI responses. No automated system guarantees absolute truth for arbitrary breaking claims; always verify critical information with primary official sources.
