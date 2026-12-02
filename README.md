# VeriNews24 — Fake News Detection & Live Fact-Check Platform

> **Live Website:** [https://verinews24.cc.cd](https://verinews24.cc.cd)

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
- **ANI News & Reuters Wire Cross-Check:** Verifies claims against **ANI News** (`aninews.in`) and **Reuters** (`reuters.com`) and displays individual match percentages and links.
- **NLP / ML Prediction:** Uses an unlimited-vocabulary **TF-IDF Vectorizer** and **Logistic Regression** classifier to predict `REAL NEWS` or `FAKE NEWS` with model confidence.
- **Unlimited Continuous Self-Learning:** Automatically appends verified claims, factual summaries, live news headlines, and ANI/Reuters reports (persisted via `dataset.csv` locally or **Netlify Blobs** in production) and retrains in real time. Also includes **Teach: REAL** and **Teach: FAKE** buttons for manual corrections.
- **Live News Coverage & Category Tabs:** Fetches real-time headlines via **Google News India RSS** and **NewsAPI** with category filtering (**Top**, **Business**, **Tech**, **Science**, **Sports**) via `/api/news`.
- **URL Verification & Productivity Tools:**
  - Paste a public `http://` or `https://` news URL to extract and verify its headline/summary.
  - **Voice Input** using the browser Web Speech API (`SpeechRecognition`).
  - **Copy Result** button for formatted fact-check sharing.
  - **Recently Checked** history strip (`localStorage`).
- **Animated Platen Newsroom UI:** Single-page smooth-scroll layout (`Home`, `Fact-Checker`, `About the Product`), **System / Light / Dark** theme modes, live **analog + digital clock and date**, mobile-responsive design, and custom SVG logo & favicon.

---

## How It Works

1. **Input Parsing:** Accepts plain headlines, multi-sentence claims, voice-to-text transcripts, or public `http://` / `https://` article URLs (extracting title and description automatically).
2. **TF-IDF + Logistic Regression:** Converts text into unlimited-vocabulary TF-IDF vectors and predicts `REAL NEWS` or `FAKE NEWS` with a confidence score.
3. **Parallel Live News & Wire Agency Check:** Queries **Google News RSS**, **NewsAPI**, **ANI News (`aninews.in`)**, and **Reuters (`reuters.com`)** concurrently to compute coverage status and individual wire agency match scores (`0%–100%`).
4. **AI Verification & Accuracy Score:** Evaluates the claim against live headlines to generate a `0%–100%` correctness percentage, verdict, and verified facts brief (with an automatic live-news fallback if free AI limits are busy).
5. **Unlimited Continuous Learning:** Saves newly verified claims, true facts, live headlines, ANI/Reuters matches, and user **Teach** corrections persistently (`dataset.csv` locally / **Netlify Blobs** in production) and retrains immediately.

---

## Tech Stack

- **Local Backend:** Python, Flask, scikit-learn (`TfidfVectorizer`, `LogisticRegression`), Pandas
- **Serverless Production API:** Netlify Functions (Node.js ESM) & Netlify Blobs (`@netlify/blobs`)
- **Live News, Wires & Verification:** NewsAPI, Google News RSS (XML), ANI News, Reuters, OpenRouter Free Tier (`openrouter/free` & active `:free` models) with live-news fallback
- **Frontend:** HTML5, CSS3 (Platen theme & animations), Vanilla JavaScript

---

## Project Structure

```text
fake-news-detector/
├── app.py                      # Local Flask server, wire checks, OpenRouter verifier, continuous learning
├── train.py                    # Reusable unlimited-vocabulary TF-IDF + Logistic Regression trainer
├── dataset.csv                 # Clean 20-row starter dataset (grows continuously)
├── model.pkl                   # Trained Logistic Regression model
├── vectorizer.pkl              # Trained TF-IDF Vectorizer
├── requirements.txt            # Python dependencies
├── package.json                # Node dependencies (@netlify/blobs)
├── netlify.toml                # Netlify build & API routing config
├── .env.example                # Environment variable template
├── .gitignore                  # Keeps .env, node_modules, and cache files out of Git
├── netlify/
│   └── functions/
│       ├── _shared.mjs         # Shared RSS, NewsAPI, keyword, and starter dataset helpers
│       ├── news.mjs            # Category-filtered live headlines API (/api/news)
│       └── verify.mjs          # Pure-JS TF-IDF + LR, ANI/Reuters check, OpenRouter & Blobs (/api/verify)
├── public/
│   ├── index.html              # Static VeriNews24 web UI for Netlify
│   └── static/                 # Copied CSS, favicon.svg, and logo.svg
├── assets/
│   ├── home-preview.jpg        # Desktop preview screenshot
│   └── screenshot.png          # Full-page VeriNews24 preview screenshot
├── templates/
│   └── index.html              # Flask Jinja2 single-page template
└── static/
    ├── style.css               # Platen theme (Light/Dark/System) & animations
    ├── favicon.svg             # Browser tab favicon
    └── logo.svg                # VeriNews24 masthead emblem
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
   Visit `http://127.0.0.1:5000` (or try the hosted site at [https://verinews24.cc.cd](https://verinews24.cc.cd)).

---

## Routes & API Endpoints

| Route | Method | Description |
| --- | --- | --- |
| `/` | `GET`, `POST` | Renders the unified VeriNews24 platform and runs claim verification |
| `/fact-checker` | `GET`, `POST` | Redirects to `/#fact-checker` (`GET`) or runs claim verification (`POST`) |
| `/about` | `GET` | Redirects to the `/#about` product overview section |
| `/api/news?category=top` | `GET` | Returns cached live headlines (`top`, `business`, `tech`, `science`, `sports`) |
| `/api/verify` | `GET`, `POST` | Returns dataset count (`GET`) or runs ML, ANI/Reuters, AI check & Blobs learning (`POST`) |
| `/health` | `GET` | Service health check returning `{"status": "ok"}` |

---

## Sample Inputs to Try

- **Real / Factual:** `ISRO Gaganyaan mission update`
- **Real / Policy:** `RBI announces new UPI guidelines`
- **Fake / Myth:** `Drinking cold water after meals causes instant heart failure`
- **URL Check:** Paste any public news article link (`https://...`) directly into the input box.

---

## Academic Scope & Limitation

The local Machine Learning classifier predicts whether a submitted text resembles fake or real news patterns in its training dataset, while the live verification step cross-checks available news articles and AI responses. No automated system guarantees absolute truth for arbitrary breaking claims; always verify critical information with primary official sources.
