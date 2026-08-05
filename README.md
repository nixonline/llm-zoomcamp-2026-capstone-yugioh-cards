# Yu-Gi-Oh! Card Chat

An end-to-end RAG application for searching Yu-Gi-Oh! cards with a Streamlit chat interface, hybrid retrieval, exact aggregation for count questions, and lightweight user feedback monitoring.

## Objective

The goal of this project is to apply the course material and build an end-to-end RAG application.

## Problem Statement

This project solves the problem of asking natural-language questions about Yu-Gi-Oh! cards and getting a grounded answer from a card knowledge base instead of a generic LLM response. Users can ask for:

- card recommendations by effect or playstyle
- cards that fit specific stats or attributes
- synergy questions involving a named card
- exact counts and grouped summaries
- out-of-scope questions are blocked early so the app stays focused on Yu-Gi-Oh!

## Project Overview

The app uses a hybrid retrieval flow:

1. A planner model converts the user question into structured search instructions.
2. Structured filters are applied with SQLite.
3. Exact keyword search is applied with FTS.
4. Semantic search is applied with FAISS embeddings.
5. The final selected candidates are passed to an answer model.
6. For aggregation questions, the app short-circuits and answers directly from SQLite.
7. For out-of-scope questions, the planner stops the flow before retrieval.

The UI is built with Streamlit and also renders card images from the local database.

The project is currently deployed on [Google CloudRun](https://llm-zoomcamp-2026-capstone-yugioh-cards-480314786960.us-central1.run.app/).

## Data

The dataset used in this project is downloaded from [Kaggle](https://www.kaggle.com/datasets/ioexception/yugioh-cards).

The project expects these local artifacts in the repository root:

- `cards.db`
- `cards_v2.index`
- `cards_v2.mapping.json`

These files contain the card records, the FTS-backed SQLite knowledge base, and the FAISS vector index mapping. In this workspace they already exist, and they are copied into the Docker image at build time.

If you regenerate the knowledge base yourself, keep the three artifacts in the project root so the app can load them.

## Technologies

- Python
- Streamlit
- OpenAI API
- SQLite
- FTS5
- FAISS
- Sentence Transformers
- Docker
- Google Cloud Run/Render

## Architecture

### Retrieval flow

- User enters a question in Streamlit chat
- `card_search.cards_rag(...)` creates a search plan
- planner output determines:
  - `filters`
  - `fts`
  - `semantic`
  - `in_scope`
- if the question is out of scope, the app returns a Yu-Gi-Oh!-only response immediately
- if the question is an aggregation question, the app computes the count or grouped summary directly from SQLite
- otherwise, the app runs hybrid retrieval and sends the results to the answer model

### Monitoring flow

- every assistant interaction is written to a local `observability.db`
- feedback can be saved as `Helpful` or `Not helpful`
- the sidebar shows a small monitoring summary


## Preview

![Main page](assets/chat-demo.gif)

## How It Works

### Example 1: Recommendation

User:

```text
Find a Trap card that can negate destruction effects.
```

App behavior:

- planner extracts the intent
- FTS and semantic search narrow the candidate pool
- answer model explains why the selected cards fit
- matched cards are shown with images

### Example 2: Counting

User:

```text
How many trap cards are there?
```

App behavior:

- planner identifies the question as an aggregation query
- the app bypasses normal retrieval
- SQLite returns the exact count

### Example 3: Out of scope

User:

```text
What is the weather in Manila?
```

App behavior:

- planner marks the question as out of scope
- the app short-circuits before retrieval
- the response tells the user the app only answers Yu-Gi-Oh! questions

## Setup

### Prerequisites

- Python 3.14+
- `uv`
- an OpenAI API key
- the local card artifacts listed above

### Environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_key_here
```

Optional variables:

- `PORT` for Docker / Cloud Run, default `8080`

## Run Locally

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

If you prefer `uv`:

```powershell
uv run streamlit run app.py
```

## Docker

Build and run the container:

```powershell
docker build -t yugioh-card-chat .
docker run -p 8080:8080 --env-file .env yugioh-card-chat
```

The container includes:

- the Streamlit app
- the local card database and index artifacts
- the lightweight observability database created at runtime

## Deploy

### Deploy to Render

This project includes a `Dockerfile`, so Render can deploy it as a Docker web service.

Suggested setup:

1. Connect the GitHub repository to Render.
2. Create a new **Web Service**.
3. Let Render detect the `Dockerfile`.
4. Set `OPENAI_API_KEY` as a Render environment variable.
5. Deploy from the `main` branch.

If you use the Git-connected deploy flow, Render will rebuild and redeploy automatically whenever `main` is updated, unless auto-deploy is disabled in the service settings.

### Deploy to Google Cloud Run

One possible flow:

1. Build the image locally
2. Push it to Artifact Registry
3. Deploy it to Cloud Run
4. Set `OPENAI_API_KEY` as an environment variable in Cloud Run

Example deployment command shape:

```bash
gcloud run deploy yugioh-card-chat \
  --image REGION-docker.pkg.dev/PROJECT/REPO/yugioh-card-chat:latest \
  --platform managed \
  --allow-unauthenticated \
  --port 8080 \
  --memory 2Gi \
  --cpu 2 \
  --concurrency 1 \
  --min-instances 1 \
  --set-env-vars OPENAI_API_KEY=your_key_here
```

If Cloud Run is still showing `512 MiB` in error logs, the service was deployed with the default memory setting instead of the container image size. The app is much more stable with at least `2Gi` on Cloud Run because the retrieval stack can load pandas, Streamlit, and semantic-search dependencies in the same process.

## Monitoring

Current monitoring includes:

- local interaction logging in `observability.db`
- user feedback capture in the UI
- a sidebar summary of logged interactions and feedback counts
- a Streamlit monitoring page with line and bar charts for interactions, latency, cost, tokens, retrieval mix, and feedback
- a table view of the stored interaction rows


## Project Structure

```text
app.py              # Streamlit UI
card_search.py      # planning, retrieval, and answer generation
model.py            # structured Pydantic models
observability.py    # local logging and feedback storage
cards.db            # SQLite knowledge base
cards_v2.index      # FAISS vector index
cards_v2.mapping.json  # index-to-card-id mapping
Dockerfile          # Container image for Render / Cloud Run
```

## Notes

- The app is intentionally specialized for Yu-Gi-Oh! card questions.
- Hybrid retrieval is used for normal search.
- Exact database aggregation is used for count and grouped-summary questions.
- Out-of-scope questions are rejected early so the assistant stays grounded.
