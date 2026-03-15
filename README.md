# RAG in the Wild — Case Study Assignment

This project compares four RAG pipelines on CRAG data:
- `rag_fusion`
- `hyde`
- `crag`
- `graph_rag`

See [ASSIGNMENT.md](ASSIGNMENT.md) for full requirements.

## 1) Prerequisites

- Python 3.9+ (tested with Python 3.13)
- Node.js 18+
- macOS/Linux terminal

## 2) Setup (exact steps)

Run all commands from project root [Assignment2](.).

### A. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### B. Frontend dependencies

```bash
cd frontend
npm install
cd ..
```

### C. Download + extract dataset

Required final file path:
- [dataset/crag_task_1_and_2_dev_v4.jsonl](dataset/crag_task_1_and_2_dev_v4.jsonl)

```bash
cd dataset
curl -L -o crag_task_1_and_2_dev_v4.jsonl.bz2 "https://github.com/facebookresearch/CRAG/raw/refs/heads/main/data/crag_task_1_and_2_dev_v4.jsonl.bz2"
bzip2 -dk crag_task_1_and_2_dev_v4.jsonl.bz2
cd ..
```

Schema reference: [docs/dataset.md](docs/dataset.md)

### D. Create config file

```bash
cp config/config.example.yaml config/config.yaml
```

Default values in [config/config.yaml](config/config.yaml):
- `dataset_path: "dataset/crag_task_1_and_2_dev_v4.jsonl"`
- `embedding_model: "all-MiniLM-L6-v2"`
- `generation_model: "llama-3.1-8b-instant"`
- `top_k: 5`
- `index_path: "index/crag_index"`

### E. Set API keys (NO OpenAI key)

Assignment policy: do not use OpenAI API.
Use Groq and/or Gemini.

Create `.env` in project root:

```env
# Preferred
GROQ_API_KEY=your_groq_key
# (also supported)
groqapi=your_groq_key

# Optional fallback
GOOGLE_API_KEY=your_gemini_key
# (also supported)
googlekey=your_gemini_key
```

## 3) Run the project

### Option 1 — Evaluation only

```bash
source .venv/bin/activate
python run_evaluation.py --limit 10 --save evaluation_results.json
```

Notes:
- First run builds the index in `index/`.
- Next runs reuse the saved index.

### Option 2 — Backend + Frontend app

Terminal 1 (backend):

```bash
source .venv/bin/activate
python backend/app.py
```

Backend URL: `http://127.0.0.1:8000`

Terminal 2 (frontend):

```bash
cd frontend
npm run dev
```

Frontend URL: `http://localhost:3000`

Vite proxy forwards `/query` and `/health` to backend.

## 4) API quick test

### Health
`GET /health` → `{"ok": true}`

### Query
`POST /query` JSON body:

```json
{
	"query": "Which movie won the oscar best visual effects in 2021?",
	"pipeline": "rag_fusion",
	"top_k": 5
}
```

Response includes:
- `answer`
- `retrieved` chunks with `score`
- `debug` info (pipeline-specific)

## 5) Submission zip (without dataset)

From parent folder of project:

```bash
zip -r Assignment2_submission_clean.zip Assignment2 \
	-x "Assignment2/dataset/*" \
		 "Assignment2/.venv/*" \
		 "Assignment2/index/*" \
		 "Assignment2/.env" \
		 "Assignment2/**/__pycache__/*" \
		 "Assignment2/**/*.pyc"
```

## 6) Important notes

- Do not commit secrets (`.env`, private API keys).
- Do not change required folder structure in [ASSIGNMENT.md](ASSIGNMENT.md).
- If evaluation is slow/rate-limited, run smaller batches with `--limit` first.
