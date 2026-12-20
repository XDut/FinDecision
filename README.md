# FinDecision: 3-in-1 Banking Intelligence Platform

Three integrated modules: FraudMind (fraud detection), FinForecast (cash flow prediction), BankGPT (knowledge intelligence).

## 1. Running the App

Run the Netlify Deployment Link. The app has embedded CSS, JS, demo predictions and three source-attributed public regulatory summaries. No external resources are needed to start. The local index accepts TXT, MD, JSON and CSV (text interpretation only); PDF, DOCX, web crawling, persistent server vectors and external LLMs require the backend. Browser index is capped at 40 documents, 200 KB per file, 2 MB saved storage; if storage is unavailable or full, it remains in session memory. Do not enter sensitive information.

## Generative AI Model Lab

Open **GenAI Model Lab** in the sidebar. The original FraudMind, FinForecast, BankGPT, Knowledge Studio, API connections and dark/light themes remain available.

- Fraud: PyTorch variational autoencoder trained on normal training-period transactions; a custom class-conditioned GAN generates 600 minority-class feature rows; an augmented logistic regression is compared against the original champion. The custom GAN is **not** SDV CTGAN. Scores from the VAE are not fraud probabilities, and the augmented classifier is not calibrated. The benchmark selects by validation PR-AUC, not test performance.
- Forecast: a trained joint Gaussian GRU with learned mean, standard deviation and inflow/outflow correlation recursively samples 256 future paths for the scenario. Quantiles and reserve breach fractions are derived from the paths. The benchmark uses five non-overlapping 30-day test windows (150 days), with the model trained on the first 650 days. The nominal 80% daily intervals are undercovered, and scenario breach fractions are not calibrated risk probabilities.
- BankGPT: integrated decision brief combines the selected case, neural scenario and persistent hybrid document retrieval. Optional LangGraph executes the fixed workflow; optional LLM commentary requires explicit consent to transmit synthetic outputs and retrieved excerpts. Citation IDs are checked, not complete factuality. No automatic banking actions.
- Offline HTML embeds actual trained outputs and 256 rounded paths; JavaScript calculates scenario quantiles and local document retrieval. It does not train PyTorch models or call a live LLM offline. Select **Connected Python inference**, set the backend URL and optional gateway token, then click Load model benchmarks for fresh inference. The server trains and caches the small models in memory on first request. CPU is sufficient; PyTorch installation is larger than v3.

## Knowledge Studio walkthrough

1. Open Knowledge Studio. Choose browser or server index. Refresh status to see documents, vector chunks, embedding model and configured services.
2. Upload an approved PDF, DOCX, TXT, MD, HTML, CSV or JSON file (server mode), or paste text. PDF page numbers are preserved. PDF text extraction supports digital text; scanned or encrypted PDFs need preprocessing externally. Documents are capped at 12 MiB, 250 PDF pages, 600,000 extracted characters, 250 documents and 6,000 chunks per server index. No OCR or dedicated table extraction is implemented.
3. Enter a public URL, e.g. a Citi annual-report PDF URL, the Citi investor page, or an official SEC/Fed page. Fetch & incrementally index; optional linked-PDF discovery is capped at three PDFs one level deep. The URL must be HTTPS on an approved host; no credentials, private IPs, redirects to disallowed hosts or unapproved robots access. Respect applicable site terms, licensing and fair access policies. Configure `KNOWLEDGE_USER_AGENT` with a contact address where required (e.g. SEC). A blocked or unreachable site is reported as a failure, not a successful sync.
4. Sync registered URLs or configure a data lake on the server and click Sync configured data lake. Changed content replaces its old chunks; identical extracted content is skipped. Each stored source has a hash, stable source ID and last indexing time. Deleting a document does not unregister its feed; a later sync may re-index it. Data lake sync imports or updates files; deletion propagation is not implemented.
5. Ask questions under Retrieval test & agent routing. Select document retrieval, automatic supervisor, fraud, forecast or combined brief. The evidence panel shows chunk ID, original source link, document kind, page when available and index timestamp.
6. In BankGPT choose `Knowledge Studio index` for public/uploaded evidence or `Original demo / external RAG gateway` for synthetic policies or an external `/api/ask` implementation. Independent FraudMind and FinForecast settings remain available. Integrated briefs label separate model outputs and knowledge evidence; they do not infer causality between fraud and cash flow.

### Included source-attributed seed data

`data/public_knowledge.json` contains three original short summaries of public Federal Reserve and SEC documents, with links. These are **not downloaded original documents or internal Citi policies**. They are clearly marked `public-summary`; fetch the original public pages or upload authorized PDFs to build a full corpus. Sources:
- Federal Reserve interagency funding/liquidity guidance: https://www.federalreserve.gov/frrs/guidance/interagency-policy-statement-on-funding-and-liquidity-risk-management.htm
- SEC EDGAR APIs: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
- Federal Reserve liquidity risk management: https://www.federalreserve.gov/supervisionreg/topics/liquidity_risk.htm

### Measured results (synthetic datasets only)

| Fraud model | Validation PR-AUC | Test PR-AUC |
|---|---:|---:|
| Classical champion | 0.112 | 0.142 |
| VAE anomaly detection | 0.070 | 0.061 |
| Custom GAN + logistic regression | 0.025 | 0.024 |

| Forecast | Seasonal naive MAE | Classical MAE | Joint Gaussian GRU MAE | GRU 80% coverage |
|---|---:|---:|---:|---:|
| Inflow | $75,230 | $45,829 | $47,090 | 68% |
| Outflow | $69,390 | $41,806 | $42,184 | 70% |

Classical models remain the stronger point-prediction baselines here. GAN augmentation harmed detection performance, illustrating the need to test synthetic data quality. Neither dataset is real banking data. The 256 paths represent the neural model distribution, not independent real-world observations.

### Reproduce the build and tests

```bash
python -m scripts.build_v4
python -m pytest -q
# Optional rendered browser test; install playwright and Chromium first
python -m scripts.check_v4_browser
```

`reports/generative-benchmark.json` holds actual scores. `reports/v4-validation.json` records the verification scope. Browser workflow tests rendered the HTML via set_content and bridged fetch to FastAPI TestClient because direct navigation is restricted in this environment. Direct file-origin storage/CORS, actual remote providers, Docker, optional LangGraph, QLoRA and foundation models are not fully tested. This remains a local portfolio prototype, not a production banking service.

## Architecture

Ingestion: upload / public page / approved lake -> extraction -> overlapping 220-word chunks (180-word stride) -> normalized vectors -> persistent SQLite document/chunk/vector tables. Incremental indexing hashes extracted pages using SHA-256. Default 384-dimensional server vectors are signed hashed word/bigram features, **not pretrained neural embeddings**. SQLite provides an exact cosine vector search, not an ANN or distributed vector database. Browser has its own independent 128-dimensional hash-vector index.

Retrieval: BM25 + cosine ranking -> reciprocal rank fusion -> optional cross-encoder reranking -> evidence/citations -> extractive response or optional LLM generation. The LLM uses a fixed route allowlist for auto routing; it is not an unrestricted autonomous agent. All tool calls are read-only; no payments can be executed. Fraud/forecast use the original bounded Python state graph (optional LangGraph integration). The LLM routing in Knowledge Studio is separate and optional. Basic input rules and citation ID validation do not establish semantic faithfulness, injection resistance or production security.

## APIs

Knowledge endpoints, prefix `/api/knowledge`:

| Method | Path | Body |
|---|---|---|
| GET | `/status`, `/documents` | none |
| POST | `/text` | `{"title":"...","text":"..."}` |
| POST | `/upload` | multipart field `file` |
| POST | `/sync` | `{"url":"https://...","discover":false}` |
| POST | `/sync-all`, `/lake` | none |
| DELETE | `/documents/{doc}` | none |
| POST | `/ask` | `{"question":"...","route":"rag","allow_llm":false,"live":false}` |

Ask returns `{status,result,trace}`; status answered/abstained/blocked; result includes answer and sources. Forecast/brief routes use structured `scenario` inputs, not unconstrained numbers extracted by the LLM. The original APIs remain: GET `/api/health`, `/api/metrics`, `/api/fraud/alerts`, `/api/fraud/{id}`; POST `/api/forecast`, `/api/ask`. API Connections includes the original contracts. External fraud/forecast vendors must be adapted to these contracts; there are no built-in vendor adapters.

## Analytics and validation

- FraudMind: 14,000 synthetic transactions, chronological split, logistic regression and gradient boosting, validation-selected champion, Isolation Forest, historical account/payee evidence and local feature sensitivity (not SHAP). Offline HTML uses 20 embedded held-out examples; backend performs fresh inference. Prior measured synthetic fraud ROC-AUC 0.7301, PR-AUC 0.1420, recall 29.33%.
- FinForecast: 1,000 synthetic daily observations; histogram gradient boosting with lag/rolling/calendar features, seasonal-naive comparator, recursive horizon 1–30 days, residual-path intervals and cash flow scenario testing. Original backtest MAE reduction 39.08% inflow and 39.75% outflow; nominal 80% uncertainty interval coverage approximately 59% in original tests, so intervals are not well calibrated. Offline HTML has precomputed forecasts and dynamic JS scenario calculations; backend performs fresh forecasts.
- BankGPT: source-attributed starter summaries, uploaded docs, local vector cosine + BM25 rank fusion, optional neural embeddings, reranker and LLM. Default extractive mode is not a generative chatbot. Original synthetic policy RAG benchmark in `reports/benchmark.json` is not an evaluation of v3 real-source retrieval.

```bash
python -m pytest -q
python -m scripts.benchmark
```

See `reports/v3-validation.json` for v3 automated and browser tests. The live web/S3/provider connections require real credentials/network and have not been verified against live services. No real-bank fraud or cash data was used. Browser tests exercised rendered HTML and the FastAPI test client via request interception; direct file navigation/storage and real CORS were not validated in the build environment. Neural model loading and Docker are not tested here. Optional LoRA starter is retained, not trained.

## Production gaps

Single-user portfolio only. Before any enterprise use: organization SSO/RBAC and per-document ACL filtering, secret manager, PII redaction, source permission/retention rules, egress controls, ingestion sandbox and malware scanning, SSRF defense at network level, rate limits and request size controls, audit logs, vector index scaling (Qdrant/pgvector/ANN), OCR and table extraction, incremental lake deletion handling, human review and formal model/agent evaluation. Do not ingest nonpublic bank data or use the results for actual banking decisions. No actual Citi access, affiliation or production readiness is claimed.
