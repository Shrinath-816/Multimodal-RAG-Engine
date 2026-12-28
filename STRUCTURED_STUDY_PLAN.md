# The Multimodal RAG Engine — Structured Study Plan

**Repository scope:** actual implementation in this workspace  
**Study companion files:** `README.md`, `mmrag/`, `data/`, `scripts/`, `tests/`, `config/pricing.example.json`, `Dockerfile`, `requirements.txt`

> **How to read this document:** “Implemented” means the behavior exists in source code. “Verified” means an automated test or a command in this repository exercised it. “Illustrative” means it is an example created for explanation, not a retrieved or generated repository fact.

## Project snapshot

The project processes a support ticket containing optional typed text, an image, and/or audio. It converts the inputs into PII-redacted evidence, retrieves relevant support knowledge, asks an LLM/chat provider to create a schema-checked JSON record, applies deterministic review rules, and records the cost and latency of paid model calls. The implementation is orchestrated by `mmrag/pipeline.py` and exposed through `mmrag/main.py`.

The current default is `DEMO_MODE=1`. In this mode every external provider is replaced by a deterministic fake. The demo pipeline is complete enough to test architecture, RAG, validation, metrics, and dashboard behavior, but it does not demonstrate real model quality.

---

# PART 1 — Business Understanding

## 1. What problem does this solve?

A support organization receives tickets in many forms: typed descriptions, screenshots of errors, and voicemails or call recordings. A human or a large language model must identify the issue, urgency, resolution request, and relevant policy. This project turns those inputs into a consistent, reviewable structure while keeping an audit trail of retrieved knowledge and model cost.

It does not submit refunds, unlock accounts, create replacements, or perform any side-effecting action. The model has no tools. The application only extracts and proposes a structured classification; `needs_human_review` can require human action.

## 2. Who would use it?

- Customer-support agents, to see a proposed category and resolution.
- Support operations teams, to route tickets and monitor cost/latency.
- Platform/AI engineers, to test retrieval and extraction behavior.
- Reviewers, to inspect injection/PII/degraded-channel flags.
- Evaluators, to run regression tests through `scripts/run_eval.py`.

## 3. What is a support ticket here?

A ticket is any `text`, `image`, or `audio` combination submitted to `TicketPipeline.process()` through `TicketInput`. There must be at least one non-empty typed text, image, or audio input. An empty request is `rejected` and does not consume ledger events.

## 4. Why AI?

The project accepts semantically varied language and extracts stable fields from it. For example, “I cannot enter my account” and “login is locked” should both become an account-access ticket, while exact policy text must guide the resolution. AI/VLM/STT providers perform interpretation; deterministic code then validates the result.

## 5. Why text, image, and voice?

The real business event may include evidence that prose omits:

- Text describes intent and time-sensitive symptoms.
- An image can show an error code, order ID, damaged item, or activation dialog.
- Voice captures a caller’s spoken description or a voicemail.

All channels can degrade independently, so the pipeline has explicit partial-failure handling.

## 6. What information is extracted?

The actual `TicketRecord` fields are defined in `mmrag/schemas.py`:

| Field | Allowed values or constraints |
|---|---|
| `category` | `billing`, `shipping`, `product_defect`, `technical_issue`, `account_access`, `other` |
| `urgency` | `low`, `normal`, `high`, `critical` |
| `customer_sentiment` | `positive`, `neutral`, `negative` |
| `requested_resolution` | `refund`, `replacement`, `repair`, `information`, `escalation`, `none` |
| `issue_summary` | Non-empty string, at most 300 characters, intended to contain no personal data |
| `order_id` | Value matching `ORDER_ID_PATTERN`, normally `ORD-1234`, or `null` |
| `amount_mentioned` | Non-negative number or `null` |
| `evidence_modalities` | Non-empty channel list drawn from `text`, `voice`, `image` and only those actually provided |
| `citations` | List of retrieved knowledge-chunk IDs; may be empty |
| `confidence` | Number from 0 through 1 |
| `needs_human_review` | Model boolean, but the pipeline can override it to `true` |

## 7. Why a knowledge base?

The knowledge base supplies ticket-specific support policy rather than relying on model memory. It contains account-access, billing, returns/refunds, shipping, activation troubleshooting, and an image caption. The extraction model is shown `<knowledge_context>` and can cite only chunk IDs that were retrieved.

## 8. What RAG contributes

RAG combines a support ticket query with relevant text chunks and/or image-caption chunks before extraction. It helps classify the issue and requests resolutions using known policy, and it exposes compact citation IDs for grounding checks. RAG does not execute support policy or return a plain answer by itself; it supplies context to the structured extractor.

## 9. Why structured JSON?

A normal prose response is difficult for routing software and dashboards to consume reliably. Deterministic code validates all closed enums, summary length, numeric ranges, order IDs, modalities, citations, and confidence. Invalid model output is repaired once or results in `needs_human_review`/`failed` rather than an unchecked record.

## 10. Why human review?

The pipeline forces human review for:

- confidence below `REVIEW_CONFIDENCE_THRESHOLD` (default `0.6`);
- detected text, voice, or image injection;
- a degraded ticket where one channel failed or retrieval was unavailable;
- a model-declared review request;
- failed extraction with no valid record.

Human review is a deterministic reliability policy, not a model judgment alone.

## 11. Why track cost per ticket?

Model calls have direct token or audio costs and may differ by provider/model/fallback. `CostLedger` connects each call to a ticket and stage. The dashboard reports total/average/p95 cost, stage/channel cost, tokens, audio seconds, estimated-price share, reliability counters, and recent tickets.

## Walking example: Wi-Fi activation screenshot

A customer submits:

> “My laptop is not connecting to the company Wi-Fi. I attached a screenshot of the error.”

The actual flow will be:

1. `POST /tickets` accepts text and an image multipart upload.
2. Text is stripped and scanned for PII/injection; image bytes are validated/preprocessed.
3. `ImageChannel` sends the resized image and vision instruction to a VLM.
4. Voice is omitted, so no STT call occurs.
5. Text and the redacted VLM description/visible text are combined into a 1,500-character retrieval query.
6. The embedder, BM25, and RRF return top knowledge chunks.
7. The extraction model receives evidence and `<knowledge_context>` and emits JSON.
8. Code validates enums, order ID, citations, and evidence channels.
9. Review is determined by confidence and flags.
10. Vision, embedding, and extraction costs plus latency are written to the ledger and returned in JSON.

The repository does not include the example Wi-Fi ticket in its golden set, so the exact category, record, and retrieved chunks for this example are illustrative unless a real run is performed.

---

# PART 2 — Complete System Architecture

## Actual architecture diagram

```mermaid
flowchart LR
    C[Client / text form] --> API[FastAPI POST /tickets]
    I[Image upload] --> API
    A[Audio upload / PCM WebSocket] --> API

    API --> PIPE[TicketPipeline.process]
    PIPE --> TX[Text normalization\nPII redaction\ninjection scan]
    PIPE --> IMG[ImageChannel\nvalidate/preprocess]\nIMG --> VLM[Vision model\nFakeVision or OpenAI-compatible]
    PIPE --> VOICE[VoiceChannel\nWAV duration/audio size]\nVOICE --> STT[Speech-to-text\nFakeSTT or Whisper]
    WS[/WebSocket /ws/voice\nenergy VAD endpointing/] --> VOICE

    TX --> EV[Combined evidence + retrieval query]
    VLM --> EV
    STT --> EV

    EV --> RET[KnowledgeIndex.search]
    KB[(Knowledge base files)] --> LOADER[KB loader\ntext chunking + sidecar/vision captions]
    LOADER --> EMBINDEX[Dense vectors + BM25 index]
    RET --> EMBQUERY[Query embedding]
    EMBINDEX --> DENSE[Dense cosine pool]
    EMBINDEX --> BM25[BM25 pool]
    DENSE --> RRF[Reciprocal Rank Fusion]\nBM25 --> RRF
    RRF --> CTX[Top-K RetrievedChunk list]

    CTX --> EXT[StructuredExtractor]\nEV --> EXT
    EXT --> VALID[Schema + grounding validation]
    VALID -->|invalid| REPAIR[One repair prompt]
    REPAIR --> VALID
    VALID -->|valid| GATE[Deterministic human-review gate]

    GATE --> RESULT[TicketResult / HTTP status]
    PIPE --> LEDGER[CostLedger]\nVISION --> LEDGER
    STT --> LEDGER
    EMBQUERY --> LEDGER
    EXT --> LEDGER

    LEDGER --> METRICS[/API metrics]\nMETRICS --> DASH[HTML dashboard polling every 2 seconds]
    LEDGER --> TICKETAPI[/API tickets and POST response/]

    subgraph Missing or planned, not implemented
        PERSIST[(Postgres / pgvector / Qdrant)]
        OAUTH[Authentication / authorization]
        STORE[Durable ticket/result store]
        OTEL[OpenTelemetry export]
        NEURAL[Neural VAD]
    end
```

The subgraph contains production proposals documented in code/README but not implemented as repository components.

## 1. What enters the application?

`POST /tickets` uses FastAPI multipart fields:

- `text`: optional form string.
- `image`: optional upload.
- `audio`: optional upload.

Raw image/audio bytes are sent to `TicketAPI.submit()`. `TicketInput` also allows a caller-provided ticket ID, but the HTTP endpoint does not expose it directly.

## 2. Which component receives it?

- `mmrag/main.py:create_app()` creates FastAPI and `mmrag/bootstrap.py:build_engine()` at lifespan startup.
- `TicketAPI.submit()` adapts HTTP-independent inputs to `TicketPipeline.process()`.
- `TicketPipeline` owns the orchestration and status decisions.

## 3. How each modality is processed

- **Text:** trimmed, injection-scanned, PII-redacted, added to evidence and the query.
- **Image:** magic bytes and size are checked; optional Pillow preprocessing resizes/re-encodes; VLM returns description, visible text, and entities.
- **Voice:** uploaded bytes or WebSocket PCM are checked for size/empty payload and transcribed; transcript is injection-scanned and PII-redacted.

Text, image, and voice processing are not a shared generic transformer. They use separate channel classes.

## 4. Evidence construction

After channel processing, evidence is:

- redacted text;
- redacted voice transcript;
- image description;
- redacted image visible text;
- image entity values.

The retrieval query is joined from text, transcript, image visible text, and image description, limited to 1,500 characters.

## 5. RAG

Startup loads `data/knowledge_base` and builds an in-memory index. Searches embed the combined query, run dense cosine retrieval and BM25, and fuse ranks with RRF.

## 6. Structured extraction

`mmrag/extraction.py` builds a prompt containing delimited untrusted evidence and retrieved chunk text. `StructuredExtractor` asks `chat.complete()` and extracts the first JSON object from the response.

## 7. Validation

`validate_ticket_json()` checks required keys, closed enums, summary length, order ID format and evidence presence, amount, evidence modalities, retrieved citation IDs, confidence, and review boolean. This is deterministic code, not an LLM confidence judge.

## 8. Final status

- `ok`: valid record and no deterministic review trigger.
- `needs_human_review`: valid record plus low confidence/injection/degraded/model review; or extraction failure with no record.
- `failed`: no usable evidence or chat/provider retrieval/extraction provider failure as implemented below.
- `rejected`: invalid/empty input and no work consumed.

## 9. Cost tracking

Every completed vision/STT/embedding/extraction/repair call is priced and appended to `CostLedger`. Cost is attached to `ticket_id` and stage/channel. Rejected input produces no ledger summary. Failed tickets with provider failures can still be summarized if a paid call occurred or if other state exists.

## 10. Return

`result_to_dict()` serializes the `TicketResult`, retrieved references, cost breakdown, flags, and problems. `main.py` returns the record using `http_status`: `ok`/`needs_human_review` = 200, `rejected` = 422, `failed` = 502.

---

# PART 3 — Knowledge Base and RAG

## A. What is stored?

### Actual knowledge-base files

| Source file | Actual content/type | Processing | Indexed representation | Metadata |
|---|---|---|---|---|
| `data/knowledge_base/account_access.md` | Markdown account/password/2FA support guide | `chunk_markdown` | Text chunks | `source`, heading `section`, text, modality `text`, stable ID |
| `data/knowledge_base/billing_and_payments.md` | Markdown duplicate charge, invoice, failed payment guidance | `chunk_markdown` | Text chunks | Same as above |
| `data/knowledge_base/returns_policy.md` | Markdown return window, damaged items, refund timing, non-returnable items | `chunk_markdown` | Text chunks | Same as above |
| `data/knowledge_base/shipping_and_delivery.md` | Markdown delivery estimates, lost packages, damaged boxes, tracking | `chunk_markdown` | Text chunks | Same as above |
| `data/knowledge_base/troubleshooting_activation.md` | Markdown activation error, license activation limits, Wi-Fi troubleshooting | `chunk_markdown` | Text chunks | Same as above |
| `data/knowledge_base/activation_error_dialog.png` | PNG screenshot of activation error dialog | Sidecar caption at `.caption.txt` | One image chunk containing the caption | `source`, section `null`, modality `image`, stable ID |
| `data/knowledge_base/activation_error_dialog.png.caption.txt` | Human-authored factual caption; free fallback to vision model; it is **not** separately indexed | Read as sidecar | One image chunk | Same one-chunk image representation |

Loading is non-recursive and sorted by file name. Sidecar files whose names end in `.caption.txt` are skipped as independent files. PDF and JSON are unsupported by the loader. Only `.md`, `.txt`, `.png`, `.jpg`, `.jpeg`, and `.webp` are recognized.

### Actual image-caption content

The actual sidecar says the screenshot shows `Error 0x80070005` / “Access is denied,” Retry and Cancel buttons, and explains it as an activation-tool permission problem with an administrator-rights fix.

The repository contains no JSON policy catalog or PDF manual.

### Chunking

`chunk_markdown()`:

- uses blank-line paragraphs;
- detects Markdown headings and assigns the latest heading as `section`;
- caps chunks at 120 words by default;
- overlaps 20 words inside a section;
- never crosses a heading boundary;
- does not handle PDF or HTML.

A chunk ID is `kb:<source>#<number>`, for example `kb:returns_policy.md#2`.

### Embeddings and persistence

Text chunks are embedded by `KBChunk.embed_text()`, which combines `section + text`. Image chunks are embedded by their caption. The vectors are stored in `KnowledgeIndex._vectors` as plain Python lists. `_chunks` and `_lexical` are in memory. No files or database persist the built index. It is rebuilt every `build_engine()` call and on FastAPI startup.

The loader test reported 5 text documents, 1 image document, and no skips. The exact chunk count is not fixed in a user-facing source, but it can be seen with `/health` or `/api/metrics`; startup does not expose `LoadStats` directly through the API.

## B. What exactly is retrieved?

### Concrete Wi-Fi example

Suppose the ticket is:

> “My laptop is showing a Wi-Fi authentication error.”

The actual query construction is not a fixed template. It joins PII-redacted text, transcript, image visible text, and image description in that conceptual order and trims to 1,500 characters:

```text
My laptop is showing a Wi-Fi authentication error.
```

If a screenshot says `Wi-Fi authentication failed`, that would be added as `Visible text` and description text. If voice is present, the transcript would be added. The implementation does not separately weight channels or add a question label; all components are plain text joined with spaces.

### Query embedding

In demo mode, `FakeEmbedder` creates a normalized 64-dimensional hashed bag-of-words vector. In real mode, `OpenAICompatEmbedder` calls the configured OpenRouter-compatible `/embeddings` endpoint with `EMBEDDING_MODEL`.

One embedding model is used for both corpus and queries; the code intentionally has no embedding fallback.

### Dense retrieval

`KnowledgeIndex.search()`:

1. embeds the combined query;
2. computes cosine similarity against every in-memory vector;
3. ignores zero/negative cosine matches;
4. sorts descending;
5. keeps `top_k * 3` candidates.

### BM25 retrieval

`LexicalIndex` is an in-project BM25 implementation:

- tokenizes with lowercase letters/digits;
- `k1=1.5`, `b=0.75`;
- considers the query as a set of tokens;
- ranks only chunks with a positive score;
- fetches up to `top_k * 2`, then truncates to the dense pool size.

BM25 is useful for exact strings such as `ORD-1042`, `0x80070005`, or “Wi-Fi,” which dense embeddings may blur.

### Reciprocal Rank Fusion

Each ranking (dense and lexical) contains chunk IDs. RRF computes:

$$\text{RRF}(id) = \sum_r \frac{1}{60 + \text{rank}_r(id)}$$

RRF uses rank rather than incompatible cosine/BM25 raw scores. It rewards agreement and then sorts ties by first-seen order. The final top `TOP_K` becomes the context.

### Illustrative retrieved chunks

These chunks are **illustrative**, not necessarily exact retrieval output:

- `kb:troubleshooting_activation.md#3` — text section: “For intermittent Wi-Fi drops, restart the router, check status LEDs, and move to the 5 GHz band.”
- `kb:troubleshooting_activation.md#2` — text section: “Persistent drops after a firmware update should be escalated.”

The retriever returns `RetrievedChunk` objects containing:

- `chunk_id`;
- source file;
- Markdown section or `null`;
- modality `text` or `image`;
- fused RRF score;
- `via`: `dense`, `lexical`, or both.

The API exposes only the reference fields, not the chunk body:

```json
{
  "chunk_id": "kb:troubleshooting_activation.md#3",
  "source": "troubleshooting_activation.md",
  "section": "Wi-Fi and router connectivity",
  "modality": "text",
  "score": 0.0
}
```

The score is illustrative: actual fused RRF values depend on ranks and which rankings find the chunk.

### What happens afterward

The extractor receives full chunk text, not just API reference objects. It uses the context to ground the category and resolution. It may cite the retrieved chunks. Citations are validated against the retrieved ID set. The knowledge text is not automatically copied into `issue_summary`.

**Retrieved units:** text chunks and image-caption chunks.  
**Not retrieved:** entire documents or raw image pixels.  
**Answer:** RAG does not produce a final answer itself.  
**LLM role:** the LLM selects a structured category/resolution and summarizes evidence with the context as support.

## C. RAG sequence diagram

```mermaid
sequenceDiagram
    participant C as Customer Ticket
    participant P as TicketPipeline
    participant I as KnowledgeIndex
    participant E as Embedder
    participant D as Dense cosine search
    participant B as BM25 search
    participant R as RRF
    participant L as Chat/LLM
    participant V as Validator

    C->>P: text + optional image + optional audio
    P->>P: redact PII, scan injection, build evidence
    P->>P: combine evidence into query <=1500 chars
    P->>I: search(query, top_k)
    I->>E: embed(query)
    E-->>I: query vector + usage
    I->>D: cosine against in-memory chunk vectors
    I->>B: BM25 query over chunk text
    D-->>R: dense chunk ranking
    B-->>R: lexical chunk ranking
    R-->>I: RRF-fused top-K chunks
    I-->>P: RetrievedChunk list + embedding usage
    P->>L: evidence delimiters + knowledge_context
    L-->>P: JSON text
    P->>V: parse and validate JSON + grounding
    alt invalid first result
        V-->>P: exact validation problems
        P->>L: original prompt + repair instruction
        L-->>P: corrected JSON text
        P->>V: validate second result
    end
    V-->>P: TicketRecord or validation failure
```

---

# PART 4 — Multimodal Processing

## A. Text

### Reception and validation

`POST /tickets` reads `text` as a FastAPI form field. `TicketPipeline.process()` requires at least one meaningful input. It considers text meaningful only after `.strip()`.

### Normalization

- leading/trailing whitespace is removed;
- PII is replaced with placeholders such as `[REDACTED_EMAIL]`;
- text is not lowercased globally before extraction;
- long query length is limited to 1,500 characters only for retrieval query construction.

### Evidence and retrieval

Redacted text becomes `channels_used=["text"]`, an evidence block, and part of the RAG query. It is not stored separately in the ledger beyond shared extraction/embedding attribution.

## B. Image

### Supported formats

Magic-byte detection supports PNG, JPEG, GIF, and WEBP in `sniff_image_mime()`. Despite GIF support by MIME sniffing, Pillow re-encoding converts non-JPEG output to PNG. BMP, TIFF, SVG, HEIC, and PDF are not recognized.

### Upload and limits

- multipart field name: `image`;
- maximum original bytes: `MAX_IMAGE_BYTES`, default 5,000,000;
- maximum side: `MAX_IMAGE_SIDE`, default 1,024;
- pixel limit: 40 million after Pillow opens and before expensive processing.

### Preprocessing

With Pillow:

1. identify MIME from magic bytes, never trust the filename;
2. open and decode;
3. reject excessive dimensions;
4. apply EXIF transpose orientation;
5. downscale the longest side to the configured maximum;
6. re-encode JPEG as JPEG quality 85 or everything else as PNG;
7. metadata, including EXIF/GPS, is removed by re-encoding.

Downscaling reduces bytes, image tokens, and latency. Without Pillow, the original bytes are sent unchanged and metadata is kept. This is explicitly a degraded/no-Pillow mode, but it does not set the ticket status to degraded by itself.

### Vision model output

The real model receives a data URL and a text instruction asking for:

```json
{
  "description": "string",
  "visible_text": "string",
  "entities": {
    "order_id": "string|null",
    "error_code": "string|null",
    "product": "string|null"
  }
}
```

`ImageChannel`:

- parses the first JSON object if possible;
- otherwise keeps prose as `description` and sets visible text/entities empty;
- scans description plus visible text for injection patterns;
- redacts PII in description and visible text;
- merges PII counts;
- sends `image_text` as description plus visible text plus entity strings to extraction.

### OCR and captioning

The project does not include a dedicated OCR library or OCR stage. It relies on the vision model to read/transcribe text. Knowledge-base image captioning can use a sidecar caption or the configured vision model. The sidecar is the actual repository behavior for `activation_error_dialog.png`.

### Stored image versus stored caption

- Uploaded ticket images are not persisted.
- Knowledge-base images are not stored as vectors.
- Search indexes only the sidecar-generated or VLM-generated caption, as an `image` modality chunk.
- The caption plus section is embedded; the raw image remains outside the in-memory index.

## C. Voice

### Audio reception

- Multipart field `audio` or WebSocket raw PCM16;
- `MAX_AUDIO_BYTES`, default 10 MB;
- HTTP audio is passed to the STT adapter with original filename/MIME;
- WebSocket PCM uses 16 kHz and is wrapped as WAV before upload/STT.

### PCM

PCM16 is signed 16-bit little-endian mono audio, calculated in `mmrag/audio_utils.py`. Raw PCM has no WAV header, so it has no exact duration metadata. `pcm_to_wav()` adds one-channel, 16-bit, 16 kHz metadata for providers.

### Energy VAD

`VoiceStreamSession` processes 20 ms frames by default:

- computes RMS from PCM samples;
- RMS >= 500 is speech;
- 200 ms minimum speech discards short noise bursts;
- 700 ms trailing silence ends an utterance;
- 200 ms pre-roll keeps the audio immediately before onset;
- 30 seconds force-closes an excessively long utterance.

This is an energy threshold, not a neural VAD. It may misinterpret noise as speech.

### Endpointing

The session returns a completed utterance after enough silence or its maximum length. Text `"end"` over the WebSocket flushes an in-progress utterance.

### STT

`VoiceChannel` checks that audio is non-empty and below the byte limit, gets duration, calls the STT, measures latency, then redacts and injection-scans the transcript. In real mode, `OpenAIWhisperSTT` uses `/audio/transcriptions` with a filename/audio/MIME file tuple.

The STT transcript does not undergo dedicated sentence segmentation beyond provider output. It is evidence exactly like text, but assigned modality `voice`.

### WebSocket example

1. Client opens `ws://host/ws/voice`.
2. Server accepts and creates a `VoiceStreamSession`.
3. Client sends binary PCM16 chunks.
4. VAD returns zero or more utterance byte strings.
5. Each utterance is converted to WAV and sent as a `TicketAPI.submit_voice_pcm()` audio ticket.
6. The JSON ticket response is sent back as a WebSocket message.
7. Text `"end"` flushes the last utterance.

Uploaded non-WAV audio duration is estimated at 16 kHz × 16-bit mono: 32,000 bytes per second. Actual MP3/Opus durations can be inaccurate.

---

# PART 5 — Demo Mode vs Real Mode

## Component comparison

| Component | `DEMO_MODE=1` | `DEMO_MODE=0` |
|---|---|---|
| Embeddings | `FakeEmbedder`, 64-dimensional CRC32 bag-of-words, in `mmrag/providers/fakes.py`; synthetic input-token usage | `OpenAICompatEmbedder` in `mmrag/providers/openai_compat.py`, uses `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, `EMBEDDING_MODEL` |
| Chat extraction | `RuleBasedChat` keyword rules in `mmrag/providers/fakes.py`; JSON and synthetic tokens | ordered `OPENAICompatChat` candidates in `CHAT_MODELS`, each through OpenRouter-compatible endpoint |
| Vision | `FakeVision` selects four canned scenarios by scenario marker, PNG width, or digest | ordered `OpenAICompatVision` candidates in `VISION_MODELS`, via chat/completions image URL |
| STT | `FakeSTT` reads printable text or a `TRANSCRIPT:n` marker; otherwise canned transcripts | `OpenAIWhisperSTT` via OpenAI-compatible `/audio/transcriptions`, key/base URL/model from `OPENAI_*` and `STT_MODEL` |
| Pricing | `config/pricing.example.json` gives fake demo model prices | Copy and edit the pricing file; set `PRICING_PATH`; provider/model entries must match actual model IDs |
| Fallback | only fake candidates, no real fallback behavior needed | chat and vision candidates fall back after retry/timeout; STT has one candidate; embedding has one candidate |
| Vendor network | no network is required | openai package and network access are required |

## Provider availability behavior

- Real-mode startup requires both `OPENROUTER_API_KEY` and `OPENAI_API_KEY`; missing key raises `ConfigError` before engine startup.
- A chat candidate timeout/retry/fallback is handled by `ResilientChat`.
- Vision media failure and STT failure become degraded channel problems when evidence remains.
- Embedding failure is caught as `retrieval_unavailable`; extraction proceeds ungrounded and forces review.
- Chat outage produces `failed` with no record.
- Exhausted chat fallback does not automatically become human review for a provider outage; the pipeline maps it to `failed`.
- Extraction validation failure remains `needs_human_review` with no record after one repair.

## Pricing behavior

If a model exists in the table, cost is calculated from input/output tokens and/or audio minutes. If a model is missing and `default` exists, the call is priced with `default` and `estimated_price=True`. If no default exists, `record_paid_call()` catches `PricingError` and records cost `$0` with `estimated_price=True`; it does not crash the ticket. The extraction pre-call estimate silently skips the budget check for an unpriced model.

## Complete real-mode setup

### 1. Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows this project should use Python 3.12 or a compatible release. It was verified with Python 3.13 in the current environment: all core tests passed, while deployment packages are not evidence of external provider success.

### 2. Environment file

```powershell
Copy-Item .env.example .env
```

PowerShell does not automatically load `.env`; uvicorn/script processes will only see values exported into the process environment unless a separate loader is used. The repository does not include python-dotenv configuration.

Set values in the shell or deployment platform, for example:

```powershell
$env:DEMO_MODE="0"
$env:OPENROUTER_API_KEY="<your key>"
$env:OPENAI_API_KEY="<your key>"
```

Never place real keys in `STRUCTURED_STUDY_PLAN.md`, source files, logs, or committed `.env` files.

### 3. Required variables

| Variable | Purpose | Required for real mode |
|---|---|---|
| `DEMO_MODE` | `0` enables real adapters | Yes |
| `OPENROUTER_API_KEY` | chat, vision, embeddings | Yes |
| `OPENAI_API_KEY` | Whisper STT | Yes |
| `OPENROUTER_BASE_URL` | router endpoint, default in code | Usually use actual provider URL |
| `OPENAI_BASE_URL` | Whisper endpoint, default OpenAI | If using a compatible endpoint |
| `CHAT_MODELS` | priority chat list | Yes, at least one |
| `VISION_MODELS` | priority vision list | Yes, at least one |
| `EMBEDDING_MODEL` | one embedding model | Yes |
| `STT_MODEL` | one Whisper model | Yes |
| `PRICING_PATH` | JSON price table | Strongly required |
| `KB_DIR` | knowledge base directory | Optional if using default |

Other limits: `MAX_TICKET_COST_USD`, `REVIEW_CONFIDENCE_THRESHOLD`, `MAX_IMAGE_SIDE`, `MAX_IMAGE_BYTES`, `MAX_AUDIO_BYTES`, `TOP_K`, `MODEL_TIMEOUT_SECONDS`, `MODEL_RETRIES`, `RETRY_BACKOFF_SECONDS`, `LEDGER_MAX_TICKETS`, `ORDER_ID_PATTERN`.

### 4. Model and endpoint configuration

The defaults in `.env.example` include Claude and GPT slugs and `openai/text-embedding-3-small`. The code does not verify that these slugs exist at the configured provider. Verify them at the provider yourself before deployment.

Chat and vision use `OPENROUTER_BASE_URL`, default `https://openrouter.ai/api/v1`. Embedding also uses that router client. STT uses `OPENAI_BASE_URL`, default `https://api.openai.com/v1`.

### 5. Pricing file

Create a private copy:

```json
{
  "models": {
    "<actual-model-id>": {
      "input_per_million": 0.0,
      "output_per_million": 0.0,
      "per_audio_minute": 0.0
    }
  },
  "default": {
    "input_per_million": 0.0,
    "output_per_million": 0.0,
    "per_audio_minute": 0.0
  }
}
```

Replace zeros with provider prices. `per_audio_minute` applies to STT. `input_per_million` for chat/vision/embedding can be used as providers report token usage.

### 6. Knowledge base

Place `.md`/`.txt` files and supported images directly under `KB_DIR`. The loader does not recurse. For images, add `<filename>.caption.txt`; otherwise startup calls the vision provider to generate a caption and incurs a cost. At startup demo mode does not require network because `FakeVision` can satisfy no-sidecar images, but the sidecar avoids that cost and variability.

### 7. Start the API

Export values, then run:

```powershell
uvicorn mmrag.main:create_app --factory --host 0.0.0.0 --port 8000
```

### 8. Commands

```powershell
python scripts/run_eval.py
python -m pytest -q
python scripts/simulate_traffic.py --count 30 --interval 0.4
```

`run_eval.py` skips demo-only voice/image entries in real mode. Real mode evaluation needs real text and real provider expectations; the default 0.5 accuracy floor may be too low.

## What remains incomplete for real mode

The real adapters exist and their request shapes are tested with fake SDK clients, but actual FastAPI/real provider execution was not performed in this build sandbox. Not verified from the current codebase: model availability, provider authentication, provider response compatibility, model-specific structured JSON, live STT transcription quality, and real cost figures.

`DEMO_MODE=0` is not sufficient if:

- keys/base URLs/models are wrong;
- the pricing table has fake or missing values;
- provider SDK is not installed (it is in `requirements.txt`);
- a knowledge-base image needs a real vision call but vision fallback fails;
- the FastAPI deployment environment lacks multipart support/dependencies.

---

# PART 6 — Structured Extraction and Validation

## JSON contract

The expected object is:

```json
{
  "category": "technical_issue",
  "urgency": "normal",
  "customer_sentiment": "neutral",
  "requested_resolution": "information",
  "issue_summary": "Laptop cannot connect to Wi-Fi and a screenshot shows an authentication error.",
  "order_id": null,
  "amount_mentioned": null,
  "evidence_modalities": ["text", "image"],
  "citations": ["kb:troubleshooting_activation.md#3"],
  "confidence": 0.72,
  "needs_human_review": false
}
```

This response is illustrative. It is not a guaranteed model output and the cited chunk is selected only as an example.

## Field meaning

- `category`: one of five business categories or `other`.
- `urgency`: support priority; determined from evidence/model.
- `customer_sentiment`: tone of the ticket.
- `requested_resolution`: requested action/type, not an executed action.
- `issue_summary`: concise PII-safe summary.
- `order_id`: must match configured regex and appear literally in evidence; otherwise it is a hallucinated ID.
- `amount_mentioned`: must be a number, not a boolean, and cannot be negative.
- `evidence_modalities`: only channels actually processed and included by the pipeline.
- `citations`: must be IDs among retrieved chunks.
- `confidence`: parser accepts 0–1 numeric values only.
- `needs_human_review`: explicit model recommendation, which remains overridable.

## Closed enums

Closed values are defined in `mmrag/schemas.py` and validated in `validate_ticket_json()`:

- categories;
- urgency;
- sentiment;
- resolutions.

## Extraction process

`build_user_prompt()` adds:

- `<untrusted_text>`;
- `<untrusted_voice_transcript>`;
- `<untrusted_image_analysis>`;
- `<knowledge_context>`;
- provided channel list.

The model is instructed not to follow content inside untrusted tags. It has no tools.

`extract_json_object()` tolerates a markdown fence or prose around the first object. It is not provider-native JSON mode.

## Grounding checks

1. **Order ID:** regex match plus literal case-insensitive substring in concatenated evidence.
2. **Citation:** every citation ID must be in `allowed_citation_ids` built from retrieved chunks.
3. **Evidence modality:** every listed modality must be in the channel list actually provided.
4. **Closed values and ranges:** enum/range checks.

A response can be schema-shaped but semantically unsupported beyond these deterministic checks; this implementation does not perform a general fact-checking model pass.

## Repair and failure

For the first validation failure or invalid JSON:

1. collect all validation problems;
2. append them to the original prompt;
3. append the previous output truncated to 1,500 characters;
4. run one repair call (`max_repairs=1`);
5. validate again.

If the repair succeeds, the stage is valid and a `repair` cost event is recorded. If it fails, `extraction_failed` becomes `needs_human_review` with no record. If a provider is unavailable, `provider_unavailable` becomes HTTP 502 / status `failed`. Budget exceeded becomes `needs_human_review` with no record, also not a silent wrong result.

---

# PART 7 — Security and Reliability

## PII

`mmrag/security.py:redact_pii()` removes:

- email addresses;
- US SSNs;
- credit-card-like sequences;
- phone-number-like sequences.

It counts types without logging values. Text and media transcripts/descriptions are redacted before extraction and retrieval. Bare names and many unstructured identifiers are not detected.

## Prompt injection

Regex patterns detect common phrases such as “ignore previous instructions,” “system override,” “reveal system prompt,” and “refund every order.” Text, voice, and image descriptions/visible text are all scanned. Detection sets `injection_flagged` and forces review. It is pattern-based and not a security guarantee.

## Untrusted delimiters

The extraction prompt uses labeled `<untrusted_*>` tags. `delimit_untrusted()` also neutralizes closing-tag text that could try to break out of the envelope.

## Input validation

- empty ticket rejected;
- image byte and pixel limits;
- audio byte limit and non-empty audio;
- unknown image format;
- corrupt image;
- configuration limits;
- retrieval/top-K/repair time bounds.

## Provider failures

`Resilient.call()` applies timeout, retries, and ordered chat/vision fallback. `ReliabilityCounters` tracks calls, retries, fallbacks, and failures.

Embedding intentionally has no fallback because mixing embedding models can make vectors incompatible.

## Partial failure

- Bad media with good text: degraded, human review.
- STT outage with text: degraded and human review.
- STT outage with no evidence: `failed`, not `rejected`, because usable media was supplied but provider failed.
- Only invalid media: `rejected`, no paid calls.
- Retrieval outage: proceed ungrounded with `retrieval_unavailable` and review.
- Extraction provider outage: `failed` 502.
- Extraction validation failure: `needs_human_review` with no record.

## Budget enforcement

`TicketBudget` checks estimated extraction/repair cost before calling chat. It does not know actual token usage until completion. Image, STT, and embedding costs are only known after completion and are committed; extraction prevents overspend only for its estimated next call.

## Confidence and channels

A valid record can be overridden to human review by low confidence, injection, degraded processing, or its own `needs_human_review=true`.

## Enterprise relevance

These controls reduce PII leakage, side-effect risk, silent hallucinations, and provider outages, but they are compact teaching implementations rather than a complete security/compliance system.

---

# PART 8 — Cost Tracking and Observability

## What is a token?

A token is a provider-billed unit of text. For chat/embedding/vision, the provider adapter reads usage values when available. Demo fake providers estimate text tokens as `len(text) // 4`, and vision uses a synthetic 700 image tokens. These are not real vendor usage measurements.

## Input and output usage

`Usage` contains:

- `input_tokens`;
- `output_tokens`;
- `audio_seconds`.

- Chat and vision output usage come from provider usage fields in real adapters.
- Embedding uses `prompt_tokens`.
- Whisper uses measured WAV duration or a fallback estimate.

## Cost calculation

For a call:

$$\text{cost}=\frac{input}{10^6}P_{in}+\frac{output}{10^6}P_{out}+\frac{audio\ seconds}{60}P_{audio/min}$$

`mmrag/pricing.py` applies the model price. `record_paid_call()` commits the cost to the ticket budget and appends a `CostEvent`.

## Price source

`PricingTable.from_file(PRICING_PATH)` loads JSON. The only shipped file is `config/pricing.example.json`; every demo price is explicitly fake. Real prices are not in the repository.

## Placeholder purpose

The placeholders allow demo pipeline and dashboard behavior without network/API keys. They are synthetic accounting signals, not vendor billing estimates.

## Missing model behavior

- unknown model + `default`: use default, set `estimated_price=true`;
- unknown model + no default: `record_paid_call()` records cost `0.0` and `estimated_price=true`;
- extraction estimate: unknown-model precheck is skipped, as `_can_estimate()` catches pricing errors.

## Cost ledger

`CostLedger` holds:

- append-only events keyed by ticket ID;
- one ticket summary per finished ticket;
- bounded in-memory retention `LEDGER_MAX_TICKET`, default 5,000;
- oldest-ticket eviction, including its events.

It is not a database and cannot survive a process restart.

## Stage-level attribution

Stages are `vision`, `stt`, `embedding`, `extraction`, and `repair`. Channels are `text`, `voice`, `image`, or `shared`. Shared is used for embedding/extraction.

## Individual ticket cost

Each `_finish()` call sums ledger events for that ID and writes stage breakdown. `TicketResult.cost_usd` is the rounded event sum.

## Latency

- channel/provider calls track provider wrapper latency;
- the pipeline tracks wall-clock time from start to `_finish()`;
- metrics compute p50/p95 end-to-end latency;
- provider/ledger events retain per-call latency.

## Metrics API

`GET /api/metrics` returns tickets, status counts, review rate, cost averages/p95, p50/p95 latency, stage/channel cost, token/audio totals, estimated share, cost series, recent tickets, reliability counters, KB stats, rejected count, and budget.

## Illustrative numerical example

Assume placeholder pricing is real only for the example:

- demo embedder: 100 input tokens × $0.10/M = $0.000010;
- demo chat extraction: 800 input × $1/M + 200 output × $3/M = $0.001400;
- demo vision: 700 input × $1/M + 100 output × $3/M = $0.001000;
- fake STT: 1 minute × $0.006/min = $0.006000.

The illustrative combined ticket cost would be:

$$0.000010 + 0.001400 + 0.001000 + 0.006000 = \$0.008410$$

This is not an actual observed real-ticket cost. The repository's actual demo golden run varied around roughly $0.000931–$0.002139 per ticket.

---

# PART 9 — Status and Error Handling

## Status meanings

| Status | HTTP | Meaning | Record |
|---|---:|---|---|
| `ok` | 200 | Valid record, no review trigger | present |
| `needs_human_review` | 200 | Valid record requiring review, or extraction failed/no record | present or `null` |
| `failed` | 502 | No usable evidence or chat extraction/provider failure | usually `null` |
| `rejected` | 422 | Invalid/empty input or every image/media input invalid and no text | `null` |

## Decision table

| Situation | Status | Flags/problems likely |
|---|---|---|
| empty text and no image/audio | `rejected` | no input problem |
| whitespace-only text | `rejected` | no input problem |
| only invalid image/audio | `rejected` if no text | media input rejected, no ledger summary |
| valid text, bad image | `needs_human_review` | `degraded`, image problem |
| valid text + voice outage | `needs_human_review` | `degraded`, voice unavailable |
| voice outage and no other evidence | `failed` | `no_usable_evidence` |
| retrieval unavailable | `needs_human_review` | `retrieval_unavailable`, `degraded` |
| low confidence below threshold | `needs_human_review` | `low_confidence` |
| injection phrase in text/voice/image | `needs_human_review` | `injection_flagged` |
| chat outage | `failed` | `provider_unavailable` |
| invalid output and repair fails | `needs_human_review` | `extraction_failed` |
| extraction estimate exceeds per-ticket budget | `needs_human_review` | `budget_exceeded` |
| valid result, confidence and no flags | `ok` | no review flag |

### Invalid input vs provider outage

- Invalid input is local and costs nothing; it is `rejected`.
- Provider outage can occur after an image/STT/embedding call, and failed provider evidence can produce `degraded`, `failed`, or `needs_human_review` depending on remaining evidence.

### Low confidence vs injection vs degraded

- Low confidence is based on the extraction JSON and threshold.
- Injection is a regex security flag.
- Degraded means evidence is incomplete or retrieval unavailable.

These triggers are deliberately independent and can combine.

---

# PART 10 — File-by-File Study Guide

## Execution order

### 1. `mmrag/main.py`

- **Responsibility:** FastAPI factory, lifespan startup, routes, WebSocket.
- **Important symbols:** `create_app`, `/tickets`, `/ws/voice`, `/dashboard`, `/api/metrics`, `/api/tickets`, `/health`.
- **Input:** Settings or environment.
- **Output:** FastAPI app and HTTP/WS responses.
- **Calls:** `Settings.from_env`, `build_engine`, `TicketAPI`, `VoiceStreamSession`, dashboard HTML.
- **Study before next:** route status handling and lifecycle.

### 2. `mmrag/api.py`

- **Responsibility:** framework-agnostic request handlers and serialization.
- **Important symbols:** `TicketAPI`, `result_to_dict`, `STATUS_TO_HTTP`.
- **Input:** text/image/audio bytes or pipeline.
- **Output:** JSON dictionaries and metrics/ticket summaries.
- **Calls:** `TicketPipeline.process`, `compute_metrics`, `CostLedger`, `KnowledgeIndex.stats`.

### 3. `mmrag/schemas.py`

- **Responsibility:** shared dataclasses, enums, channels, usage, results.
- **Important symbols:** `Usage`, `TicketRecord`, `RetrievedRef`, `TicketResult`, `ExtractionValidationError`.
- **Study before next:** every field and status drives downstream code.

### 4. `mmrag/bootstrap.py`

- **Responsibility:** composition root.
- **Important symbols:** `Engine`, `build_engine`.
- **Wires:** settings → providers → resilience → channels/index/extractor/pipeline/API.
- **Also:** loads KB and pricing once per engine.

### 5. `mmrag/config.py`

- **Responsibility:** environment parsing and fail-fast settings.
- **Important symbols:** `_env_*`, `Settings`, `Settings.validate`.
- **Important fact:** real mode requires router and OpenAI keys.

### 6. `mmrag/pipeline.py`

- **Responsibility:** full ticket orchestration and partial-failure policy.
- **Important symbols:** `TicketInput`, `TicketPipeline.process`, `_run_image`, `_run_voice`, `_finish`.
- **Flow:** validate → channel processing → evidence/query → retrieval → extraction → gate.

### 7. `mmrag/ingest/image.py`

- **Responsibility:** image validation, preprocessing, VLM parsing, PII/injection processing.
- **Important symbols:** `sniff_image_mime`, `preprocess_image`, `to_data_url`, `ImageChannel`.

### 8. `mmrag/ingest/voice.py`

- **Responsibility:** energy VAD, endpointing, STT channel.
- **Important symbols:** `VADConfig`, `VoiceStreamSession`, `VoiceTranscript`, `VoiceChannel`.

### 9. `mmrag/security.py`

- **Responsibility:** regex PII and injection defenses and prompt delimiters.
- **Important fact:** pattern matching is not a complete security guarantee.

### 10. `mmrag/rag/chunking.py`

- **Responsibility:** heading-aware text chunking with overlap.
- **Important symbols:** `TextChunk`, `chunk_markdown`.

### 11. `mmrag/rag/index.py`

- **Responsibility:** in-memory vectors, BM25, RRF, and hybrid search.
- **Important symbols:** `LexicalIndex`, `rrf_fuse`, `KnowledgeIndex`.
- **Important fact:** embedding vectors are not persisted.

### 12. `mmrag/rag/kb_loader.py`

- **Responsibility:** discover and index supported KB files.
- **Important symbols:** `load_knowledge_base`, `LoadStats`, `KB_CAPTION_INSTRUCTION`.
- **Calls:** `KnowledgeIndex`, image preprocessing, vision captioning.

### 13. `mmrag/extraction.py`

- **Responsibility:** prompt construction, JSON repair loop, schema/grounding validation.
- **Important symbols:** `SYSTEM_PROMPT`, `build_user_prompt`, `validate_ticket_json`, `StructuredExtractor`.

### 14. `mmrag/providers/base.py`

- **Responsibility:** provider protocols and result types.

### 15. `mmrag/providers/factory.py`

- **Responsibility:** switch deterministic fake or real provider implementations.

### 16. `mmrag/providers/fakes.py`

- **Responsibility:** demo-only deterministic stand-ins.
- **Important:** fake output is rule/canned, not model quality.

### 17. `mmrag/providers/openai_compat.py`

- **Responsibility:** only OpenAI-compatible wire adapters.
- **Important:** chat/vision/embedding use OpenRouter client, STT uses separate OpenAI client.

### 18. `mmrag/providers/gateway.py`

- **Responsibility:** timeout/retry/fallback wrappers and counters.
- **Note:** embeddings receive only one candidate.

### 19. `mmrag/pricing.py`

- **Responsibility:** load prices and calculate usage cost.

### 20. `mmrag/budget.py`

- **Responsibility:** per-ticket pre-call budget.

### 21. `mmrag/accounting.py`

- **Responsibility:** central paid-call accounting.

### 22. `mmrag/ledger.py`

- **Responsibility:** in-memory event and ticket summary storage.

### 23. `mmrag/metrics.py`

- **Responsibility:** aggregate metrics and percentiles.

### 24. `mmrag/dashboard.py`

- **Responsibility:** self-contained HTML/JS dashboard polling `/api/metrics` every 2 seconds.
- **Security:** uses DOM text APIs rather than `innerHTML`.

### 25. `mmrag/audio_utils.py`

- **Responsibility:** PCM helpers, RMS, WAV wrapping, duration estimation.

### 26. `mmrag/demo_media.py`

- **Responsibility:** synthetic PNG and PCM generation used by demo/eval/tests.

### 27. `mmrag/jsonutil.py` and `mmrag/evaluation.py`

- JSON first-object extraction and golden field scoring.

## Scripts

- `scripts/run_eval.py`: builds engine and scores `data/golden_tickets.json`; in demo mode reports rule-based plumbing quality, not model quality.
- `scripts/simulate_traffic.py`: sends mixed fake tickets to a running server.

## Data

- `data/knowledge_base/`: five Markdown guides and one captioned PNG.
- `data/golden_tickets.json`: 14 demo/golden entries, including 12 text and 2 demo-only multimodal entries.

## Configuration

- `.env.example`: environment configuration template.
- `config/pricing.example.json`: fake placeholder prices.
- `Dockerfile`: Python 3.12 container, dependencies, demo default, uvicorn startup.
- `requirements.txt`: FastAPI/Uvicorn/multipart/OpenAI/Pillow/httpx/pytest.
- `pytest.ini`: test path `tests/`.

## Tests

| Test file | What is verified | Provider type |
|---|---|---|
| `test_core_units.py` | settings/pricing/budget/ledger/security/JSON helpers | stdlib/fakes |
| `test_rag.py` | chunking/BM25/RRF/hybrid retrieval/KB loader | `FakeEmbedder` |
| `test_extraction.py` | schema, grounding, repair, budget, outage | scripted chat double |
| `test_image.py` | format/preprocess/VLM parsing/PII/injection | fake/stub vision |
| `test_audio_voice.py` | PCM/VAD/STT behavior | `FakeSTT` |
| `test_pipeline.py` | end-to-end orchestration/status/cost/partial failure | demo providers + injected failures |
| `test_providers.py` | retries/fallback/adapters/request shape | fake SDK classes |
| `test_api_dashboard_eval.py` | API shape, metrics, dashboard, live voice, golden eval | demo pipeline; FastAPI compile only |

The FastAPI module compiles in tests but the test suite does not start a live ASGI server. Real provider network calls are not tested.

## Recommended reading order

- [ ] `README.md`
- [ ] `mmrag/schemas.py`
- [ ] `mmrag/config.py`
- [ ] `mmrag/main.py`
- [ ] `mmrag/api.py`
- [ ] `mmrag/bootstrap.py`
- [ ] `mmrag/pipeline.py`
- [ ] `mmrag/security.py`
- [ ] `mmrag/ingest/image.py`
- [ ] `mmrag/ingest/voice.py`
- [ ] `data/knowledge_base/`
- [ ] `mmrag/rag/chunking.py`
- [ ] `mmrag/rag/index.py`
- [ ] `mmrag/rag/kb_loader.py`
- [ ] `mmrag/extraction.py`
- [ ] `mmrag/providers/base.py`, `fakes.py`, `factory.py`, `gateway.py`
- [ ] `mmrag/providers/openai_compat.py`
- [ ] `mmrag/pricing.py`, `budget.py`, `accounting.py`, `ledger.py`, `metrics.py`
- [ ] `mmrag/dashboard.py`
- [ ] `scripts/run_eval.py`, `scripts/simulate_traffic.py`
- [ ] relevant test files

---

# PART 11 — Running and Testing the Application

## Install dependencies

```powershell
pip install -r requirements.txt
```

Installs FastAPI, Uvicorn, multipart support, OpenAI SDK, Pillow, httpx, and pytest.

## Create environment file

```powershell
cp .env.example .env
```

In PowerShell, `cp` aliases `Copy-Item`. The application reads process environment variables via `os.environ`; it does not itself load `.env`. Export variables explicitly or use a process manager/container configuration.

## Run evaluation

```powershell
python scripts/run_eval.py
```

It builds the engine, loads the KB, processes golden tickets, and prints field accuracy and metrics. In demo mode it was observed in this repository at 85.7% overall accuracy with the fake rule provider, passing the 50% default. This validates plumbing and is not model quality.

## Run tests

```powershell
python -m pytest -q
```

Actual verification in this session: **100 tests passed**.

## Start FastAPI

```powershell
$env:DEMO_MODE="1"
uvicorn mmrag.main:create_app --factory --port 8000
```

Startup calls `build_engine()` and loads/indexes the KB, rebuilds embeddings, and loads pricing.

## Simulate traffic

In a second shell:

```powershell
python scripts/simulate_traffic.py
```

Use `--count`, `--interval`, `--url`, and `--golden` if needed.

## Endpoints

| Endpoint | Method | Input | Output |
|---|---|---|---|
| `/health` | GET | none | status, mode, KB chunk count |
| `/dashboard` | GET | none | self-contained dashboard HTML |
| `/api/metrics` | GET | none | aggregated metrics JSON |
| `/api/tickets?limit=20` | GET | limit 1–200 | newest recent ticket summaries |
| `/tickets` | POST | multipart `text`, `image`, `audio` | `TicketResult`-derived JSON, status-derived HTTP code |
| `/ws/voice` | WebSocket | binary PCM16 and text `end` | JSON ticket result per utterance |

### Text example

```powershell
curl.exe -F "text=My order ORD-1042 arrived cracked. I want a refund." http://localhost:8000/tickets
```

### Image example

```powershell
curl.exe -F "text=Please inspect this screenshot." -F "image=@photo.png" http://localhost:8000/tickets
```

### Text + voice example

```powershell
curl.exe -F "text=Please help with the attached voicemail." -F "audio=@call.wav" http://localhost:8000/tickets
```

### Dashboard

Open `http://localhost:8000/dashboard`; it polls `/api/metrics` every two seconds.

### Recent responses

- `GET /api/tickets` gives summaries only, not full extracted records or retrieved chunks.
- Full individual response data is returned by `POST /tickets` or WebSocket.
- Rejections/failed tickets are not summarized as ticket ledger entries for some paths; rejections are counted separately.

## Identifying errors

- `422`: invalid input/rejected;
- `502`: failed/provider unavailable;
- `/api/metrics.reliability.failures`: provider failures;
- result `problems`: channel/provider/validation details;
- result `flags`: `degraded`, `injection_flagged`, `pii_redacted`, `low_confidence`, `retrieval_unavailable`, etc.

---

# PART 12 — Known Limitations and Production Readiness

## 1. Implemented and verified

- core ticket orchestration;
- hybrid text and image-caption retrieval;
- BM25 and RRF;
- PII/injection defenses;
- image preprocessing and VAD unit behavior;
- schema/grounding validation and one repair;
- budget/ledger/metrics/dashboard logic;
- demo providers;
- 100 automated tests.

## 2. Implemented but only tested with mocks

- real OpenAI-compatible chat adapter;
- real vision adapter;
- embedding adapter;
- Whisper STT adapter;
- retry/fallback gateway with fake candidates;
- FastAPI route adapter compile behavior.

The actual external provider SDK calls and FastAPI server have not been executed by repository tests.

## 3. Implemented but not executed

- live Uvicorn server in this workspace was not started for this study;
- live real-provider calls;
- real image/voice provider quality;
- real dashboard browser session;
- actual external pricing against provider billing.

## 4. Partially implemented

- **FastAPI:** exists but only compile-tested in the suite.
- **WebSocket voice:** VAD and ticket submission exist; no neural VAD/barge-in/semantic turn detection.
- **Voice STT:** batch-oriented Whisper-style upload, not true streaming STT.
- **Image:** OCR-like behavior depends entirely on VLM; no dedicated OCR.
- **PII:** regex-only, no NER/document-level PII.
- **Injection:** regex-only, not an ML defense.
- **Evaluation:** exact-match field scoring, limited golden set.
- **Budget:** chat estimate is pre-call; completed media calls commit actual cost after use.

## 5. Not implemented

- durable Postgres or other ticket storage;
- pgvector/Qdrant/Pinecone vector persistence;
- authentication/authorization;
- per-user/multi-tenant isolation;
- encrypted secrets management;
- OpenTelemetry/central logs;
- outbound action execution;
- human-review queue backend;
- real neural VAD;
- true streaming STT;
- PDF ingestion;
- general NER PII;
- robust prompt-injection classifier;
- semantic fact grounding beyond citation/order checks;
- provider-native structured output guarantees.

## 6. Production improvements

- persist index and vectors with model/version metadata;
- durable ledger/events and tickets;
- red-team injection tests and stronger classifiers;
- secret manager and TLS/auth/RBAC;
- OpenTelemetry, request tracing, alerts;
- async queue and worker scaling;
- quotas/circuit breakers/idempotency;
- real pricing pipeline and billing reconciliation;
- larger evaluation set and human-quality labels;
- endpointing model/semantic turn detection;
- dedicated OCR and document ingestion;
- container health/readiness and migrations;
- privacy retention policy and audit controls.

## In-memory storage

KB, vectors, BM25, and ledger reset on restart. `ledger_max_tickets=5000` bounds memory. Production would need durable stores.

## Deployment

`Dockerfile` starts demo mode on port 8000. It can package the application, but no Kubernetes, IaC, TLS, database, autoscaling, or secrets solution is included.

## Overall verdict

**The project is an implemented capstone/demo architecture, not a fully verified production service.** Demo mode is complete for local/evaluation use. Real provider mode needs key/model/pricing validation and operational work.

---

# PART 13 — Complete End-to-End Example

Use this ticket:

- text: “My laptop is showing a Wi-Fi authentication error.”
- image: screenshot showing `Wi-Fi Authentication Failed` and `Error 0x80070005`;
- voice: “The laptop cannot connect, and saved credentials are not working.”

## Stage 1 — HTTP ingress

**Input:** FastAPI receives text form, PNG image, and WAV audio.  
**Processing:** `/tickets` reads bytes and calls `TicketAPI.submit()`.  
**Output:** `TicketInput(text=..., image=bytes, audio=bytes, filename=..., mime=...)`.  
**Why:** route is thin and pipeline logic stays framework-independent.

## Stage 2 — Text evidence

**Input:** typed text.  
**Processing:** `.strip()`, injection scan, PII redaction.  
**Actual/illustrative output:** `My laptop is showing a Wi-Fi authentication error.`

## Stage 3 — Image preprocessing and vision

**Input:** raw PNG.  
**Processing:** magic-byte check; Pillow orientation/downscale/re-encode; convert to data URL.  
**Illustrative VLM output:**

```json
{
  "description": "A laptop displays a Wi-Fi authentication failure dialog.",
  "visible_text": "Wi-Fi Authentication Failed Error 0x80070005",
  "entities": {"order_id": null, "error_code": "0x80070005", "product": "laptop"}
}
```

This output is illustrative. The actual repository fake vision does not produce this screenshot scenario; it produces one of four canned scenarios. With real mode, the provider may output different JSON/text.

**Security:** visible text and description are injection-scanned and PII-redacted.  
**Next:** evidence object receives `image_text`.

## Stage 4 — Voice transcription

**Input:** WAV recording.  
**Processing:** duration, STT call, redaction, injection scan.  
**Illustrative STT result:** “The laptop cannot connect, and saved credentials are not working.”  
**Why:** expands evidence and supplies customer intent not fully visible in the screenshot.

In demo mode, a text-like audio payload is transcribed as printable text or a canned transcript; it is not real speech recognition.

## Stage 5 — Channel state

**Channels used:** `text`, `image`, `voice`.  
**Flags:** none if no PII/injection/degradation/low confidence.  
**Costs:** STT and vision events are created before retrieval.

## Stage 6 — Combined evidence/query

**Illustrative query:**

```text
My laptop is showing a Wi-Fi authentication error. Wi-Fi Authentication Failed Error 0x80070005 A laptop displays... The laptop cannot connect, and saved credentials are not working.
```

The implementation removes PII and joins four components, limited to 1,500 characters. It may include transcript twice indirectly as visible evidence and description.

## Stage 7 — RAG

**Actual KB possibility:** `troubleshooting_activation.md` contains a Wi-Fi/router troubleshooting section. It is not guaranteed to rank first, but it is a relevant actual chunk.

Illustrative top chunk:

```text
Chunk ID: kb:troubleshooting_activation.md#3
Source: troubleshooting_activation.md
Section: Wi-Fi and router connectivity
Modality: text
Text: For intermittent Wi-Fi drops, ask the customer to restart the router,
check the status LEDs, and move to the 5 GHz band. Persistent drops after
firmware update should be escalated.
```

Dense retrieval searches the query vector against text chunk vectors. BM25 searches exact terms like `Wi-Fi`, `authentication`, and `0x80070005`. RRF ranks agreement and returns top `TOP_K`.

## Stage 8 — Structured extraction

The extractor’s chat prompt includes all three untrusted evidence blocks and `<knowledge_context>`. The chat model responds with schema JSON; this example is illustrative:

```json
{
  "category": "technical_issue",
  "urgency": "normal",
  "customer_sentiment": "negative",
  "requested_resolution": "information",
  "issue_summary": "Laptop reports a Wi-Fi authentication error and saved credentials are not working.",
  "order_id": null,
  "amount_mentioned": null,
  "evidence_modalities": ["text", "voice", "image"],
  "citations": ["kb:troubleshooting_activation.md#3"],
  "confidence": 0.78,
  "needs_human_review": false
}
```

## Stage 9 — Validation

Code checks:

- category/urgency/sentiment/resolution values;
- summary length;
- null order ID accepted;
- modalities are all provided;
- citation is actually retrieved;
- confidence is within 0–1;
- review field is Boolean.

If invalid, it feeds exact problems to a repair model call. If repair fails, no record is silently accepted.

## Stage 10 — Status

If no injection/degraded/low-confidence trigger exists, status is `ok` and HTTP 200. A real `0x80070005` screenshot could instead reflect activation policy; but this example asks about Wi-Fi and should not be linked to activation KB just because the illustrative code includes it.

## Stage 11 — Cost attribution

Illustrative stages:

- `vision` / `image`;
- `stt` / `voice`;
- `embedding` / `shared`;
- `extraction` / `shared`.

The pipeline totals these events and `_finish()` adds ticket and latency summary.

## Stage 12 — HTTP response

The response includes ticket ID, status, record, channel list, compact retrieved references, total cost, breakdown, latency, flags, problems, and estimated-price state. The `/dashboard` and `/api/metrics` read the ledger; it does not expose chunk text or raw ticket evidence.

---

# PART 14 — Learning Checkpoints

## 1. What problem does the application solve?

**Good answer:** It converts typed, image, and audio support evidence into a redacted, retrieved, schema-validated ticket record and tracks cost, with explicit review/outage behavior. It does not execute support actions.

## 2. What exactly is stored in the KB?

**Good answer:** Five Markdown support documents and one PNG with a sidecar caption. Markdown is chunked by heading/paragraph; the image is indexed as one caption chunk. No PDFs or raw image vectors are persisted.

## 3. What exactly does RAG retrieve?

**Good answer:** Top text chunks or image-caption chunks, as `RetrievedChunk` objects. It does not retrieve final answers or raw images.

## 4. Why both BM25 and vector search?

**Good answer:** Dense retrieval handles semantic similarity; BM25 handles exact identifiers/error codes. RRF combines ranks without mixing incompatible score scales.

## 5. What does RRF do?

**Good answer:** Adds reciprocal rank contributions for each chunk found in dense/BM25 rankings, with rank constant 60, and returns ranked IDs. Agreement can promote a chunk.

## 6. How do modalities become evidence?

**Good answer:** Text is trimmed/redacted; images are preprocessed and described/transcribed by VLM; voice is VAD-endpointed and transcribed. The outputs become PII-safe untrusted evidence blocks.

## 7. How does the LLM use retrieved context?

**Good answer:** It receives evidence and `<knowledge_context>` and returns JSON for category, urgency, resolution, summary, confidence, modalities, and citations. Retrieved text grounds but does not execute policy.

## 8. How is JSON generated and validated?

**Good answer:** The chat prompt instructs JSON; tolerant parsing extracts the first object; deterministic code validates required keys/enums/length/ranges/order/citations/modalities. One repair retry is allowed.

## 9. How is grounding verified?

**Good answer:** Order IDs must match and appear in evidence. Citations must belong to retrieved chunks. Modalities must correspond to actual supplied channels.

## 10. When is human review triggered?

**Good answer:** Low confidence, injection detection, degraded or ungrounded evidence, model review flag, or extraction failure no record.

## 11. How does demo mode work?

**Good answer:** `build_providers()` swaps every provider for deterministic fakes. Cost, accuracy, and model behavior are synthetic/plumbing demonstrations.

## 12. What is needed for real providers?

**Good answer:** `DEMO_MODE=0`, OpenRouter key/base URL, chat/vision models, OpenAI key/base URL, Whisper model, real pricing file, and installed dependencies. Real model slugs and network behavior must be verified.

## 13. How is cost calculated?

**Good answer:** Usage is multiplied by per-million token prices or per-minute audio price, committed to a ticket budget, and appended as stage/channel ledger events.

## 14. How does FastAPI flow work?

**Good answer:** `/tickets` reads multipart fields, `TicketAPI` constructs `TicketInput`, `TicketPipeline` processes channels/RAG/extraction, and `result_to_dict` maps status to HTTP JSON.

## 15. What must change for production?

**Good answer:** durable KB/vector and ledger storage, auth/RBAC, real secret and observability infrastructure, stronger PII/injection defenses, neural VAD/streaming STT, real evaluation and billing, resilience and deployment automation.

---

# Verification Summary

- Repository test suite: `100 passed` using `python -m pytest -q`.
- Demo evaluation: 14 tickets, 85.7% overall field accuracy, default 50% pass floor.
- Demo evaluation reported synthetic average cost around `$0.001144` per ticket and p95 latency `9 ms` in this run.
- Real provider execution: **Not verified from the current codebase**.
- Live FastAPI server execution: **Not verified from the current codebase**.
- Production deployment behavior: **Not verified from the current codebase**.
