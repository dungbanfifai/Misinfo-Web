# RAG Evidence Check (rag_system)

This package checks a news claim against a small library of trusted documents about misinformation. It finds the
passages closest in meaning to the claim and, when an NVIDIA GPU is available, asks the **Qwen2.5-1.5B-Instruct**
language model whether those passages support or contradict the claim.

The back end calls it through `POST /verify` (see the main README). It can also be run on its own, as below.

---

## 1. How a claim is checked

```text
                         [Input: a news claim, in English]
                                       │
                                       ▼
        ┌────────────────────────────────────────────────────────────┐
        │ Step 1: Scope guardrail (check_scope_guardrail)            │
        │ Regular expressions catch maths, coding, homework, trivia  │
        └────────────────────────────────────────────────────────────┘
                     │                                   │
               (out of scope)                       (news claim)
                     │                                   │
                     ▼                                   ▼
              [Refused at once]     ┌────────────────────────────────────────┐
                                    │ Step 2: Document search                │
                                    │ (search_local_vector)                  │
                                    │ all-MiniLM-L6-v2 embeddings, cosine    │
                                    │ distance to 1,154 passages, top 2      │
                                    └────────────────────────────────────────┘
                                                      │
                                  ┌───────────────────┴───────────────────┐
                        (distance <= 0.60)                       (distance > 0.60)
                        [close evidence]                         [no close evidence]
                                  │                                       │
                                  ▼                                       ▼
        ┌──────────────────────────────────────────┐          [UNVERIFIED at once,
        │ Step 3: Verdict (generate_qwen_reasoning)│           LLM not called]
        │ Qwen2.5-1.5B-Instruct, chat prompt:      │
        │ claim + passages -> verdict + reasons    │
        │ (LLM off: passages only, no verdict)     │
        └──────────────────────────────────────────┘
                                  │
                                  ▼
            [Verdict: REAL NEWS / FAKE NEWS / UNVERIFIED, reasoning, source passages]
```

1. **Scope guardrail:** refuses questions that are not news claims (in English or Vietnamese), before any model runs.
2. **Document search:** the claim is turned into a vector with `sentence-transformers/all-MiniLM-L6-v2` and
   compared with every passage in the index. Passages with a cosine distance of **0.60** or less count as evidence.
   The threshold was tuned on test claims: related claims scored 0.30–0.52, unrelated ones 0.71–0.82.
3. **No evidence:** if no passage is close enough, the answer is `[UNVERIFIED]` straight away. There is no web
   search: only the trusted documents are used, so the system cannot pick up unreliable sources.
4. **Verdict:** the claim and the passages go to Qwen in its chat format. The instructions ask for English only and a
   fixed answer: `Verdict: [REAL NEWS]`, `[FAKE NEWS]` or `[UNVERIFIED]`, then 2–4 sentences of reasoning based
   only on the passages. Answers are deterministic (`do_sample=False`): the same claim gives the same verdict.
5. **LLM off or failing:** the passages are returned without a verdict ("evidence only"), rather than a guess.

---

## 2. Files

```text
rag/
├── rag_system/
│   ├── __init__.py                 package exports (loaded lazily)
│   ├── agent_controller.py         verify_news(): guardrail, document search and Qwen verdict
│   ├── ingest.py                   reads the PDFs, splits them into passages, builds the search index
│   └── standalone_agentic_rag_engine_guide.md   this guide
├── docs_pdf/                       the six trusted documents
└── chroma_vault/                   the search index (local_vector_index.pkl: passages and their embeddings)
```

### The documents

| File | Topic |
|---|---|
| `MisconceptionsandmythsaboutCOVID-19.pdf` | COVID-19 myths |
| `climate_disinformation_handbook_en.pdf` | Climate change disinformation |
| `handbook-on-disinformation-ai-and-synthetic-media.pdf` | AI-generated and synthetic media |
| `02_A_Guide_for_Scientists_to_Identify_and_Address_Misinformation.pdf` | Identifying and answering misinformation |
| `265552eng.pdf` | UNESCO publication on information integrity |
| `verified_factcheck_reference_compendium.pdf` | Short fact-check summaries written by the team (not an official publication), e.g. lemon water and COVID-19 |

---

## 3. Hardware and the LLM switch

| Computer | What happens | Memory |
|---|---|---|
| NVIDIA GPU + CUDA build of PyTorch + `bitsandbytes` | Qwen runs on the GPU in 4-bit (NF4) form and gives verdicts, in about 1–15 s | ~1.5 GB of video memory |
| No GPU | Evidence only: the passages are returned without a verdict | No LLM loaded |

The switch is the environment variable `LOAD_REMOTE_QWEN`: `1` loads Qwen, anything else keeps it off. The back end
sets it automatically (`1` when PyTorch can see a GPU). On CPU, Qwen would load in float32 (about 7 GB of RAM;
bfloat16 is several times slower on laptop CPUs), which is too heavy next to the rest of the back end on a 16 GB laptop.

`QWEN_BASE_MODEL_ID` chooses another model, e.g. `Qwen/Qwen2.5-0.5B-Instruct`. It is lighter, but in testing it
labelled every claim with evidence as fake, so the 1.5B is the default.

---

## 4. Running it on its own

Run these from the `rag/` folder, in the back end's Python environment.

**Rebuild the index** (only after adding or changing PDFs in `docs_pdf/`):

```bash
python -m rag_system.ingest
```

It should report six PDFs, about 1,154 passages, and `Encoding chunks with SentenceTransformer`. If it says TF-IDF
instead, `sentence-transformers` is not installed in this environment. Do not install `chromadb`: the code would then
look for a ChromaDB collection instead of `local_vector_index.pkl`.

**Run the three built-in examples:**

```bash
python -m rag_system.agent_controller
```

| # | Claim | Expected |
|---|---|---|
| 1 | A maths question | Refused by the scope guardrail |
| 2 | Lemon water and baking soda kill the coronavirus | `[FAKE NEWS]` (with the LLM on), evidence from the fact-check compendium |
| 3 | SJC gold prices rose to 150 million dong | `[UNVERIFIED]` at once: no document covers it |

---

## 5. Using it from Python

```python
from rag_system.agent_controller import verify_news

result = verify_news("Drinking warm water with lemon and baking soda can kill the coronavirus.")
print(result["conclusion"])
```

`verify_news()` returns:

```json
{
  "query": "the claim",
  "in_scope": true,
  "source_used": "ChromaDB Local Knowledge Base | No matching evidence | Scope Guardrail",
  "best_local_distance": 0.3985,
  "context": "the passages given to the LLM, with source and page",
  "evidence": [{"text": "...", "source": "file.pdf", "page": 5, "distance": 0.3985}],
  "conclusion": "Verdict: [FAKE NEWS]\nReasoning: ...",
  "answered_by": "qwen | evidence_only | none"
}
```

---

## 6. Test results and limitations

On 16 test claims with the LLM on the GPU, 15 gave the expected result: 4 of 4 myths were labelled fake, 3 of 3 claims
outside the documents unverified, 4 of 4 invalid inputs refused, and 4 of 5 true or reversed claims (such as
"5G networks do **not** spread the coronavirus") real.

- It only knows what the six documents cover; everything else is `[UNVERIFIED]`.
- The verdict comes from a small LLM and can be wrong (in testing, "false information spreads faster on social
  media" was labelled fake), so the passages are always shown for the user to check.
- English claims only: the search model and the prompt are English, and the back end rejects other languages.
- The earlier design (a LoRA adapter, a few-shot example file, DuckDuckGo web search and Vietnamese labels) was
  replaced: no adapter was trained, the web results could be unreliable, and mixed labels confused the model.
