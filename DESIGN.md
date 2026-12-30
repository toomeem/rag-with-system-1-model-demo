# S1 Models in RAG: GTA VI Demo Design

A local Python project that measures what small, fast system 1 (S1) models add to a RAG pipeline, using a knowledge base
about Grand Theft Auto VI. S1 is used in three places: repairing bad chunks during ingestion, filtering retrieved
chunks, and routing each question to a cheap or an expensive generator. Each use has an on/off switch. The S1 model is a
decision model: it does not write text, it answers yes/no and multiple-choice questions about an input with a
probability for each answer. Code turns those answers into actions. The same questions run through every configuration,
and the result is a table of metrics per study plus a live side-by-side demo for the team.

> **The headline the demo is built to answer:** On questions about GTA VI that the models can't answer from memory, how much quality does the all-S1 pipeline keep or gain compared with a strong always-large pipeline, and how much cheaper is it per question? Also: can a cheap model with S1 helpers match the frontier model?

---

## Topic: Grand Theft Auto VI

### Why it fits
- Released worldwide on November 19, 2026, so post-launch details (missions, map locations, vehicles, weapons, activities, collectibles, mechanics) postdate every current model's training data. Retrieval is the only way to answer them.
- Fan wikis and guide sites are messy HTML: infobox tables, heavy navigation, ad slots, spoiler boxes, long list pages. That gives chunk repair real problems to fix.
- Lots of pages with similar names (Vice City appears in older games too), which gives the filter real distractors to drop.
- A fun topic for a team demo, and easy for anyone to ask live questions about.

### What the models may already know
- Pre-release coverage is likely in training data: setting (Leonida, Vice City), the two protagonists, trailers, delays and platforms.
- Rumors and 2022 leak coverage are also likely known and are often wrong. Questions should target confirmed post-launch facts.
- Model knowledge cutoffs vary, so the contamination check below measures what each model knows rather than assuming.

### Contamination check (study 0)
- Run every reviewed question closed-book (no retrieval) through `gen_small` and `gen_large`, and judge the answers.
- Questions either model answers correctly are marked `known_closed_book`. The headline uses only unknown questions; known ones are reported separately.
- The closed-book accuracy becomes the opening slide: frontier models fail on these questions without RAG.
- Watch for confident made-up answers in the closed-book runs. They make good demo moments.

---

## Pipeline

S1 steps are marked with **[S1]**; each is behind a switch.

**Ingestion (builds the single index)**

```
Snapshot (crawl once) → Dedupe pages → Extract → Chunk (heading-aware) → Dedupe chunks → Heuristic QC
  → Judge + repair [S1, switch: ingest_s1] → Enrich [S1, switch: ingest_s1] → Embed + index (OpenAI)
```

**Query (run once per question per arm)**

```
Route [S1, switch: routing] → Hybrid retrieve → Rerank (hosted API)
  → Filter [S1, switch: filter] → Context build → Generate (small / large)
```

---

## Experiments

Each study changes one S1 step and holds the rest fixed. An "arm" is one pipeline configuration. There is one vector index. Ingestion S1 (repair + contextual headers) is a build-time setting: run the arms that need it off, rebuild with it on, then run the rest. Every result records which build it ran on.

| Study | Arms | Held fixed | Shows |
|---|---|---|---|
| 0. Closed book | `gen_small` and `gen_large` with no retrieval | Question set | Which questions need RAG; sets `known_closed_book` |
| 1. Filter | Rerank top 12 only vs rerank + S1 filter | Index without ingestion S1; always `gen_small` | Cleaner context (fewer older-game distractors), fewer generator tokens, and whether answers improve |
| 2. Routing | Always small · always large · random (same share sent to large as S1) · S1 router · oracle | Index without ingestion S1; filter on | Whether S1 picks the right questions to escalate, rather than just saving money |
| 3. Chunk repair | The same arm run on the index without ingestion S1, then on the rebuilt index with it | No filter; always `gen_small` | Whether S1-repaired and enriched chunks are found more often and give better answers |
| 4. Headline | `baseline_large` (no S1 anywhere, always large) vs `small_s1` (all S1 helpers, always small) vs `all_s1` (S1 routing) | Questions not known closed-book | Quality kept and cost saved; whether a cheap model with S1 helpers matches the frontier model |

### Metrics (per arm)

| Metric | Definition |
|---|---|
| Answer accuracy | Judge scores correct = 1, partial = 0.5, incorrect = 0 |
| Closed-book accuracy | Accuracy with no retrieval (study 0) |
| Unanswerable handled | Share of unanswerable questions where the bot says the answer isn't covered |
| Distractor rate | Share of context chunks from older-game pages |
| Recall@12 | A source URL appears in the top 12 after rerank |
| Context precision | Share of context chunks the judge marks relevant |
| Generator tokens | Input tokens sent to the generator |
| Cost / question | All API calls, S1 calls included |
| Latency | p50 and p95, end to end |

The code reports every metric overall. S1's effects concentrate in specific categories (tables, distractor traps,
unanswerable), so the write-up also breaks accuracy down by each question's category in `questions.jsonl`.

### Run rules
- Every arm reads the same frozen snapshot and question set; the snapshot date is `crawl.snapshot_date`, also saved in
  `snapshot.json`.
- S1 is Nace's `drex-max`, called through OpenRouter's decisions API with the OpenRouter key. It takes no temperature
  and returns probabilities; the cache makes a repeat return the first call's answers. Its cost is the one OpenRouter
  reports for the call. A yes/no answer counts as yes at probability 0.5 or above.
- To cut cost, `gen_large` is `gpt-6.1-terra` and `gen_small` is `gpt-6-luna`. Both generators run at temperature 1
  so they are sampled the same way. The judge runs at temperature 0, except for a model whose `config.yaml` entry sets
  its own. Model names and prompt versions recorded with every result.
- 3 repeats per arm; report the mean with a 95% bootstrap confidence interval.
- The judge comes from a different model family than the generators: Claude Haiku 5.5 through OpenRouter, chosen
  because it judges the whole run for about $1.
- `gen_small` must be clearly a tier below `gen_large`; if the two score within a few points closed-book and with RAG, pick a weaker `gen_small`.
- Cache S1, judge and ingestion calls. A chat call is keyed by provider, model, prompt version, temperature, reasoning
  effort, response schema and input; a decision call by provider, model, prompt version, questions and input. A repeat
  returns the stored reply without calling the provider, so re-running spends nothing. It reports the cost and latency
  recorded on the first call and is marked cached in the trace, so an arm's cost and latency do not depend on run order
  or cache state.
- Cache the generator's reply in a run by its request and the repeat number. Repeat r of the same messages is one
  draw, so a rerun after a rebuild pays only for questions whose context changed, and closed-book answers are paid for
  once. Different repeats stay separate draws. A live `ask` or `compare` question is always sent to the generator.
- Cache query embeddings by model, dimensions and question text. The same text can come back with a slightly
  different vector, which can reorder near-tied candidates and miss the rerank, filter and generator caches.
- An index build reuses the stored collection when it was built with the same `ingest_s1` and embedder. Only chunks
  whose text or header changed are embedded; a chunk whose neighbours, section or QC flags changed gets its new payload
  and keeps its vectors. Collection settings (vector and HNSW config) are applied only when the collection is created.
- An index build extracts pages in worker processes, in crawl order, and keeps `embedder.in_flight` embedding
  batches in flight while one thread dedupes and writes to Qdrant. Run serially, it waited on the network for most
  of an hour.
- With `ingest.s1` on, `ingest.s1_in_flight` pages are with S1 at once, each page's calls one after another, and pages
  leave S1 in crawl order. The build reads `ingest.s1_read_ahead` pages ahead of the oldest page still with S1, so a
  page with many calls does not leave the other workers idle. OpenRouter caps S1 at about 22 calls a second; more
  calls in flight only get rate-limited. A build that fails keeps the cached S1 answers and the `chunk_lineage` of the build before.
- Cache rerank calls the same way, keyed by model, keep count, question and candidate texts, so every arm and repeat on
  one index build pays for a question's rerank once.
- Every cached call is one row of the `calls` table: its kind, a hash of its key, and the result with its usage, stored
  whole. A cache file written by earlier versions of this code keeps its old tables, which are not read, so a rerun
  from it pays for every call again.
- Arms that run the same pipeline share answers. A pipeline is the build's `ingest_s1`, the filter setting and the
  generator. When any arm has saved a record for the same pipeline, question and repeat, the runner copies it, with the
  new arm's route step in front, instead of paying for it again. Duplicate arms then cost nothing, a routed arm pays
  only for answers no other arm has on its route, and arms that share answers are compared on the same samples.
  Results carry no build ID, so move `data/results/` aside before any rebuild, or old answers are skipped or copied.
  The rerun then replays every cached reply whose input did not change.
- `run --limit N` runs the first N questions by id as a pilot. A later full run keeps them.
- Hand-check 30 judge verdicts against the snapshot pages.

---

## Corpus and questions

### Corpus (36,070 saved URLs, 32,487 pages, frozen snapshot)

| Source    | Role                  | Notes                                                                                                                                   |
|-----------|-----------------------|-----------------------------------------------------------------------------------------------------------------------------------------|
| gta.wiki  | Primary               | Crawl from `https://gta.wiki/` with no page cap. Infoboxes, stat tables, list pages, heavy site chrome                                  |
| Vice City | Distractor, 150 pages | Seed `https://gta.wiki/w/Grand_Theft_Auto:_Vice_City`. The cap counts pages whose URL contains `Vice_City`, not every link on that page |

- Exclude leak, rumor and beta pages so the knowledge base contains confirmed facts only. Patterns match a path token,
  case-insensitively: `/beta` does not match Elizabeta, and `/leaks` and `/leaked` do not match a mission title that
  only says Leak. The index build and question drafting apply the patterns again when they read the snapshot, so a
  pattern added later leaves out pages already saved.
- Wikis change hourly after launch: crawl once, freeze it, and only write questions answerable from the snapshot.
- 0.2 seconds between requests per host.
- Capped sources crawl first, so their pages carry their role before the uncapped crawl reaches them. Each manifest
  row records the role of the source that saved the page, or that reached a page found saved without a row, which
  the distractor rate is measured from; a page's last row with a role names its role. A crawl does not follow links
  from another source's pages.
- The wiki serves a redirect under the redirect's own URL, so 3,583 saved URLs are a second copy of another saved page.
  The snapshot keeps them. The index build uses one URL per page: the one the page's `<link rel="canonical">` names
  when that URL was saved, otherwise the first saved URL that names it. The page takes the role recorded for that URL.

### Getting the snapshot

The snapshot (3.5 GB of HTML) is not in the repository. To rerun on the pages the questions were written from,
download the frozen snapshot of 2026-12-06 and unpack it so that `s1rag/data/snapshot/` holds `manifest.jsonl` and
`html/`. Download link: to be added. `s1rag snapshot` crawls afresh instead. A new crawl gets the wiki as it is now,
so some reference answers may no longer match it. A crawl that stops partway resumes from each seed's queue under
`data/snapshot/queues/`. A page whose HTML came without its manifest row, as from a partial unpack, is recorded by
the source that next reaches it. A capped source counts only its pages whose HTML is on disk and that no exclude
pattern matches.

### Question set (150 reviewed)

| Category | Share | Tests |
|---|---|---|
| Simple lookup (a fact from one page) | 35% | Should route to small |
| Multi-step / compare across pages | 25% | Should route to large |
| Answer lives in a table or infobox | 15% | Chunking and repair |
| Distractor trap (GTA VI vs an older game) | 10% | The filter |
| Unanswerable from the snapshot | 15% | The "not covered" answer |

`gen_large` drafts questions from whole pages (never from chunks, which would bias the chunk-repair study). You accept, edit or reject each one in `review`, label it easy or hard, and tag spoilers. Choose spoiler-free questions for the live demo, since teammates may still be playing.

---

## Components

| Component         | Spec                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
|-------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Stack             | Python 3.11+, LiteLLM, OpenAI SDK (embeddings), Pydantic, Qdrant server (on disk), SQLite, httpx, trafilatura, BeautifulSoup, tiktoken, typer, rich                                                                                                                                                                                                                                                                                                                                                                    |
| Embeddings        | OpenAI `text-embedding-3-large` (3072 dimensions) for chunks and queries. Batched at ingestion; one call per distinct question at run time, cached. Chunk vectors are stored only in Qdrant                                                                                                                                                                                                                                                                                                                                                      |
| Vector index      | One collection on a local Qdrant server (dense + sparse). Dense vectors, the sparse index, and the HNSW graph stay on disk. Rebuilt from the snapshot whenever `ingest.s1` changes. The build records its `ingest_s1` value and embedder; a rebuild of the same kind keeps the vectors of unchanged chunks                                                                                                                                                                                                                                                                                            |
| Extract + chunk   | trafilatura → Markdown. Before extraction, the wiki's hidden JSON copies of each infobox and navbox (`pre.infobox-json`, `pre.navbox-json`) are removed: they repeat the rendered box as near-identical template data and made up about one chunk in seven. Each rendered infobox is rewritten as a two-column table (title, then group headers and label/value rows), because trafilatura drops its divs. Rendered navboxes stay. Split by h1–h3, then 350–500 tokens with ~50 overlap; store url#anchor, section_path, position, prev/next IDs, source role                                                                                                                                                                                                                                                                                                                                        |
| Dedupe            | In every index build, with no S1. One URL per page (see Corpus). Then one chunk per exact text: the first page in crawl order keeps it, later copies are not stored, and prev/next IDs skip them. This removes the repeated copies of navboxes and of headings with no body. One copy of each stays, and near-duplicates are left to heuristic QC                                                                                                                                                                      |
| Heuristic QC      | First, code removes the lines of site chrome a pattern recognises: the wiki's edit and skip links, its footer, an ad banner, and a spoiler banner of at most 20 words (longer lines that mention spoilers are talk-page discussion). A chunk that was only chrome is left out; the others keep their ids. This runs in every build, before dedupe compares texts. Then flags, stored with each chunk as `qc_flags`: `short` (under 60 tokens), `mid_sentence` (starts in lower case or with closing punctuation, or its last line is running text of 8 or more words with no closing punctuation), `heading_only` (a heading with no body), `link_heavy` (half or more of its text is cells or list items that are a link and nothing else; the Markdown keeps no links, so extraction also returns the page's link texts), `split_table` (a table runs on from or into a neighbour), `navbox` (the Navigation section, or rows that are mostly lists of links), `near_duplicate` (a 64-bit simhash within 3 bits of an earlier chunk's, in crawl order). A flag changes nothing by itself. Always on, whether or not ingestion S1 is. On a 3,000-page sample, removing chrome changes 76% of chunk texts, and 50% of chunks are flagged. Before code removed it, 90% were flagged, most for the edit link, and S1's cleans removed only the lines the pattern recognises |
| S1 repair         | One decision call per flagged chunk, and more for a long one → `ChunkVerdict`. S1 sees the chunk with its lines numbered and a `[cut n]` mark after each sentence of running text and at each blank line, the flags, and 300 characters of each neighbour. It asks one choice question for the action, a yes/no question per mark ("does a different subject start here?") and a yes/no question per line ("site chrome: navigation, an edit link, an ad or a spoiler banner?"). A call takes 16 questions. The first call asks for the action, then the lines, then the marks, as far as they fit; the ones left over are asked in further calls, and only when the chosen action needs them (lines for `clean`, marks for `split`) and has a probability of 0.5 or above. At most 100 lines and 27 marks are asked about. Code acts on the questions the chosen action needs, and only when the action has a probability of 0.5 or above. `merge_prev` and `merge_next` join neighbours, writing the chunker's overlap once, unless the result would pass 750 tokens; the joined chunk keeps the earlier id. `split` cuts at the marks answered yes unless a piece would be under 60 tokens; later pieces get new ids. `clean` removes the chrome lines and is accepted only if it keeps at least 85% of the original tokens. `drop` removes the chunk. A refused action leaves the chunk as it is. Removing, joining and cutting can't add numbers or names. Every verdict, the action taken and the reason for a refusal are recorded in `chunk_lineage`, a SQLite table that each build with `ingest.s1` on replaces |
| S1 enrich         | One-line contextual header per chunk naming the game and the page section (e.g. "GTA VI › Vehicles › Sports"), stored as `header` and put above the text for both vectors and for reranking; the generator, the filter and the judge read the chunk without it. Decision calls of up to 16 chunks, after repair, with those chunks as input and one choice question per chunk: which game is it about (GTA VI, GTA: Vice City, another GTA game, none in particular). Code builds the header from that label and the section path, which starts with the page title; "none" leaves the game out. A call takes 16 questions, so a page with more than 16 chunks takes more than one call, and each call sees only its own chunks and the page's address. A call also holds at most 8,000 tokens of chunk text: the S1 model's input limit is not published |
| Retrieve + rerank | Dense 40 (OpenAI query embedding) + sparse 40, merged with reciprocal rank fusion → hosted rerank → top 12                                                                                                                                                                                                                                                                                                                                                                                                             |
| S1 filter         | One decision call per question, with the question and the 12 numbered chunks as input and one yes/no question per chunk → a `RelevanceVerdict` each. The instructions say the question is about GTA VI unless it says otherwise. Keep the relevant chunks, topped up to 3 by probability; no relevant chunk means "not covered", and the generator is not called                                                                                                                                            |
| S1 router         | One decision call with two choice questions → `RouteDecision`. Simple or moderate goes to `gen_small`; complex goes to `gen_large`. Random routing hashes the question with a seed, so a rerun sends each question the same way. Oracle routing uses the reviewer's easy/hard label. The caller passes either choice in                                                                                                                                                                                                |
| Generate          | Numbered sources, [n] citations required, explicit "not covered" answer when the context lacks it                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Trace             | Every step logs its inputs, outputs, model, tokens, cost and latency. Traces feed the metrics and the live demo                                                                                                                                                                                                                                                                                                                                                                                                         |

### Schemas

S1 returns probabilities, not reasons. Each verdict keeps the probabilities it was decided from, so the trace, `compare`
and `show-chunk` can show how sure S1 was.

```python
class RouteDecision(BaseModel):
    complexity: Literal["simple", "moderate", "complex"]
    complexity_probabilities: dict[str, float]
    task_type: Literal["lookup", "compare", "multi_step", "table", "other"]

class ChunkVerdict(BaseModel):
    action: Literal["ok", "merge_prev", "merge_next", "split", "clean", "drop"]
    action_probabilities: dict[str, float]
    split_after_sentence: list[int] = []   # sentence boundaries answered yes; used when action is split
    chrome_lines: list[int] = []           # lines answered yes; removed when action is clean

class RelevanceVerdict(BaseModel):
    relevant: bool
    probability: float

class GameLabel(BaseModel):              # S1 enrich, one per chunk
    game: Literal["gta_vi", "gta_vice_city", "other_gta", "none"]
    probabilities: dict[str, float]

class Question(BaseModel):          # data/questions.jsonl
    id: str
    question: str
    reference_answer: str
    source_urls: list[str]
    category: Literal["lookup", "multi_step", "table", "distractor_trap", "unanswerable"]
    difficulty: Literal["easy", "hard"]
    spoiler: bool
    known_closed_book: bool = False  # set by the contamination check

class JudgeVerdict(BaseModel):
    score: Literal["correct", "partial", "incorrect"]
    reason: str

class JudgeChunkVerdict(BaseModel):    # the judge's call on one context chunk, for context precision
    relevant: bool
    reason: str
```

---

## Build order

Query-time S1 comes first; questions, evals and ingestion S1 come later, each with a scope cap. Steps 3 and 4 each leave you with something presentable, so the work that comes later is the part you can cut.

| Step                      | Scope                                                                                                                                                                                                   | Done when                                                                                                             |
|---------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| 1. Rough snapshot + index | Crawl gta.wiki with no page cap, plus up to 150 Vice City distractor pages, and freeze them. trafilatura defaults, heading + token chunking, OpenAI embeddings. No heuristic QC, no tuning              | An index that returns plausible chunks. The crawl is final; extraction and chunking can improve later                 |
| 2. Query baseline         | Hybrid retrieval, hosted rerank, context build, generate with citations, traces, `ask` CLI                                                                                                              | Cited answers to ~10 hand-written questions                                                                           |
| 3. Query-time S1          | S1 filter, S1 router, random and oracle routing hooks, `compare` CLI (closed book, baseline, all S1)                                                                                                    | Checkpoint: a working live demo                                                                                       |
| 4. Questions + evals      | Question drafting + review, contamination check, judge, metrics, runner; studies 0, 1, 2 and a first headline using query-time S1 only                                                                  | Checkpoint: measured results for filter and routing. If `baseline_large` is above ~90% accuracy, add harder questions |
| 5. Ingestion S1           | Add heuristic QC, rebuild with `ingest.s1` off and re-run the no-S1 arms. Add S1 repair and enrich, chunk lineage and `show-chunk`; rebuild with `ingest.s1` on; run study 3 and the headline's S1 arms | Chunk-repair results and final headline numbers                                                                       |
| 6. Results + rehearsal    | Results write-up, spoiler-free showcase questions, run through the presentation flow                                                                                                                    | Rehearsed end to end                                                                                                  |

### Scope caps (to avoid open-ended tuning)
- **Prompts:** one version per S1 task. Change a prompt only to fix an outright failure, not to squeeze out points.
- **S1 thresholds:** yes at probability 0.5 or above, the same for every task. Not tuned.
- **Questions:** draft ~250, stop at 150 accepted. Edit a draft only when its reference answer is wrong; otherwise accept or reject.
- **Extraction:** trafilatura defaults; no per-site parsers.
- **Heuristic QC:** the listed flags, one pass of threshold setting.
- **Chunk repair:** one repair pass per chunk at most; if a verdict is unclear, keep the chunk as is.

---

## Demo deliverables

### Results
`s1rag run --study <name>` prints each study's table of arms and metrics with confidence intervals. The code draws no
charts and breaks nothing down by category; the write-up shows:
- Opening: closed-book accuracy of each model on GTA VI questions.
- Headline: accuracy and cost per question for `baseline_large`, `small_s1` and `all_s1`.
- Cost-vs-accuracy chart with one point per arm.
- Accuracy by question category for each arm.
- Table of all arms and metrics, with confidence intervals.
- Example gallery: repaired infobox chunks, older-game distractors filtered out, routing decisions (wins and misses).

### compare (live)
- `s1rag compare "question"` shows three panels: closed book, baseline, all S1.
- Shows the route chosen and S1's probabilities for it, chunks kept and dropped with S1's probability that each is
  relevant, the answers, cost and latency.
- Runs on whichever index build is current; for the presentation, use the build with ingestion S1 on.
- Pre-pick 3–4 spoiler-free questions known to show a clear difference; also allow live questions.

### show-chunk

- `s1rag show-chunk <chunk id>`: a wiki chunk before and after S1 repair, with S1's action probabilities and the lines
  or cut marks it answered yes to, read from `chunk_lineage`. The text after, with its header, is read from the index.
- Shows which golden questions it now helps answer: those for which the judge marked the chunk relevant in a saved run
  on a build with ingestion S1.
- `s1rag show-chunk <page URL>` lists the chunks S1 judged on that page, with their ids and what was done.

### Presentation flow

| Segment | Content |
|---|---|
| Hook | Ask a frontier model a GTA VI question with no retrieval: it fails or confidently makes something up. Then ask the all-S1 pipeline live with `compare` |
| How it works | The pipeline diagram; the three S1 jobs in one sentence each |
| Under the hood | `show-chunk` on a messy wiki infobox; the filter dropping a Vice City (2002) distractor |
| Results | Headline numbers, the cost-vs-accuracy chart, the routing comparison against random routing |
| Honest limits | Where S1 didn't help or made things worse, and what it adds in latency |
| Live Q&A | Teammates ask their own GTA VI questions through `compare` |

---

## Local Qdrant server

The index is one Qdrant server process. The Python embedded client is not used: it keeps every dense dimension as a Python float, and this corpus does not fit that way. `s1rag ingest` listens on `store.qdrant_url` and, if nothing is there, starts the server with storage at `store.qdrant_path`.

A checkout does not include the binary. `s1rag/store/*` is gitignored. Download the Qdrant 1.20.x Linux build that matches the installed `qdrant-client` from [the Qdrant releases](https://github.com/qdrant/qdrant/releases) and place the `qdrant` executable at `s1rag/store/qdrant-bin/qdrant`.

## config.yaml

```yaml
models:
  s1:        { provider: openrouter, model: nace-ai/drex-max }   # decision model, through OpenRouter's decisions API
  gen_small: { provider: <provider>, model: <mid-model> }        # clearly a tier below gen_large
  gen_large: { provider: <provider>, model: <frontier-model> }
  judge:     { provider: <other-provider>, model: <judge-model> }      # different family from the generators
  defaults:  { temperature: 0, timeout_s: 30, max_retries: 2 }   # a model entry may set its own temperature

embedder: { provider: openai, model: text-embedding-3-large, batch_size: 256, in_flight: 4 }
reranker: { provider: openrouter, model: <rerank-model>, keep: 12 }   # OpenRouter's rerank API
retrieval: { dense_k: 40, sparse_k: 40 }

crawl:
  snapshot_date: <YYYY-MM-DD>
  sources:
    - name: gta_wiki
      seeds: [https://gta.wiki/]
      role: primary
    - name: older_games                 # deliberate distractors, capped
      seeds: [https://gta.wiki/w/Grand_Theft_Auto:_Vice_City]
      max_pages: 150
      role: distractor
      url_contains: ["Vice_City"]
  exclude_patterns: ["/leaks", "/leaked", "/rumors", "/beta", "?action=", "/Special:", "/User_talk:", "/User:", "/Template:"]
  rate_per_host_rps: 5          # 0.2 seconds between requests

ingest:
  s1: false          # S1 repair + contextual headers; rebuild the index after changing
  s1_in_flight: 32   # pages with S1 at once during a build
  s1_read_ahead: 1024  # pages read ahead of the oldest page still with S1

store:
  qdrant_url: http://127.0.0.1:6333
  qdrant_path: s1rag/store/qdrant-server/storage   # server storage, not an embedded client path
  llm_cache_path: s1rag/data/llm_cache.sqlite      # LLM call cache
  lineage_path: s1rag/data/chunk_lineage.sqlite    # what S1 repair did to each flagged chunk

runs: { repeats: 3, questions: data/questions.jsonl }
```

Every arm, and the arms each study compares, are in `s1rag/experiments/arms.yaml`, which the settings load with
`config.yaml`. Each arm declares the index build it needs; the runner refuses to run an arm whose `ingest_s1` doesn't
match the current build.

```yaml
arms:
  closed_book_small: { rag: false, routing: small }
  baseline_large:    { ingest_s1: false, filter: false, routing: large }
  small_s1:          { ingest_s1: true,  filter: true,  routing: small }
  all_s1:            { ingest_s1: true,  filter: true,  routing: s1 }
  # ...
studies:
  study_4_headline: [ baseline_large, small_s1, all_s1 ]
  # ...
```

## Project layout

```
s1rag/
  config.py               # pydantic-settings; config.yaml + env secrets
  llm/
    client.py             # LiteLLM wrapper: complete, complete_structured, decide; retries; cost + latency
    embed.py              # OpenAI embeddings: one request per call; rate limits waited out for up to a minute at a time
    cache.py              # SQLite cache of chat calls, generator samples, decision calls, reranks and query embeddings
    retry.py              # exponential backoff for decisions and reranks, which no SDK retries
  ingest/
    snapshot.py           # crawl once -> data/snapshot/ (raw HTML + manifest with source role), and read it
    extract.py  quality.py
    chunk.py              # splits pages; one Chunk type, stored whole as the Qdrant payload and in chunk_lineage
    dedupe.py             # one URL per page; one chunk per exact text
    repair.py  enrich.py  # S1 steps, run when ingest.s1 is on
    lineage.py            # chunk_lineage: each flagged chunk's verdict and what was done
    collection.py         # the Qdrant collection: schema, build metadata, reading and writing points
    index.py              # (re)builds the collection from the snapshot; records ingest_s1 on the build
    qdrant_server.py      # starts the local Qdrant server and opens a client to it
  pipeline/
    retrieve.py  rerank.py  s1_filter.py  route.py  generate.py   # generate.py also numbers the context
    trace.py              # one step's inputs, outputs, model, tokens, cost and latency
    run.py                # request_answer(question, arm, assigned generator for random/oracle arms) -> Answer + Trace
  evals/
    gen_questions.py      # draft questions from whole pages
    review.py             # CLI: accept / edit / reject; tag spoilers
    judge.py              # LLM judge against the reference answer
    metrics.py            # overall metrics, bootstrap CIs, and the table `run` prints
  experiments/
    arms.yaml             # every arm, and the arms each study compares
    runner.py             # runs arms; random and oracle routing; contamination marks
  demo/
    compare.py            # side by side: closed book | baseline | all S1
    show_chunk.py         # before/after for a repaired chunk
  store/                  # Qdrant server storage; the server binary is downloaded here and not committed
  prompts/                # versioned prompt templates
  schemas.py              # pydantic models shared across ingest, pipeline and evals
  jsonl.py  parallel.py   # JSONL files; a bounded thread pool that saves each result before raising a failure
  cli.py                  # typer: snapshot, ingest, ask, compare, questions, review, contamination, run, show-chunk
  data/                   # snapshot, questions.jsonl, results
```
