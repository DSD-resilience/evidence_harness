# Evidence Harness

Two witnesses search the same corpus using different representations. Each commits its initial testimony before seeing the other's claims. They then cross-examine each other, respond to objections, and submit the record to a judge when model commands are configured.

| Witness | What it searches | What the hearing records |
|---|---|---|
| Vector graph | Sparse TF-IDF passage vectors and cosine-neighbor edges | Query hits and the passage path through the neighbor graph |
| Knowledge graph | Subject–predicate–object edges with shared entities | The relationship path and citation for each edge |

Both search the same source collection. Agreement indicates overlap between retrieval methods. Independent corroboration requires separately sourced evidence.

## Run the Harbor Point demo

Python 3.10 or newer. PDF and image ingestion requires PyMuPDF. Install Tesseract and the relevant language pack for OCR.

```sh
python -m pip install -r requirements.txt
python register.py plan demo-plan.json registered-plan.json
python harness.py ingest demo demo-index.json
python harness.py ask demo-index.json "How many hours did Harbor Point report?" --plan registered-plan.json --output hearing.json
python -m unittest -v
```

Use a fresh output filename when registering a plan. The demo is synthetic. The hearing leaves the difference between 148 hours on timesheet page 2 and 143 hours on invoice page 1 contested. The report identifies the missing reconciliation document. This mode uses deterministic excerpts and objections and works offline without a language model. See `sample-hearing.json` for the generated record.

## Run a model-assisted hearing

Start Ollama locally, install the models of your choice, and substitute their names below. Use different model families to diversify the witnesses and judge, or use `--model-command` as a common fallback. Keep the index outside the corpus directory.

```sh
python harness.py ingest /path/to/corpus index.json --vision-command "python local_model.py VISION_MODEL"
python harness.py ask index.json "Your neutral question" \
  --vector-command "python local_model.py VECTOR_WITNESS_MODEL" \
  --graph-command "python local_model.py GRAPH_WITNESS_MODEL" \
  --judge-command "python local_model.py JUDGE_MODEL" \
  --output hearing.json
```

Each text command reads an object with `instruction` and `data` on stdin and returns a JSON array. Each accepted item has a single citation and an exact quote. Cross-examination and replies also carry the ID of the statement they address. The report logs validation failures. A valid quote establishes where the words appear. A reader still needs to check whether those words support the interpretation and whether the source itself is reliable.

`--samples N` runs the model hearing N times on the same retrieval. The JSON includes each round and a hypothesis-by-evidence table across samples. Repeated judgments measure model behavior under the chosen configuration. The included Ollama adapter uses temperature zero, so repetitions with identical settings can yield identical outputs.

## Source coverage and visual evidence

The supported formats are PDF, Markdown, plain text, JPEG, PNG, and TIFF. Form feeds separate pages in text files. Source references include the relative filename, SHA-256, one-based file page, exact extracted excerpt, extraction method, and bounding box where available. PDF boxes are in points. Printed page labels can differ.

Tesseract handles printed scans. The optional local vision adapter can attempt handwriting transcription and graphic interpretation. A custom vision or handwriting command receives a PNG filename and prints plain text. Empty output or the word `graphic` leaves the region unread if OCR also yields nothing. OCR and vision excerpts remain provisional. The graphic inventory records unread regions independently of question relevance, including when neither witness retrieves a passage. For work involving handwriting or charts, compare their provisional readings to the region on the source page.

The negative provenance record shows what each method searched, how many results came back, and which indexed documents had no hits. A registered collection plan also exposes expected documents that were absent or had no hits. The plan captures the analyst's prior before the hearing and keeps it out of model prompts. Its timestamp is from the local clock and its hash checks the stored payload for changes. For a record that others can independently date, preserve the hash in an external version history.

## Evaluation

Use a held-out set of known-answer questions and keep their answers out of the prompts. Include a misleading source claim, a missing source, and an unresolved discrepancy. Track which each agent retrieved, whether either witness challenged it, and what the reviewer concluded. The included tests cover false quote rejection, the model protocol with scripted responses, retrieval paths, real Tesseract PDF OCR, and the demo discrepancy.

`python register.py score forecasts.json` computes a Brier score for resolved binary forecasts. Supply a JSON array such as `[{"id":"case-1","probability":0.75,"outcome":1}]`. Use `null` for unresolved outcomes. Record the probability before the outcome is known. The hearing does not convert model agreement into a probability.

## Implementation scope

Vector similarity is lexical. Relationship extraction supports explicit pipe-delimited triples and a limited set of prose patterns. There is no entity resolution beyond normalized labels. Both graphs fit in memory, and common terms can make vector graph building expensive on large corpora. Model-based adjudication and handwriting accuracy require testing on your corpus with your chosen models. The harness provides evidence review and forecast scoring. A domain-specific effectiveness registry, causal analysis, and human reviewer tracking would require separate validation and implementation.
