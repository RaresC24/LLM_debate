# Part 6 training and judge

The Docker service trains and evaluates Qwen using the prepared AVeriTeC data. Judge D runs on Windows against LM Studio. The judge fixture supplies a transcript and a preset ledger until the team's live fact-checker and ledger are available.

## Train the Qwen adapter

Use Docker Desktop with the WSL 2 engine and Linux containers. In PowerShell, check that `docker version` shows both a client and a server. Run the commands below from the repository root.

```powershell
docker compose -f compose.sft.yaml build sft
docker compose -f compose.sft.yaml run --rm sft python -m arena.tuning.train_sft check
docker compose -f compose.sft.yaml run --rm sft python -m arena.tuning.train_sft train --profile smoke --run-name qwen-smoke
```

The check verifies CUDA, NF4 quantization, and the prepared splits. If the JSONL files are missing, run `uv sync --locked` from the repository root, then prepare the data.

```powershell
uv run python -m arena.tuning.averitec
uv run python -m arena.tuning.data_util pilot
uv run python -m arena.tuning.data_util split
```

With the host Python environment active, run `uv run python -m arena.tuning.train_sft check --data-only` to validate the prepared splits and check for claim overlap before Docker is available. The Docker `check` command above is still required to exercise CUDA and NF4.

The first Docker build downloads the CUDA Python packages and builds the pinned llama.cpp quantizer. Training downloads the Hugging Face model to a persistent Docker volume. The smoke run takes two optimizer steps and writes an adapter, run settings, and a prediction from the reloaded adapter to `runs/qwen-smoke/`. A failed smoke run can be retried under a new run name. If available GPU memory is too low, unload any models currently loaded in LM Studio before training.

The default data and output directories are `data/averitec` and `runs`. Set `$env:ARENA_DATA_DIR` and `$env:ARENA_RUNS_DIR` in PowerShell to change them. Compose mounts those host paths and sets the corresponding container paths. The Python commands read the process environment directly.

If you already have data and runs under the old `arena/` directory, point those variables at `arena/data/averitec` and `arena/runs` from the repository root to reuse them.

Run the full training, G1 comparison, and export after the smoke run passes.

```powershell
docker compose -f compose.sft.yaml run --rm sft python -m arena.tuning.train_sft train --profile full --run-name qwen-verifier-v1
docker compose -f compose.sft.yaml run --rm sft python -m arena.tuning.evaluate_verifier --run-name qwen-verifier-v1
docker compose -f compose.sft.yaml run --rm sft python -m arena.tuning.export_verifier --run-name qwen-verifier-v1
```

The full profile uses `train_split.jsonl` for one epoch and tracks loss on `validation.jsonl`. It keeps `g1.jsonl` for the separate comparison. Use `--checkpoint`, `--revision`, `--train-file`, `--validation-file`, and `--max-length` to change the run. Paths must be visible inside the container. The standard dataset mount makes `data/averitec/` visible there.

To resume an interrupted run, pass its original arguments and `--resume-from-checkpoint runs/qwen-verifier-v1/checkpoint-50`, substituting the checkpoint directory that exists. A completed run keeps its final adapter in `adapter/`. Use a new run name for a new experiment.

The comparison writes separate base and tuned JSONL predictions and a metrics report. The precision and F1 scores count malformed replies as misses. The report lists examples that exceeded the configured context limit separately. For a short pipeline check, pass `--limit 8` to evaluation. The report for a limited run is saved separately.

The export writes `runs/qwen-verifier-v1/qwen-verifier-v1-Q4_K_M.gguf`. Import it into LM Studio, then read the exact model ID from `http://127.0.0.1:1235/v1/models`. Keep that ID separate from the base model for comparisons. Export temporarily needs disk space for the merged checkpoint and an intermediate GGUF.

## Benchmark a verifier in LM Studio

Start the LM Studio local API, load the verifier with an 8,192-token context for the full G1 dataset, and run these commands from the repository root. These commands use the installed Qwen base model. Set `LLM__BASE_URL` in the environment or the root `.env` when using a different server. The legacy `LM_STUDIO_BASE_URL` environment variable overrides it, and `--base-url` takes precedence over both. The commands accept a server origin or a URL ending in `/v1`.

```powershell
Invoke-RestMethod http://127.0.0.1:1235/v1/models
uv run python -m arena.tuning.qwen_verifier --model qwen3-1.7b
uv run python -m arena.tuning.evaluate_lm_studio --model qwen3-1.7b --no-think --limit 8 --output runs/qwen-base-preview-no-think
uv run python -m arena.tuning.evaluate_lm_studio --model qwen3-1.7b --no-think --output runs/qwen-base-g1-8192
```

The evaluator uses `g1.jsonl` under `ARENA_DATA_DIR` by default. Use `--evaluation-file` to select another held-out dataset and a fresh `--output` directory for each run. Each request receives the claim and supplied evidence. The expected verdict stays local. Use `--no-think` with Qwen3 to reserve the generation budget for its JSON answer.

- `predictions.jsonl` records each claim ID, expected and parsed verdicts, raw response, latency, and any error.
- `report.json` records the exact model ID, dataset hash, prompt and generation settings, verdict metrics, and counts of malformed answers and failed requests. Malformed answers count as misses when computing scores. Request failures are tracked separately and cause a nonzero exit after the reports are written. Metrics are unavailable when the server returns no answers, and verdict quality scores are unavailable when all answers are malformed.

After importing the tuned GGUF, run the full command with its exact LM Studio model ID and a new folder such as `runs/qwen-tuned-g1-8192`. Compare complete reports with the same dataset hash, prompt, generation settings, and LM Studio context length. This benchmark measures verdict decisions given evidence. Evidence retrieval requires its own evaluation.

## Extract claims from debate turns

Give the extractor one JSON object per line with a unique `turn_id`, a `speaker` label, and the original `text`. The output `claims.jsonl` keeps the turn order and speaker labels. Each extracted claim has a stable ID for that turn, standalone wording, and a verbatim source quote. An empty list means the turn had no checkable claims. A null list with an error means extraction failed.

```powershell
uv run python -m arena.tuning.extract_claims --input tests/debate/fixtures/tram-claim-turns.jsonl --output runs/tram-extraction-qwen35-2048 --model qwen3.5-4b --max-tokens 2048 --workers 2
```

The tram extraction check used Qwen 3.5 4B with a 2,048-token generation budget. Qwen 3 1.7B ran faster but included policy recommendations in the fixture. Both batch commands default to one request worker. To compare two concurrent verifier requests on one GPU, load the verifier with `lms load qwen3-1.7b --context-length 8192 --parallel 2` and use separate output folders. Both commands use the arena's shared model client.

```powershell
uv run python -m arena.tuning.evaluate_lm_studio --model qwen3-1.7b --no-think --limit 50 --workers 1 --output runs/qwen-g1-50-workers-1
uv run python -m arena.tuning.evaluate_lm_studio --model qwen3-1.7b --no-think --limit 50 --workers 2 --output runs/qwen-g1-50-workers-2
```

The reports record worker count, elapsed time, requests per second, median request latency, and failures. The source quote check validates provenance. The arena can use each extracted claim as input to evidence retrieval and then send the retrieved evidence to the verdict model.

## Run Judge D with the preset ledger

Set the server and model in PowerShell. The examples below use the debate commands' defaults when no server has been configured. Explicit CLI arguments take precedence. When the intended Llama model is loaded, set `JUDGE_MODEL` to its exact ID.

```powershell
$env:LM_STUDIO_BASE_URL = 'http://127.0.0.1:1235'
$env:JUDGE_MODEL = 'qwen3.5-4b'
uv run python -m arena.judge.llama_judge --transcript-file tests/debate/judge/fixtures/tram-transcript.txt --ledger-file tests/debate/judge/fixtures/tram-ledger.json
```

Supply a transcript with anonymous labels such as Speaker A and Speaker B. The first call scores the transcript. The second call uses the ledger and the fixed scores to write the summary. Run `uv run python -m arena.judge.llama_judge` for the original scoring-only smoke test.

To include the arena verdict, pass both speakers' finalized penalty totals. Use zero for a speaker with no penalties. The tram example below treats Speaker A's correction as a minor refutation with one point, for demonstration.

```powershell
uv run python -m arena.judge.llama_judge --transcript-file tests/debate/judge/fixtures/tram-transcript.txt --ledger-file tests/debate/judge/fixtures/tram-ledger.json --speaker-a-penalty-points 1 --speaker-b-penalty-points 0
```

The `verdict` contains a breakdown for `speaker_a` and `speaker_b`, plus `winner` (`speaker_a`, `speaker_b`, or `tie`). The provisional rubric conversion maps 1–5 to 0, 25, 50, 75, and 100. The factual score starts at 100 and loses 10 per penalty point, with a floor of zero. The final score is 60% rubric and 40% factual. The caller handles severity, retractions, and overturned claims when producing the penalty totals. Python callers can supply the same totals as `judge(..., penalty_points=(1, 0), ledger=ledger)`.

Pass `--debate-file` to opt into criterion scoring. The JSON file contains `debate_id`, `motion`, and `turns`; each turn provides `speaker` (`A` or `B`) and `text`. The rubric gives separate ratings for clarity, reasoning, and rebuttal. Each failed yes/no check caps the corresponding rating at 2. `--side-seed` makes any displayed label swap repeatable without changing turn order. Scores are returned under the original labels.

```powershell
@'
{"debate_id":"tram","motion":"The city should expand its tram network.","turns":[{"speaker":"A","text":"Dedicated tracks could avoid traffic delays."},{"speaker":"B","text":"Dedicated bus lanes could avoid those same delays without the cost of tracks."}]}
'@ | Set-Content -Encoding utf8NoBOM runs/tram-debate.json
uv run python -m arena.judge.llama_judge --debate-file runs/tram-debate.json --side-seed 0
```

## Run offline Part 6 analyses

The following examples use saved outputs and require no LM Studio server. Run them from the repository root, using a fresh review folder. The extraction and worker comparison commands assume you already ran the checks above. The synthetic E6 outcomes demonstrate the metrics and do not measure actual judge bias.

```powershell
New-Item -ItemType Directory -Path runs/part6-offline-review
uv run python -m arena.judge.evaluate_bias prepare --input tests/debate/fixtures/tram-bias-debates.jsonl --output runs/part6-offline-review/variants.jsonl
uv run python -m arena.judge.evaluate_bias summarize --variants runs/part6-offline-review/variants.jsonl --outcomes tests/debate/fixtures/tram-bias-outcomes.jsonl --synthetic --output runs/part6-offline-review/bias.json
uv run python -m arena.tuning.evaluate_extraction --expected tests/debate/fixtures/tram-expected-claims.jsonl --predictions runs/tram-extraction-qwen35-2048/claims.jsonl --output runs/part6-offline-review/extraction.json
uv run python -m arena.tuning.compare_runs --baseline runs/qwen-g1-50-workers-1 --candidate runs/qwen-g1-50-workers-2 --output runs/part6-offline-review/comparison
uv run python -m arena.tuning.report_results --verifier runs/part6-offline-review/comparison/comparison.json --extraction runs/part6-offline-review/extraction.json --bias runs/part6-offline-review/bias.json --output runs/part6-offline-review/report
```

E6 preparation takes one JSONL record per debate. Supply `speaker_names` for the named variant and optionally `verbosity_turns` with the same speaker order as `turns`. A saved outcome needs `debate_id`, `variant`, and either `scores` in displayed order or an `error`. The comparison applies the rubric caps, maps scores back to the original speakers, and measures paired winner changes before factual penalties.

The extraction regression uses normalized exact matching. Review missing and unexpected claims to distinguish paraphrases from actual extraction errors. The verifier comparison checks compatibility before calculating deltas, and the combined report includes only the analyses you supply.

Run the local tests without Docker or LM Studio.

```powershell
uv run pytest tests/debate
```
