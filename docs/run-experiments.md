# Running E7 and the memory comparison

For the person whose computer runs the experiments. Every command is typed in the project
folder, and works the same in cmd and PowerShell.

| Experiment | What it asks | What it needs |
|---|---|---|
| **E7** (`e7`) | Do debaters make up fewer facts when a fact-checker corrects them live? | the model server, Docker, internet for step 3, a good GPU |
| **Memory comparison** (`compare-memory`) | What does a summary remember that keeping the last two speeches doesn't? | only the model server; about 24 short model calls |

## 1. Install

You need [uv](https://docs.astral.sh/uv/), Docker, and LM Studio or Ollama.

```bat
git clone https://github.com/RaresC24/LLM_debate.git
cd LLM_debate
uv sync --extra rag
copy .env_template.txt .env
```

**GPU for the evidence search.** The search models run in PyTorch, which on Windows is
installed without GPU support. Check it:

```bat
uv run --no-sync python -c "import torch; print(torch.cuda.is_available())"
```

If it prints `False` on a computer with an NVIDIA card, install the CUDA build with the
command https://pytorch.org/get-started/locally/ gives you, starting it with `uv pip install`
instead of `pip3 install` and adding `--reinstall`. The commands below use `--no-sync`, so uv
doesn't put the other build back. It also works without a GPU, only much slower.

## 2. Settings and servers

Set these in `.env`. The names must be exactly the ones the model server uses. In LM Studio:

```text
LLM__BASE_URL=http://localhost:1234/v1
LLM__RESEARCH_MODEL_NAME=qwen3.5-4b
VERIFIER__MODEL=qwen3.5-4b
DEBATE__MODEL_NAME=qwen3.5-4b
DEBATE__JUDGE_MODEL_NAME=qwen3.5-4b
```

When you load the model in LM Studio, set its **context length to at least 16384**. The
default can be too short for a debate with its evidence. Then:

```bat
docker compose -f dev/docker-compose.yaml up -d --wait
uv run --no-sync alembic upgrade head
uv run --no-sync python -m arena.main health
```

`health` must say that the database and Qdrant answer, and list the models.

## 3. Collect the evidence (once)

```bat
uv run --no-sync python -m arena.main e7 prepare --motions 10
```

It searches the web for pages about 10 test motions and stores them. A motion that fails can be
tried again with the same command. The motions are always the same ones, and a bigger number
keeps the first ones. Finish this before step 4, so every debate has the same evidence.

## 4. Try it, then run it

First check that everything works, with made-up verdicts (only the speeches are real):

```bat
uv run --no-sync python -m arena.main e7 run --fake --motions 1 --seeds 1 --rounds 1
```

Then run one real pair of debates and **note how long it takes**:

```bat
uv run --no-sync python -m arena.main e7 run --motions 1 --seeds 1
```

The whole run takes about that time × motions × seeds. Pick a number of motions that fits:

```bat
uv run --no-sync python -m arena.main e7 run --motions 10 --seeds 2
```

- **It can be stopped** at any time with Ctrl+C. The same command continues where it was, and
  the debates that are done, like the one above, aren't repeated.
- **Don't change** the models, the settings or the code in the middle. A folder with other
  settings is refused, but new code isn't noticed; use `--folder runs/e7-second` after a change.
- **Turn off sleep mode** on the computer.
- **Look at "checker gave up"** in the table. It counts claims that are "Unverifiable" only
  because the fact-checker's model gave no usable answer. If it is more than a few percent, stop
  and tell us: the results wouldn't mean much.

## 5. The memory comparison

```bat
uv run --no-sync python -m arena.main compare-memory
```

## 6. Send back

The folder `runs/e7` and the file `runs/memory-comparison.jsonl`. They aren't on GitHub, because
`runs/` is ignored.

`uv run --no-sync python -m arena.main e7 report` shows the table again at any time.

## What E7 does

For every motion and seed there are two debates with the same models and seed:

1. **silent:** nobody checks anything. After the debate, the fact-checker reads its speeches.
2. **live:** the fact-checker reads every speech right away. The player is told, and takes the
   false claim back or defends it.

| Condition | Speeches | Who decides the winner |
|---|---|---|
| no verifier | silent debate | only the judge and the insult check |
| post-hoc | the same silent debate | the judge and the penalties found afterwards |
| live | live debate | the judge and the penalties, after retractions and defences |

- **refuted per claim:** claims first called false ÷ claims checked. "No verifier" and
  "post-hoc" always show the same numbers, because they are the same speeches.
- **taken back:** refuted claims the player retracted. It exists only in the live debate.
- **result changed:** debates that end differently than with no verifier. "Other side won"
  leaves out the ones where one of the two results was a tie.

In the live condition a changed result also has some chance in it, because the speeches are
different. In "post-hoc" only the penalties can change it.

`check-by-hand.csv` has up to 30 random refuted claims. The plan asks team members to check them;
write yes or no in the last column. A file with answers is never overwritten.
