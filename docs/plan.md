# Real-Time Debate & Fact-Checking Arena

**Milestone 2: Project plan** · Companion document: [Architecture](architecture.md)

This plan runs from **now (Week 6)** to the **Week 14 final progress presentation**. Each week ends with a concrete deliverable that can be checked in the repository. Experiments are numbered **E1–E8**, and golden dataset layers **G1–G5** ([definitions](architecture.md#2-golden-dataset)).

## Key dates

| Date | Event |
|---|---|
| **Sun 8 Nov 2026** | Milestone 2 deadline: architecture and plan on GitHub |
| **Sun 20 Dec 2026** | End of Week 12: progress review on GitHub, using the commit history |
| 21 Dec 2026 – 2 Jan 2027 | Winter holiday |
| **11–17 Jan 2027** | Week 14: final progress presentation with a live demo |
| 18 Jan 2027 | Exam session starts |

## Timeline at a glance

```mermaid
gantt
    title Project timeline, Week 6 to Week 14
    dateFormat YYYY-MM-DD
    axisFormat %d %b

    section Milestones
    Milestone 2                 :crit, milestone, 2026-11-08, 0d
    Week 12 review              :crit, milestone, 2026-12-20, 0d
    Final presentation week     :crit, 2027-01-11, 7d

    section Foundations
    Repo, services, MCP skeleton :a1, 2026-11-02, 7d
    Ingestion and benchmark      :a2, 2026-11-09, 7d
    Retrieval and E1-E3          :a3, 2026-11-16, 7d

    section Agents
    Verifier C and E4a           :b1, 2026-11-23, 7d
    Debaters and orchestrator    :b2, 2026-11-30, 7d
    Judge, batch runner, E5      :b3, 2026-12-07, 7d

    section Main results
    E7 main experiment           :c1, 2026-12-14, 7d
    Holiday, no work committed   :done, c2, 2026-12-21, 13d
    E6, audit, demo              :c3, 2027-01-04, 7d
    Report and rehearsal         :c4, 2027-01-11, 7d
```

## Week by week

| Week | Dates | Build | Experiments / data | Deliverable |
|---|---|---|---|:--|
| **6** | 2–8 Nov | Repository structure; Docker Compose for Qdrant; Ollama running; skeleton MCP server with `fetch_page` | Motion shortlist; annotation guideline, first draft | **Milestone 2: architecture + plan**, and a working skeleton |
| **7** | 9–15 Nov | Ingestion pipeline (`ingest`: fetch → clean → dedupe → chunk → embed → upsert); `web_search`; pre-debate research step | Final motions and dev/test split; **G1** v1 (AVeriTeC, ~200 claims); **G5** from ArgKP; ~100 **G2** queries; **compute benchmark** | Evidence store populated for dev motions; benchmark in `docs/results.md` |
| **8** | 16–22 Nov | `retrieve_evidence` with all retrieval variants; reranker; `factchecks` collection without G1 claims | Annotate **G2** spans; **E1** chunking → **E2** embedding → **E3** retrieval, each building on the previous winner | Chosen retrieval configuration + results table |
| **9** | 23–29 Nov | **Verifier C**: tool-calling loop, budgets, decisions C1–C8; `extract_claims`, `ledger_*` tools; evidence checks; fixed-pipeline baseline | **E4a** on G1 v1: agentic vs fixed, Qwen3-8B vs Gemma 4 E4B | Verifier working on single claims, with metrics |
| **10** | 30 Nov – 6 Dec | Debaters A/B; orchestrator; scoring engine; retract/defend flow; role permissions in the MCP server | Pilot debates on **dev motions**; harvest ~100 **G1** claims (double-annotated, κ); write **G3**; **E4b** overnight: R3 vs R4 vs R5, local vs local + web | End-to-end debate running without a judge |
| **11** | 7–13 Dec | Judge D (two-step scoring and summary); MCP resources and prompts finished; batch runner, tested on dev motions | **E5** on G3 (by type, budget sweep); final **E4** run on full G1; **go/no-go check** for E7 | **System v1 frozen and tagged**; store snapshot saved |
| **12** | 14–20 Dec | Fixes only | **E7 main experiment**, Monday to Thursday; Friday to Sunday kept for re-runs and write-up | **Main results committed: ready for the review** |
| — | 21 Dec – 2 Jan | *Holiday. No work is committed; useful for re-runs if something failed.* | — | — |
| **13** | 4–10 Jan | Streamlit demo UI (live transcript, claim ledger with sources, scores); recorded backup of a debate | **G4** human judgements; **E6** judge bias; human audit of E7 labels; error analysis. *Stretch:* E8, ablations | Final results tables + demo; slides drafted |
| **14** | 11–17 Jan | Final report, slides, cleaned repository + README | Rehearse early: the presentation day within the week isn't confirmed | **Final progress presentation** with a live debate demo |

> [!IMPORTANT]
> **What the Week 12 review will find on GitHub:** the verifier, debaters, judge, orchestrator and MCP server; the tagged v1 system; G1–G3 and G5; results for E1–E5; and first results for E7. Work is committed in small steps by the person who did it, and `docs/results.md` is updated every week.

## Experiments

| ID | Priority | Question | Data | Conditions compared | Metrics |
|---|:-:|---|---|---|---|
| **E1** | Planned | Which chunking strategy retrieves evidence best? | G2 | Fixed 512/64 · sentence-window · semantic | Recall@5, MRR, nDCG@10, tokens returned |
| **E2** | Planned | Which embedding model? | G2 | BGE-M3 · Qwen3-Embedding-0.6B (dense only) | Recall@5, MRR, latency |
| **E3** | **Core** | Which retrieval method? | G2 | R1 naive · R2 hybrid · R3 hybrid + rerank | Recall@5, MRR |
| **E4** | **Core** | How accurate is the verifier, and is the agent design worth it? | G1 | **a:** agentic vs fixed; Qwen3-8B vs Gemma 4 E4B. **b:** R3 vs R4 vs R5; local only vs local + web; API reference on a subset | Macro-F1, Refuted precision (with `source_not_found` shown separately), tool calls and latency per claim |
| **E5** | **Core** | Does C catch planted fabrications? | G3 | By fabrication type; 4 / 8 / 12 tool calls per claim | Detection recall with confidence intervals, turns until retraction |
| **E6** | Planned | Is the judge biased? | G4 + E7 debates | Sides swapped; anonymised vs named; same vs different family from the debaters | Flip rate, agreement with humans, κ |
| **E7** | **Core, main** | Does live verification reduce fabrication? | Test motions × 2 seeds | No verifier · post-hoc verification (score only) · **live verification with feedback** | Refuted claims **per checked claim**, checked claims per turn, retraction rate, % of debates where the winner changes |
| **E8** | Stretch | Do grounded debaters fabricate less? | Test motions | Debaters with vs without `retrieve_evidence` | Refuted-claim rate, Supported-claim rate, G5 coverage |

**How we keep E4 small:** we change one factor at a time and carry the winner forward, instead of running every combination.

**How E7 is measured**

- The "no verifier" and "post-hoc" conditions share the same debates, because neither gives feedback. So there are only **two kinds of debate to run**: with and without feedback.
- C labels the no-feedback debates after they finish, using the same store and budgets as in live runs. Without this, "no verifier" would have no refuted-claim rate to compare.
- Debates are compared in pairs (same motion and seed), and we report bootstrap 95% confidence intervals.
- Since C is grading its own effect, team members audit a random sample of its Refuted labels by hand.

**In E8:** debaters see a random 70% of each motion's documents and C sees all of them, so a debater's claim isn't only checked against the passage it came from.

**If we run short on time:** **Core** experiments test the design and always run. **Planned** ones run next, in the order E1, E2, E6. **Stretch** work (E8 and the ablations) is not part of our commitment.

**Ablations (stretch):** penalty weights, thinking mode on/off, C's tool budget.

## Compute budget

These figures are estimates until the Week 7 benchmark replaces them with real timings.

| Run | Debates | Assumption |
|---|:-:|---|
| E7 | ~80 | 20 test motions × 2 seeds × 2 kinds of debate |
| E5 | ~30 | 10 G3 debates × 3 budgets |

**Budget for E7: about 60 GPU hours** during Week 12, which allows about 45 minutes per debate.

**Fixed rule:** if the benchmark shows debates taking longer than this, we cut E7 before it starts, in this order:

1. Limit C to fewer claims per turn.
2. Run 15 test motions instead of 20.
3. Run one seed instead of two.

## Go/no-go check for E7

We only start E7 at the end of Week 11 if all of these hold on dev data:

- [ ] The batch runner completes a full debate unattended, and can resume after a failure.
- [ ] C's Refuted precision on G1 is at least **0.7**. Below that, false accusations would distort the debates, so we fix C first.
- [ ] Retract and defend responses parse correctly in pilot debates.
- [ ] The evidence store snapshot and web cache are saved and tagged.

If a check fails, we fix it in the first days of Week 12 and reduce E7 under the rule above, so that results are still committed by 20 December.
