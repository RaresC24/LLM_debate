# Real-Time Debate & Fact-Checking Arena

**Milestone 2: Project plan** · See also: [Architecture](architecture.md)

## Key dates

| Date | Event |
|---|---|
| **Sun 8 Nov 2026** | Milestone 2: architecture and plan on GitHub |
| **Sun 20 Dec 2026** | Week 12 progress review on GitHub |
| 21 Dec 2026 – 2 Jan 2027 | Winter holiday |
| **11–17 Jan 2027** | Week 14: final presentation with a live demo |

## Timeline

| Week | Dates | Build | Data and experiments | Deliverable |
|---|---|---|---|---|
| **6** | 2–8 Nov | Repository, Qdrant, Ollama, MCP server skeleton | Motion shortlist; annotation guideline draft | **Architecture + plan**, working skeleton |
| **7** | 9–15 Nov | Ingestion pipeline; web search; pre-debate research step | Final motions; **G1** v1 (~200 AVeriTeC claims); **G5**; **G2** queries | Evidence store for dev motions |
| **8** | 16–22 Nov | All retrieval variants; reranker; `factchecks` collection | Annotate **G2**; **E1**, **E2**, **E3** | Chosen retrieval setup + results |
| **9** | 23–29 Nov | Verifier C with its tools; fixed-pipeline baseline | **E4** part 1: agentic vs fixed, Qwen3-8B vs Gemma 4 E4B | Verifier working on single claims, with metrics |
| **10** | 30 Nov – 6 Dec | Debaters, orchestrator, scoring, retract/defend, role permissions | Pilot debates; ~100 more **G1** claims; **G3**; **E4** part 2: R3–R5, local vs web | Full debate running without a judge |
| **11** | 7–13 Dec | Judge D; batch runner | **E5**; final **E4** run on full G1 | **System v1 frozen and tagged** |
| **12** | 14–20 Dec | Fixes only | **E7 main experiment**, with the last days kept for re-runs | **Main results committed for the review** |
| — | 21 Dec – 2 Jan | *Holiday, no work planned* | — | — |
| **13** | 4–10 Jan | Streamlit demo; recorded backup of a debate | **G4**; **E6**; error analysis. *If time allows:* E8, ablations | Final results + demo |
| **14** | 11–17 Jan | Final report, slides, README | Rehearse early in the week | **Final presentation** |

## Experiments

| ID | Priority | Question | Data | Compared | Metrics |
|---|---|---|---|---|---|
| **E1** | Planned | Best chunking strategy? | G2 | Fixed · sentence-window · semantic | Recall@5, MRR, nDCG@10 |
| **E2** | Planned | Best embedding model? | G2 | BGE-M3 · Qwen3-Embedding-0.6B | Recall@5, MRR, latency |
| **E3** | **Core** | Best retrieval method? | G2 | R1 · R2 · R3 | Recall@5, MRR |
| **E4** | **Core** | How accurate is the verifier, and is the agent design worth it? | G1 | Agentic vs fixed; Qwen3-8B vs Gemma 4 E4B; R3 · R4 · R5; local vs local + web | Macro-F1, Refuted precision, tool calls per claim |
| **E5** | **Core** | Does C catch planted fabrications? | G3 | By fabrication type; 4 / 8 / 12 tool calls per claim | Detection recall, turns until retraction |
| **E6** | Planned | Is the judge biased? | G4 + E7 debates | Sides swapped; anonymised vs named | Flip rate, agreement with humans, κ |
| **E7** | **Main** | Does live verification reduce fabrication? | Test motions × 2 seeds | No verifier · post-hoc verification · **live verification with feedback** | Refuted claims per checked claim, retraction rate, % of debates where the winner changes |
| **E8** | If time allows | Do grounded debaters fabricate less? | Test motions | With vs without `retrieve_evidence` | Refuted-claim rate, G5 coverage |

**E4** changes one factor at a time and keeps the winner, rather than running every combination.

**E7** runs C after the debate on the debates without feedback, so every condition has a refuted-claim rate. Team members also check a random sample of C's Refuted labels by hand.

**If we run short on time:** Core and Main experiments always run, then E1, E2 and E6. E8 and the ablations (penalty weights, thinking mode) are optional.
