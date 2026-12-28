"""The demo page: watch a debate live, or replay a saved one.

Start it from the project folder with:
    uv run streamlit run app/demo.py
"""

import asyncio
import json
import re
import time
from pathlib import Path

import streamlit as st

from arena.app_context import AppContext
from arena.config.logging import setup_logging
from arena.config.settings import get_settings
from arena.debate.models import CheckedClaimModel
from arena.debate.scoring import COST_PER_INSULT, compute_fact_score
from arena.exceptions.app_exception import AppException

PROJECT = Path(__file__).resolve().parents[1]
SAMPLES = PROJECT / "app" / "samples"  # on GitHub: the backup for presentation day
RECORDINGS = PROJECT / "runs" / "recordings"  # only on this computer
MOTIONS = [
    "Nuclear energy should replace fossil fuels for electricity generation.",
    "Countries should adopt a four-day working week.",
    "Cities should ban private cars from their centres.",
]
FACES = {"PRO": "🟦", "CON": "🟧"}
BOXES = {
    "Supported": "success",
    "Refuted-minor": "warning",
    "Refuted-major": "error",
    "Unverifiable": "info",
}
COLOURS = {
    "Supported": "green",
    "Refuted-minor": "orange",
    "Refuted-major": "red",
    "Unverifiable": "blue",
}
STATUSES = {
    "open": "waiting for an answer",
    "retracted": "taken back",
    "upheld": "defence failed",
    "overturned": "defence accepted",
    "final": "",
}
# What happens after each step
NEXT = {
    "": "PRO is preparing the first speech",
    "answer": "The next player is writing a speech",
    "speak": "The fact-checker is reading the speech",
    "check": "Updating the summary",
    "remember": "The next player is answering its refuted claims",
}


def plain(text: str) -> str:
    """Show the model's text exactly as it is: no bold, links or formulas."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-!|$~:])", r"\\\1", text)


class Screen:
    """Made once; after every step, show() adds what is new and updates the rest."""

    def __init__(self):
        self.numbers, self.bars, self.insults = {}, {}, {}
        for column, side in zip(st.columns(2), ("PRO", "CON"), strict=True):
            self.numbers[side], self.bars[side] = column.empty(), column.empty()
            self.insults[side] = column.empty()
        self.winner, self.judge_summary = st.empty(), st.empty()
        self.debate, self.now = st.container(), st.empty()
        self.speeches = []  # for every speech: its text, and the column for its claims
        self.claim_boxes = {}
        details = st.expander("Behind the scenes")
        self.summary, self.steps = details.empty(), details.empty()

    def show(self, state: dict) -> None:
        self._show_scores(state)
        for number, turn in enumerate(state["turns"]):
            self._show_turn(
                number,
                turn,
                [claim for claim in state["claims"] if claim["turn"] == number],
            )
        if state["result"]:
            self.now.empty()
        else:
            last_step = state["steps"][-1]["step"] if state["steps"] else ""
            everyone_spoke = len(state["turns"]) == 2 * state["rounds"]
            self.now.info(
                "The judge is deciding..."
                if everyone_spoke and last_step == "answer"
                else NEXT[last_step] + "..."
            )
        self.summary.markdown(
            f"**Summary the players see:** {plain(state['summary']) or 'nothing yet'}"
        )
        self.steps.dataframe(state["steps"], width="stretch")

    def _show_scores(self, state: dict) -> None:
        result = state["result"]
        for side in ("PRO", "CON"):
            facts = compute_fact_score(
                side,
                [CheckedClaimModel(**claim) for claim in state["claims"]],
                state["insults"][side],
            )
            count = state["insults"][side]
            if count:
                self.insults[side].error(
                    f"{count} {'speech' if count == 1 else 'speeches'} with insults: "
                    f"-{count * COST_PER_INSULT} fact points"
                )
            if result and result["final"]:
                self.numbers[side].metric(
                    f"{FACES[side]} {side} final score", f"{result['final'][side]:g}"
                )
                self.bars[side].progress(
                    int(facts), text=f"Facts {facts:g}, judge {result['judge'][side]:g}"
                )
            else:
                self.numbers[side].metric(
                    f"{FACES[side]} {side} fact score", f"{facts:g}"
                )
                self.bars[side].progress(int(facts), text="Facts")
        if result:
            texts = {
                "tie": "It's a tie!",
                "not judged yet": "The debate is over. There is no judge yet.",
            }
            self.winner.success(
                texts.get(result["winner"], f"{result['winner']} wins!")
            )
            if result.get("summary"):  # debates saved before it existed have none
                self.judge_summary.markdown(
                    f"**The judge's summary:** {plain(result['summary'])}"
                )

    def _show_turn(self, number: int, turn: dict, claims: list[dict]) -> None:
        """Show the speech, with its checked claims highlighted, beside the verdicts."""
        if number == len(self.speeches):  # a new speech
            left, right = self.debate.columns([3, 2], gap="medium")
            message = left.chat_message(turn["side"], avatar=FACES[turn["side"]])
            message.markdown(f"**{turn['side']}**, {turn['kind']}")
            self.speeches.append((message.empty(), right.container()))
        text_box, claims_column = self.speeches[number]
        text = plain(turn["text"])
        for claim in claims:
            sentence, name = plain(claim["text"]), claim["id"][1:]  # "c3" is shown as 3
            found = sentence in text
            text = text.replace(
                sentence,
                f":{COLOURS[claim['label']]}-background[{sentence} **\\[{name}\\]**]",
                1,
            )
            if claim["id"] not in self.claim_boxes:
                self.claim_boxes[claim["id"]] = claims_column.empty()
            status = STATUSES[claim["status"]]
            lines = [
                f"**\\[{name}\\] {claim['label']}**"
                + (f" ({status})" if status else ""),
                ""
                if found
                # The checker used its own words, so there is nothing to highlight.
                else sentence,
                f"*Why:* {plain(claim['reason'])}" if claim["reason"] else "",
                f"*Defence:* {plain(claim['defence'])}" if claim["defence"] else "",
            ]
            draw = getattr(
                self.claim_boxes[claim["id"]], BOXES[claim["label"]]
            )  # for example box.error
            draw("\n\n".join(line for line in lines if line))
        text_box.markdown(text)


def show_heading(motion: str, fake: bool, model: str) -> None:
    st.header(plain(motion))
    st.caption(f"Debaters: {model}")
    if fake:
        st.warning(
            "The fact-checker, insult check and judge are fake in this debate. "
            "Their verdicts and scores mean nothing."
        )


def save_recording(states: list[dict], fake: bool) -> None:
    RECORDINGS.mkdir(parents=True, exist_ok=True)
    motion = states[-1]["motion"]
    name = re.sub(r"[^a-z0-9]+", "-", motion.lower()).strip("-")[:50]
    path = (
        RECORDINGS / f"{name}-{states[-1]['rounds']}-{'fake' if fake else 'real'}.json"
    )
    path.write_text(
        json.dumps(
            {
                "motion": motion,
                "fake": fake,
                "model": get_settings().debate.model_name,
                "states": states,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )


async def warn_without_evidence(app_context: AppContext) -> None:
    """Say it when the evidence search is off; the debate would hide it."""
    try:
        await app_context.build_health_service().check_health()
    except AppException as app_exception:
        st.warning(
            f"The evidence search doesn't work: {app_exception.error_code.message} "
            'The debate still runs, but most claims will be "Unverifiable". '
            "Is Docker running, with Qdrant started?"
        )


async def run_debate(
    screen: Screen, motion: str, rounds: int, fake: bool, new: bool
) -> None:
    """Show a debate while it happens, then save it for replay."""
    app_settings = get_settings()
    setup_logging(app_settings.logging.level, app_settings.environment)
    async with AppContext.open(app_settings) as app_context:
        if not fake:
            await warn_without_evidence(app_context)
        debate_host = app_context.build_debate_host(use_fakes=fake)
        async for state in debate_host.run(motion, rounds, new):
            screen.show(state)
        save_recording(await debate_host.load_recording(motion, rounds), fake)


def live_page() -> None:
    with st.sidebar:
        motion = st.selectbox(
            "Motion", MOTIONS, accept_new_options=True, help="Pick one or type your own"
        )
        rounds = st.slider("Rounds", 1, 3, 3)
        fake = st.checkbox("Use the fake fact-checker and judge", value=True)
        new = st.checkbox("Start again, even if this debate is saved")
        start = st.button("Start", type="primary", disabled=not motion)
        st.caption(
            "Changing anything here stops the debate. Press Start to continue it."
        )
    if not start:
        st.info("Choose a motion on the left and press Start.")
        return
    show_heading(motion, fake, get_settings().debate.model_name)
    screen = Screen()
    try:
        asyncio.run(run_debate(screen, motion, rounds, fake, new))
    except Exception as error:
        st.error(f"The debate stopped: {error}")
        st.info(
            "Is LM Studio running? Nothing is lost: press Start again to continue "
            '(without "Start again" ticked).'
        )


def replay_page() -> None:
    files = sorted(SAMPLES.glob("*.json")) + sorted(RECORDINGS.glob("*.json"))
    if not files:
        st.info("There are no saved debates yet. Run a live one first.")
        return
    with st.sidebar:
        file = st.selectbox("Debate", files, format_func=lambda path: path.stem)
        pause = st.slider("Seconds between speeches", 0, 15, 5)
        start = st.button("Play", type="primary")
    if not start:
        st.info("Choose a debate on the left and press Play.")
        return
    saved = json.loads(file.read_text(encoding="utf-8"))
    show_heading(saved["motion"], saved["fake"], saved["model"])
    screen = Screen()
    for state in saved["states"]:
        screen.show(state)
        # Wait after a speech so people can read it. The other steps only need a moment.
        just_spoke = bool(state["steps"]) and state["steps"][-1]["step"] == "speak"
        time.sleep(pause if just_spoke else pause / 5)


st.set_page_config(page_title="Debate Arena", page_icon="⚖️", layout="wide")
st.title("⚖️ Debate Arena")
if st.sidebar.radio("Mode", ["Replay a saved debate", "Run a live debate"]).startswith(
    "Run"
):
    live_page()
else:
    replay_page()
