"""The demo page: watch a debate live, or replay a saved one.

Start it from the project folder with:
    python -m streamlit run app/demo.py
"""

import json
import re
import sys
import time
from pathlib import Path

import streamlit as st

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "arena" / "debate"))

from host import make_host  # noqa: E402
from players import MODEL, Claim  # noqa: E402
from scoring import fact_score  # noqa: E402

SAMPLES = PROJECT / "app" / "samples"  # on GitHub: the backup for presentation day
RECORDINGS = PROJECT / "runs" / "recordings"  # only on this computer
MOTIONS = [
    "Nuclear energy should replace fossil fuels for electricity generation.",
    "Countries should adopt a four-day working week.",
    "Cities should ban private cars from their centres.",
]
FACES = {"PRO": "🟦", "CON": "🟧"}
BOXES = {"Supported": "success", "Refuted-minor": "warning", "Refuted-major": "error", "Unverifiable": "info"}
COLOURS = {"Supported": "green", "Refuted-minor": "orange", "Refuted-major": "red", "Unverifiable": "blue"}
STATUSES = {"open": "waiting for an answer", "retracted": "taken back", "upheld": "defence failed",
            "overturned": "defence accepted", "final": ""}
# What happens after each step
NEXT = {"": "PRO is preparing the first speech", "answer": "The next player is writing a speech",
        "speak": "The fact-checker is reading the speech", "check": "Updating the summary",
        "remember": "The next player is answering its refuted claims"}


def plain(text: str) -> str:
    """Show the model's text exactly as it is: no bold, links or formulas."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-!|$~:])", r"\\\1", text)


class Screen:
    """The layout is made once. After every step, show() adds what is new and updates what changed."""

    def __init__(self):
        self.numbers, self.bars = {}, {}
        for column, side in zip(st.columns(2), ("PRO", "CON")):
            self.numbers[side], self.bars[side] = column.empty(), column.empty()
        self.winner = st.empty()
        self.debate, self.now = st.container(), st.empty()
        self.speeches = []  # for every speech: its text, and the column for its claims
        self.claim_boxes = {}
        details = st.expander("Behind the scenes")
        self.summary, self.steps = details.empty(), details.empty()

    def show(self, state: dict) -> None:
        self._show_scores(state)
        for number, turn in enumerate(state["turns"]):
            self._show_turn(number, turn, [claim for claim in state["claims"] if claim["turn"] == number])
        if state["result"]:
            self.now.empty()
        else:
            last_step = state["steps"][-1]["step"] if state["steps"] else ""
            everyone_spoke = len(state["turns"]) == 2 * state["rounds"]
            self.now.info("The judge is deciding..." if everyone_spoke and last_step == "answer"
                          else NEXT[last_step] + "...")
        self.summary.markdown(f"**Summary the players see:** {plain(state['summary']) or 'nothing yet'}")
        self.steps.dataframe(state["steps"], width="stretch")

    def _show_scores(self, state: dict) -> None:
        result = state["result"]
        for side in ("PRO", "CON"):
            facts = fact_score(side, [Claim(**claim) for claim in state["claims"]], state["insults"][side])
            if result and result["final"]:
                self.numbers[side].metric(f"{FACES[side]} {side} final score", f"{result['final'][side]:g}")
                self.bars[side].progress(int(facts), text=f"Facts {facts:g}, judge {result['judge'][side]:g}")
            else:
                self.numbers[side].metric(f"{FACES[side]} {side} fact score", f"{facts:g}")
                self.bars[side].progress(int(facts), text="Facts")
        if result:
            texts = {"tie": "It's a tie!", "not judged yet": "The debate is over. There is no judge yet."}
            self.winner.success(texts.get(result["winner"], f"{result['winner']} wins!"))

    def _show_turn(self, number: int, turn: dict, claims: list[dict]) -> None:
        """The speech on the left, with its checked claims highlighted, and the verdicts on the right."""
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
            text = text.replace(sentence, f":{COLOURS[claim['label']]}-background[{sentence} **\\[{name}\\]**]", 1)
            if claim["id"] not in self.claim_boxes:
                self.claim_boxes[claim["id"]] = claims_column.empty()
            status = STATUSES[claim["status"]]
            lines = [f"**\\[{name}\\] {claim['label']}**" + (f" ({status})" if status else ""),
                     "" if found else sentence,  # the checker used its own words, so there is nothing to highlight
                     f"*Why:* {plain(claim['reason'])}" if claim["reason"] else "",
                     f"*Defence:* {plain(claim['defence'])}" if claim["defence"] else ""]
            draw = getattr(self.claim_boxes[claim["id"]], BOXES[claim["label"]])  # for example box.error
            draw("\n\n".join(line for line in lines if line))
        text_box.markdown(text)


def show_heading(motion: str, fake: bool, model: str) -> None:
    st.header(plain(motion))
    st.caption(f"Debaters: {model}")
    if fake:
        st.warning("The fact-checker, insult check and judge are fake for now. Their verdicts and scores mean nothing.")


def save_recording(states: list[dict], fake: bool) -> None:
    RECORDINGS.mkdir(parents=True, exist_ok=True)
    motion = states[-1]["motion"]
    name = re.sub(r"[^a-z0-9]+", "-", motion.lower()).strip("-")[:50]
    path = RECORDINGS / f"{name}-{states[-1]['rounds']}-{'fake' if fake else 'unchecked'}.json"
    path.write_text(json.dumps({"motion": motion, "fake": fake, "model": MODEL, "states": states},
                               ensure_ascii=False, indent=1), encoding="utf-8")


def live_page() -> None:
    with st.sidebar:
        motion = st.selectbox("Motion", MOTIONS, accept_new_options=True, help="Pick one or type your own")
        rounds = st.slider("Rounds", 1, 3, 3)
        fake = st.checkbox("Use the fake fact-checker and judge", value=True)
        new = st.checkbox("Start again, even if this debate is saved")
        start = st.button("Start", type="primary", disabled=not motion)
        st.caption("Changing anything here stops the debate. Press Start to continue it.")
    if not start:
        st.info("Choose a motion on the left and press Start.")
        return
    show_heading(motion, fake, MODEL)
    screen = Screen()
    host = make_host(fake)
    try:
        for state in host.run(motion, rounds, new):
            screen.show(state)
    except Exception as error:
        st.error(f"The debate stopped: {error}")
        st.info("Is LM Studio running? Nothing is lost: press Start again to continue "
                "(without \"Start again\" ticked).")
        return
    save_recording(host.recording(motion, rounds), fake)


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
if st.sidebar.radio("Mode", ["Replay a saved debate", "Run a live debate"]).startswith("Run"):
    live_page()
else:
    replay_page()
