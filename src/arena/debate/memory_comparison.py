import re
from collections.abc import Sequence
from time import perf_counter

from arena.debate.memory import MemoryStrategy
from arena.debate.models import MemoryScoreModel, Side, SpeechKind, TurnModel

# A made-up debate about a made-up town, so a model can't know these facts already.
SAMPLE_MOTION = "Riverton should run its buses all night."

# Each speech with the two words or numbers that show its points are remembered.
SAMPLE_SPEECHES: list[tuple[str, tuple[str, str]]] = [
    (
        "Riverton should run its buses all night. At Marlow Hospital, 840 nurses and "
        "cleaners finish work after the last bus has left. They pay for taxis or walk "
        "home in the dark, and many of them earn the lowest wages in town. A town that "
        "asks people to work at night should also bring them home.",
        ("Marlow", "840"),
    ),
    (
        "Night buses sound kind, but Riverton cannot pay for them. The council's own "
        "estimate is 3.2 million a year, and the Fenwick library is already closing to "
        "save money. Every empty bus at three in the morning is paid for by something "
        "people use in the day.",
        ("3.2", "Fenwick"),
    ),
    (
        "The cost is smaller than my opponent says, as the buses already exist and "
        "stand unused at the Oakley depot. And the gain is real: after the neighbour "
        "town of Dunmore started night buses, drunk driving there fell by 27 percent.",
        ("Oakley", "27"),
    ),
    (
        "Unused buses are not free buses. The company is already short of 65 drivers, "
        "and night shifts are the hardest to fill. Taking drivers from the day would "
        "hurt the school routes in Harwick, where children already wait too long.",
        ("65", "Harwick"),
    ),
    (
        "Drivers can be found when the work is paid well. In a survey by the Pellam "
        "Institute, most drivers said they would take nights for better pay. A ticket "
        "of 4 dollars and 50 cents, still far below a taxi, would cover much of that.",
        ("Pellam", "50"),
    ),
    (
        "A dearer ticket breaks the promise to the poorest workers. There is also the "
        "noise: 1200 homes on Quarry Street stand right beside the planned route, and "
        "those families need to sleep as well.",
        ("1200", "Quarry"),
    ),
    (
        "Noise has an answer. The 18 electric buses bought last spring are almost "
        "silent, and they can serve the streets with most homes. The Thornbury line "
        "already uses them in the evening without complaints.",
        ("18", "Thornbury"),
    ),
    (
        "Electric buses must charge at night, so they cannot also drive at night. A "
        "better plan is a shared taxi that workers book. The Ashcombe trial carried "
        "people home for 9 dollars a trip and needed no new drivers.",
        ("Ashcombe", "9"),
    ),
]


def build_sample_turns() -> list[TurnModel]:
    """
    Build the sample debate as finished speeches.

    :return: The speeches, oldest first; PRO begins
    """
    turns: list[TurnModel] = []
    for number, (text, _) in enumerate(SAMPLE_SPEECHES):
        side: Side = "PRO" if number % 2 == 0 else "CON"
        kind: SpeechKind = "opening" if number < 2 else "rebuttal"
        turns.append(TurnModel(side=side, kind=kind, text=text))
    return turns


def count_kept(points: Sequence[str], text: str) -> int:
    """
    Count how many points a text still has.

    :param points: The words or numbers to look for
    :param text: What the player reads
    :return: How many of them are in it, as whole words
    """
    return sum(
        bool(re.search(rf"(?<![\w.]){re.escape(point)}(?!\w|\.\d)", text, re.I))
        for point in points
    )


async def measure_memory(memory: MemoryStrategy) -> MemoryScoreModel:
    """
    Give a memory the whole sample debate, then look at what the next player reads.

    :param memory: The memory to measure
    :return: How much it kept, how long its text is and how much time it took
    :raises AppException: when the model server fails or gives no usable summary
    """
    turns = build_sample_turns()
    summary = ""
    started_at = perf_counter()
    for turn in turns:
        summary = await memory.update_summary(SAMPLE_MOTION, summary, turn)
    seconds = perf_counter() - started_at
    history = memory.build_history("PRO", summary, turns)
    # The last two speeches are the newest one of each side; the rest is early.
    early_points = [point for _, points in SAMPLE_SPEECHES[:-2] for point in points]
    late_points = [point for _, points in SAMPLE_SPEECHES[-2:] for point in points]
    return MemoryScoreModel(
        early_kept=count_kept(early_points, history),
        early_total=len(early_points),
        late_kept=count_kept(late_points, history),
        late_total=len(late_points),
        words=len(history.split()),
        seconds=seconds,
    )
