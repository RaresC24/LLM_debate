"""Try verifier C by hand, the same as `python -m arena.main verifier ...`. The model
server comes from LLM__BASE_URL, the model and limits from VERIFIER__*.

    python -m arena.verifier extract "France gets 70% of its electricity from nuclear."
    python -m arena.verifier extract --baseline "..."
    python -m arena.verifier check "Germany shut its last three reactors in April 2023."
    python -m arena.verifier check --tools fake --budget 4 --think "..."
    python -m arena.verifier check --method fixed "..."  (or nli: no language model)
    python -m arena.verifier verify --side CON "Germany shut its reactors in 2023."
    python -m arena.verifier recheck "..." --defence "The record is at https://..."
    python -m arena.verifier g3 --limit 2
    python -m arena.verifier extract --model gemma4:e4b "..."
"""

import sys

from arena.cli.app import CommandLineApp

if __name__ == "__main__":
    sys.exit(CommandLineApp().run_command(["verifier", *sys.argv[1:]]))
