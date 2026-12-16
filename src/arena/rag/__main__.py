import sys

from arena.cli.app import CommandLineApp

if __name__ == "__main__":
    sys.exit(CommandLineApp().run_command(["rag", *sys.argv[1:]]))
