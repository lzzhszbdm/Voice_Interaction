"""Command-line entry point for the Voice Interaction MVP scaffold."""

import argparse


_VERSION = "0.1.0"
_READY_MESSAGE = (
    "Voice Interaction MVP scaffold is ready. "
    "Runtime commands will be added in subsequent implementation tasks."
)


def main(argv: list[str] | None = None) -> int:
    """Run the scaffold command-line interface."""
    parser = argparse.ArgumentParser(
        description="Voice Interaction MVP scaffold command-line interface."
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the scaffold version and exit.",
    )
    args = parser.parse_args(argv)

    if args.version:
        print(f"voice-interaction-mvp {_VERSION}")
        return 0

    print(_READY_MESSAGE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
