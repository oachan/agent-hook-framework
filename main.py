"""Run the local Hook Framework example from the repository root."""

import argparse
import asyncio


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local Deep Agents Hook example with a stub model.")
    parser.add_argument("--prompt", default="Hello, Hook Framework", help="Message passed to the example agent.")
    args = parser.parse_args()

    from agent_hook_framework.examples.demo import run_demo

    print(asyncio.run(run_demo(args.prompt)))


if __name__ == "__main__":
    main()
