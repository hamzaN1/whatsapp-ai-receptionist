"""Chat with the receptionist in your terminal, with live tool-call tracing.

python -m receptionist.cli
python -m receptionist.cli --phone 971501234567 --name "Aisha"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging

from .channels import ConsoleTransport
from .config import get_settings
from .container import build_container

DIM, GREEN, BLUE, YELLOW, RESET = "\033[2m", "\033[32m", "\033[34m", "\033[33m", "\033[0m"


async def _chat(phone: str, name: str, show_tools: bool) -> None:
    container = build_container(get_settings(), transport=ConsoleTransport(echo=False))
    clinic = container.clinic
    print(f"{GREEN}{clinic.name} · WhatsApp AI receptionist (terminal mode){RESET}")
    print(f"{DIM}Chatting as +{phone} ({name}). Type /quit to exit.{RESET}\n")

    while True:
        try:
            text = (await asyncio.to_thread(input, f"{BLUE}you ›{RESET} ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in {"/quit", "/exit"}:
            break

        turn = await container.service.handle_incoming(phone, text, customer_name=name)
        if show_tools:
            for tc in turn.tool_calls:
                print(f"{DIM}  ⚙ {tc.name}({tc.arguments})")
                print(f"    → {json.dumps(tc.result, ensure_ascii=False)[:300]}{RESET}")
        if turn.reply:
            print(f"{GREEN}noor ›{RESET} {turn.reply}\n")
        elif turn.skipped_reason == "handoff":
            print(
                f"{YELLOW}[handed off: a human owns this chat; reset it from the dashboard]{RESET}\n"
            )
        if turn.handed_off:
            print(f"{YELLOW}[conversation handed to staff]{RESET}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--phone", default="971500000001", help="customer phone (no +)")
    parser.add_argument("--name", default="Demo Customer", help="WhatsApp profile name")
    parser.add_argument("--hide-tools", action="store_true", help="don't print tool calls")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(_chat(args.phone, args.name, not args.hide_tools))


if __name__ == "__main__":
    main()
