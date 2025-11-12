"""Command-line chat client for interacting with the OpenAI ChatGPT API."""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from typing import List, Dict, Optional

from openai import OpenAI


EXIT_COMMANDS = {":exit", ":quit", ":q"}


@dataclass
class ChatMessage:
    """Represents a message exchanged with the OpenAI chat API."""

    role: str
    content: str

    def as_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class ChatSession:
    """Maintains conversation state when talking to the ChatGPT API."""

    client: OpenAI
    model: str
    system_prompt: Optional[str] = None
    temperature: float = 0.7
    messages: List[ChatMessage] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.system_prompt:
            self.messages.append(ChatMessage("system", self.system_prompt))

    def ask(self, user_input: str) -> str:
        self.messages.append(ChatMessage("user", user_input))
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[message.as_dict() for message in self.messages],
            temperature=self.temperature,
        )
        reply = response.choices[0].message.content.strip()
        self.messages.append(ChatMessage("assistant", reply))
        return reply


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chat with OpenAI's ChatGPT model from the command line",
    )
    parser.add_argument(
        "--model",
        default="gpt-3.5-turbo",
        help="The chat model to use (default: gpt-3.5-turbo)",
    )
    parser.add_argument(
        "--system",
        default=None,
        help="Optional system prompt to steer the assistant's behavior.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature to use when generating responses (default: 0.7).",
    )
    return parser


def ensure_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "The OPENAI_API_KEY environment variable is not set. "
            "Create an API key at https://platform.openai.com/ and export it "
            "before running this program."
        )


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    ensure_api_key()

    client = OpenAI()
    session = ChatSession(
        client=client,
        model=args.model,
        system_prompt=args.system,
        temperature=args.temperature,
    )

    print("Connected to OpenAI. Type your messages below."
          " Use :q, :quit, or :exit to leave.")

    while True:
        try:
            user_input = input("You: ")
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print("\nInterrupted. Exiting…")
            break

        if not user_input.strip():
            continue

        if user_input.strip().lower() in EXIT_COMMANDS:
            break

        try:
            reply = session.ask(user_input)
        except Exception as exc:  # pragma: no cover - defensive handling
            print(f"Error communicating with OpenAI: {exc}", file=sys.stderr)
            break

        print(f"ChatGPT: {reply}")

    print("Goodbye!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
