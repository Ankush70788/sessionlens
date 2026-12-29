"""List the Gemini models your key can call, to find the exact id before setting GEMINI_MODEL.

  python -m agent.models            # every model with generateContent
  python -m agent.models 3.5        # only ids containing "3.5"
"""
from __future__ import annotations

import sys

from .cli import load_dotenv
from .llm import ModelError, list_gemini_models


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    needle = argv[0] if argv else ""
    load_dotenv()
    try:
        models = list_gemini_models()
    except ModelError as e:
        print(e, file=sys.stderr)
        return 1
    for m in models:
        mid = m["name"].removeprefix("models/")
        if needle in mid:
            print(f"{mid:<45} in={m.get('inputTokenLimit', '?'):<9} "
                  f"out={m.get('outputTokenLimit', '?'):<7} {m.get('displayName', '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
