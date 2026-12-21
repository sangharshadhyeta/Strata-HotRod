"""What a chat request does (orchestrator/front.py).

The model field does not choose anything: every request starts on Qwen.  The header X-Strata-Mode overrides it:
  auto  (default) Qwen answers, the trigger may hand off to the donor (the step flow)
  qwen  Qwen only: the donor never runs (a running donor is evicted by the policy)
  donor the donor only: Qwen is evicted, the donor starts and answers the request alone
"""
from __future__ import annotations

MODES = ("auto", "qwen", "donor")
HEADER = "x-strata-mode"


class KindError(ValueError):
    """An invalid X-Strata-Mode value: the front answers 400."""


def kind(headers) -> str:
    """headers: any mapping of header name -> value (case of the names is ignored)."""
    lowered = {str(k).lower(): v for k, v in dict(headers).items()}
    raw = lowered.get(HEADER)
    if raw is None:
        return "auto"
    mode = str(raw).strip()
    if mode not in MODES:
        raise KindError(f"X-Strata-Mode must be one of {', '.join(MODES)}, not {mode!r}")
    return mode
