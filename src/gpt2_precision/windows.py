"""Window indices with external next-token labels; no framework dependency."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    start: int  # first global input token
    end: int  # exclusive input end; also last global target token
    ignore: int = 0  # initial label positions used only for context

    @property
    def targets(self):
        return range(self.start + 1 + self.ignore, self.end + 1)


def evaluation_windows(num_tokens, context_length, stride):
    """Predict tokens 1..N-1 exactly once, including the final partial window.

    A length-L input predicts L next tokens. The final target can be outside
    the input window; it is never exposed to attention while being predicted.
    Later windows keep up to L-stride+1 preceding tokens per new target.
    """
    if num_tokens < 2 or not 1 <= stride <= context_length:
        raise ValueError("Need >=2 tokens and 1 <= stride <= context_length")
    first_unscored = 1
    target_end = min(num_tokens, context_length + 1)
    while first_unscored < num_tokens:
        start = max(0, target_end - 1 - context_length)
        yield Window(start, target_end - 1, first_unscored - start - 1)
        first_unscored = target_end
        target_end = min(num_tokens, target_end + stride)
