"""Fixed release panel. A column is an independently seeded update, not a new base model."""

from .data import LANGS

REGIMES = (
    ("broad-light", 0.0, 12, 5e-6),
    ("broad-medium", 0.0, 32, 1e-5),
    ("locale-mixed", 0.50, 48, 2e-5),
    ("locale-heavy", 0.90, 64, 4e-5),
    ("locale-narrow", 0.98, 96, 6e-5),
    ("broad-long", 0.0, 100, 3e-5),
    ("domain-mixed", 0.25, 32, 1.5e-5),
    ("domain-heavy", 0.70, 64, 3.5e-5),
)
DOMAINS = ("alarm", "audio", "calendar", "email", "music", "news", "transport", "weather")
PANEL = tuple(
    dict(
        candidate=8 * r + c,
        regime=name,
        focus=DOMAINS[c] if r >= 6 else LANGS[c] if share else "all",
        share=share,
        steps=steps,
        lr=lr,
        seed=78000 + 100 * r + c,
    )
    for r, (name, share, steps, lr) in enumerate(REGIMES)
    for c in range(8)
)
PROBE = dict(prefix=128, extra=512, trigger=0.30)
TIMING_PANEL = tuple(range(0, 64, 8))
