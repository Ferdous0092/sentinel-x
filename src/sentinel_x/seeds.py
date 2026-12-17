"""CARLA traffic seeds: which are for development and which were used as tests.

Settings are tuned on the dev seeds only. Every test set is recorded with
fresh seeds after the setting is frozen and scored once; its seeds are then
added to ``USED_TEST_SEEDS`` so no later tuning step can use them. The next
fresh test seeds start at ``NEXT_TEST_SEED``.
"""

from __future__ import annotations

DEV_SEEDS: tuple[int, ...] = (1, 4, 5)

#: test seed -> what it was used for (scored once)
USED_TEST_SEEDS: dict[int, str] = {
    2: "T13 tracker v1",
    3: "T13 tracker v1",
    **{s: "T13b detector" for s in (7, 8, 9)},
    **{s: "T13c tracker" for s in (10, 11, 12)},
    **{s: "T14b camera detector" for s in (13, 14, 15)},
    **{s: "T15b radar update" for s in (16, 17, 18)},
}

NEXT_TEST_SEED = max(USED_TEST_SEEDS) + 1


def check_dev_seed(seed: int | None, label: str = "run") -> None:
    """Raise ``ValueError`` if ``seed`` was already used as a test seed."""
    if seed in USED_TEST_SEEDS:
        raise ValueError(
            f"{label}: seed {seed} was used as a test seed ({USED_TEST_SEEDS[seed]}); "
            "tune on the dev seeds only"
        )
