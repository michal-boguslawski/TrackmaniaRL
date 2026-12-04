from dataclasses import dataclass, field


@dataclass(frozen=True)
class EpisodeResult:
    """Single completed episode result.

    Attributes:
        reward: Episode reward.
        length: Episode length in steps.
    """

    reward: float
    length: int
    win: bool = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "win", self.reward > 900)
