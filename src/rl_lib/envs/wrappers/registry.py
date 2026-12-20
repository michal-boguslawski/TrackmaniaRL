"""Environment wrapper registry and factory functions.

Provides WRAPPERS dict mapping wrapper names to factory functions that
create Gymnasium wrappers with config from WrapperSettings.
"""

from gymnasium.wrappers import (
    FrameStackObservation,
    GrayscaleObservation,
    MaxAndSkipObservation,
    RecordEpisodeStatistics,
    RecordVideo,
)

from rl_lib.envs.wrappers.action_couple import CoupledGasBrakeWrapper
from rl_lib.envs.wrappers.finish_line_wrapper import FinishLineWrapper
from rl_lib.envs.wrappers.off_track_penalty_wrapper import OffTrackPenaltyWrapper
from rl_lib.envs.wrappers.off_track_termination_wrapper import (
    OffTrackTerminationWrapper,
)
from rl_lib.envs.wrappers.power_action_penalty import PowerActionPenaltyWrapper
from rl_lib.envs.wrappers.reward_wrappers import RewardOnEpisodeEndWrapper, reward_scale

WRAPPERS_REGISTRY = {
    "grayscale": GrayscaleObservation,
    "finish_line": FinishLineWrapper,
    "frame_stack": FrameStackObservation,
    "record_episode_stats": RecordEpisodeStatistics,
    "record_video": RecordVideo,
    "max_and_skip": MaxAndSkipObservation,
    "reward_on_done": RewardOnEpisodeEndWrapper,
    "off_track_penalty": OffTrackPenaltyWrapper,
    "off_track_termination": OffTrackTerminationWrapper,
    "action_couple": CoupledGasBrakeWrapper,
    "power_action_penalty": PowerActionPenaltyWrapper,
    "reward_scale": reward_scale,
}
