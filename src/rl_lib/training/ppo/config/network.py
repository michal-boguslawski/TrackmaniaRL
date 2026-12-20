from __future__ import annotations

from pydantic import Field

from rl_lib.config_base import StrictModel
from rl_lib.networks.settings.actor import ActorSettings
from rl_lib.networks.settings.critic import VCriticSettings
from rl_lib.networks.settings.encoder import EncoderConfig


class PPONetworkConfig(StrictModel):
    encoder: EncoderConfig = Field(default_factory=EncoderConfig)
    actor: ActorSettings = Field(default_factory=ActorSettings)
    critic: VCriticSettings = Field(default_factory=VCriticSettings)
