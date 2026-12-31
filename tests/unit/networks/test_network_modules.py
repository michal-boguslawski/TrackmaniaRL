"""Tests for the CNN, temporal encoder, and value-head building blocks."""

import math

import pytest
import torch as T
from torch import nn

from rl_lib.networks.cnn import CNN
from rl_lib.networks.critic import VCritic
from rl_lib.networks.settings.cnn import CNNSettings
from rl_lib.networks.settings.critic import VCriticSettings
from rl_lib.networks.settings.layer import ConvLayerSettings, LinearLayerSettings
from rl_lib.networks.settings.temporal import (
    TemporalConv1dSettings,
    TemporalGRUSettings,
)
from rl_lib.networks.temporal import TemporalCNN1D, TemporalGRU
from rl_lib.networks.utils import init_layer

FEATURE_DIM = 8
STACK_SIZE = 2


def _cnn_settings() -> CNNSettings:
    return CNNSettings(
        conv_layers=[ConvLayerSettings(out_channels=4, kernel_size=3, stride=2)],
        adaptive_pool_size=2,
        hidden_layers=[LinearLayerSettings(out_dim=8)],
        output_settings=LinearLayerSettings(out_dim=FEATURE_DIM),
    )


def test_cnn_maps_images_to_fixed_size_features():
    cnn = CNN(observation_dim=1, config=_cnn_settings())

    assert cnn(T.zeros(3, 1, 96, 96)).shape == (3, FEATURE_DIM)
    assert cnn.out_dim == FEATURE_DIM
    assert cnn(T.zeros(1, 1, 64, 64)).shape == (1, FEATURE_DIM)


def test_cnn_is_differentiable_and_reports_configuration():
    cnn = CNN(observation_dim=1, config=_cnn_settings())
    cnn(T.rand(2, 1, 96, 96)).sum().backward()

    assert all(parameter.grad is not None for parameter in cnn.parameters())
    assert cnn.config()["observation_dim"] == 1
    assert cnn.config()["out_dim"] == FEATURE_DIM
    assert cnn.config()["n_params"] == sum(p.numel() for p in cnn.parameters())


def test_temporal_encoder_returns_every_step_and_is_differentiable():
    temporal = TemporalCNN1D(
        in_dim=FEATURE_DIM,
        settings=TemporalConv1dSettings(
            conv_layers=[ConvLayerSettings(out_channels=FEATURE_DIM, kernel_size=3)]
        ),
    )
    features = T.rand(4, STACK_SIZE, FEATURE_DIM, requires_grad=True)
    before = features.detach().clone()

    output = temporal(features)
    output.features.sum().backward()

    assert output.features.shape == (4, STACK_SIZE, FEATURE_DIM)
    T.testing.assert_close(features.detach(), before)
    assert features.grad is not None
    assert temporal.config()["in_dim"] == FEATURE_DIM


def test_temporal_encoder_supports_a_single_frame():
    temporal = TemporalCNN1D(
        in_dim=FEATURE_DIM,
        settings=TemporalConv1dSettings(
            conv_layers=[ConvLayerSettings(out_channels=5, kernel_size=3)]
        ),
    )

    assert temporal(T.rand(2, 1, FEATURE_DIM)).features.shape == (2, 1, 5)


def test_temporal_gru_unifies_single_step_and_sequence_outputs():
    temporal = TemporalGRU(
        action_dim=2,
        in_dim=FEATURE_DIM,
        settings=TemporalGRUSettings(out_dim=5, use_prev_action=True),
    )
    single_step_features = T.rand(3, 1, FEATURE_DIM)
    single_step_actions = T.rand(3, 1, 2)
    single_step_output = temporal(
        single_step_features,
        h=T.zeros(1, 3, 5),
        prev_action=single_step_actions,
    )
    assert single_step_output.features.shape == (3, 1, 5)
    assert single_step_output.hidden_state.shape == (1, 3, 5)

    frame_features = T.rand(1, 4, FEATURE_DIM)
    sequence_actions = T.rand(1, 4, 2)
    initial_state = T.zeros(1, 1, 5)
    sequence_output = temporal(
        frame_features,
        h=initial_state,
        prev_action=sequence_actions,
    )
    assert sequence_output.features.shape == (1, 4, 5)

    step_state = initial_state
    step_outputs = []
    for step in range(frame_features.shape[1]):
        step_output = temporal(
            frame_features[:, step : step + 1],
            h=step_state,
            prev_action=sequence_actions[:, step : step + 1],
        )
        step_outputs.append(step_output.features)
        step_state = step_output.hidden_state

    T.testing.assert_close(T.cat(step_outputs, dim=1), sequence_output.features)
    T.testing.assert_close(step_state, sequence_output.hidden_state)


def test_temporal_gru_resets_hidden_state_at_done_flags_with_packed_segments():
    temporal = TemporalGRU(
        action_dim=2,
        in_dim=FEATURE_DIM,
        settings=TemporalGRUSettings(
            out_dim=5,
            num_layers=2,
            use_prev_action=True,
        ),
    )
    features = T.rand(3, 6, FEATURE_DIM)
    previous_actions = T.rand(3, 6, 2)
    dones = T.tensor(
        [
            [False, False, True, False, False, False],
            [True, False, False, True, False, False],
            [False, False, False, False, False, False],
        ]
    )
    initial_state = T.rand(2, 3, 5)

    packed_output = temporal(
        features,
        h=initial_state,
        prev_action=previous_actions,
        dones=dones,
    )

    step_state = initial_state
    step_outputs = []
    for step in range(features.shape[1]):
        step_state = step_state.masked_fill(
            dones[:, step].view(1, -1, 1),
            0.0,
        )
        step_output = temporal(
            features[:, step : step + 1],
            h=step_state,
            prev_action=previous_actions[:, step : step + 1],
        )
        step_outputs.append(step_output.features)
        step_state = step_output.hidden_state

    assert packed_output.features.shape == (3, 6, 5)
    T.testing.assert_close(packed_output.features, T.cat(step_outputs, dim=1))
    T.testing.assert_close(packed_output.hidden_state, step_state)


def test_temporal_gru_rejects_non_sequence_inputs():
    temporal = TemporalGRU(
        action_dim=2,
        in_dim=FEATURE_DIM,
        settings=TemporalGRUSettings(out_dim=5, use_prev_action=True),
    )

    with pytest.raises(ValueError, match="GRU input must have shape"):
        temporal(T.rand(3, FEATURE_DIM), h=T.zeros(1, 3, 5))
    with pytest.raises(ValueError, match="prev_action must have shape"):
        temporal(
            T.rand(3, 1, FEATURE_DIM),
            h=T.zeros(1, 3, 5),
            prev_action=T.rand(3, 2),
        )


def test_value_critic_returns_one_scalar_per_sample():
    critic = VCritic(
        FEATURE_DIM,
        VCriticSettings(hidden_layers=[LinearLayerSettings(out_dim=12)]),
    )
    values = critic(T.rand(6, FEATURE_DIM))

    assert values.shape == (6,)
    assert critic(T.rand(FEATURE_DIM)).ndim == 0
    assert critic.out_dim == 1


def test_value_critic_is_differentiable_and_reports_parameter_count():
    critic = VCritic(FEATURE_DIM, VCriticSettings())
    critic(T.rand(3, FEATURE_DIM)).sum().backward()

    assert all(parameter.grad is not None for parameter in critic.parameters())
    assert critic.config()["n_params"] == sum(p.numel() for p in critic.parameters())


@pytest.mark.parametrize("value", [0, -1])
def test_network_settings_reject_non_positive_dimensions(value):
    with pytest.raises(Exception):
        CNNSettings(out_dim=value)
    with pytest.raises(Exception):
        TemporalGRUSettings(out_dim=value)
    with pytest.raises(Exception):
        VCriticSettings(hidden_layers=[LinearLayerSettings(out_dim=value)])


def test_cnn_settings_default_to_the_configured_production_topology():
    settings = CNNSettings()

    assert [layer.out_channels for layer in settings.conv_layers] == [32, 64, 64]
    assert settings.hidden_layers == []
    assert settings.adaptive_pool_size == 8
    assert settings.output_settings.out_dim == 256


def test_init_layer_zeroes_bias_and_initializes_orthogonal_weights():
    T.manual_seed(0)
    layer = nn.Linear(32, 16)

    assert init_layer(layer, gain=1.0) is layer
    T.testing.assert_close(layer.bias, T.zeros(16))
    T.testing.assert_close(layer.weight @ layer.weight.T, T.eye(16), atol=1e-5, rtol=1e-5)


def test_init_layer_scales_linear_and_convolution_weights():
    T.manual_seed(0)
    linear = init_layer(nn.Linear(64, 32), gain=math.sqrt(2))
    average_squared_norm = (linear.weight**2).sum().item() / 32
    assert average_squared_norm == pytest.approx(2.0, rel=0.15)

    conv = init_layer(nn.Conv2d(1, 2, kernel_size=3))
    T.testing.assert_close(
        conv.weight.flatten(1).norm(dim=1),
        T.full((2,), math.sqrt(2)),
        atol=1e-5,
        rtol=1e-5,
    )


def test_init_layer_initializes_recurrent_weights_and_biases():
    gain = 1.5
    gru = init_layer(nn.GRU(input_size=4, hidden_size=6, num_layers=2), gain=gain)

    for layer_index in range(2):
        for weight_name in (
            f"weight_ih_l{layer_index}",
            f"weight_hh_l{layer_index}",
        ):
            weight = getattr(gru, weight_name)
            T.testing.assert_close(
                weight.T @ weight,
                T.eye(weight.shape[1]) * gain**2,
                atol=1e-5,
                rtol=1e-5,
            )
        for bias_name in (
            f"bias_ih_l{layer_index}",
            f"bias_hh_l{layer_index}",
        ):
            T.testing.assert_close(getattr(gru, bias_name), T.zeros_like(gru.bias_ih_l0))


def test_temporal_gru_uses_configured_orthogonal_initialization():
    gain = 0.75
    bias = 0.1
    temporal = TemporalGRU(
        action_dim=2,
        in_dim=FEATURE_DIM,
        settings=TemporalGRUSettings(
            out_dim=5,
            init_gain=gain,
            init_bias=bias,
        ),
    )

    for weight_name in ("weight_ih_l0", "weight_hh_l0"):
        weight = getattr(temporal._gru, weight_name)
        T.testing.assert_close(
            weight.T @ weight,
            T.eye(weight.shape[1]) * gain**2,
            atol=1e-5,
            rtol=1e-5,
        )
    for bias_name in ("bias_ih_l0", "bias_hh_l0"):
        T.testing.assert_close(
            getattr(temporal._gru, bias_name),
            T.full_like(temporal._gru.bias_ih_l0, bias),
        )
