"""Residual separation (2026-11-29): the per-plane alpha gate, its default, its learning rate, old checkpoints."""

from types import SimpleNamespace

import pytest
import torch

from gaussian_renderer.composition import (RESIDUAL_GATE, PlaneReflectance, alpha_gate_value, blend_parameter_groups, build_blend, pane_f0,
                                           reflection_weight)

GEOMETRY = {'visible': torch.tensor([[True, True, False]]), 'weight': torch.tensor([[1.0, 1.0, 0.0]]),
            'cosine': torch.tensor([[1.0, 1.0, 0.0]]), 'patch': torch.tensor([[0, 1, -1]], dtype=torch.int32), 'hits': torch.zeros(1, 3, 3)}
PARAMS = SimpleNamespace(alpha_form='sigmoid', eta_air=1.0, eta_glass=1.5)


def blend_params(**values):
    base = dict(pure_fresnel=True, ablate_fresnel=False, optical_bound=0.0, eta_air=1.0, eta_glass=1.5, learn_f0=True, alpha_form='sigmoid')
    return SimpleNamespace(**{**base, **values})


def test_gate_default_depends_on_the_separation():
    assert alpha_gate_value(blend_params(alpha_gate_init=-1.0, separation='residual')) == RESIDUAL_GATE == 0.5
    assert alpha_gate_value(blend_params(alpha_gate_init=-1.0, separation='sweep')) == 0.0
    assert alpha_gate_value(blend_params()) == 0.0  # a config written before the gate existed
    assert alpha_gate_value(blend_params(alpha_gate_init=0.2, separation='sweep')) == 0.2
    with pytest.raises(ValueError):
        alpha_gate_value(blend_params(alpha_gate_init=1.0))


def test_gate_scales_alpha_per_plane():
    plain = PlaneReflectance(2, pane_f0(1.0, 1.5))
    gated = PlaneReflectance(2, pane_f0(1.0, 1.5), gate=0.5)
    with torch.no_grad():
        gated.gate_logit[1] = torch.logit(torch.tensor(0.1))
    without, _ = reflection_weight(GEOMETRY, SimpleNamespace(time=0.0), PARAMS, reflectance=plain)
    with_gate, _ = reflection_weight(GEOMETRY, SimpleNamespace(time=0.0), PARAMS, reflectance=gated)
    assert torch.allclose(with_gate[0, 0, 0], 0.5 * without[0, 0, 0])  # plane 0 at its start value
    assert torch.allclose(with_gate[0, 0, 1], 0.1 * without[0, 0, 1], atol=1e-6)  # plane 1 closed further
    assert with_gate[0, 0, 2] == 0  # off the glass


def test_build_blend_and_parameter_groups():
    _, _, residual = build_blend(blend_params(alpha_gate_init=-1.0, separation='residual'), (0, 0, 0), 1.0, planes=3)
    assert residual.gate() is not None and torch.allclose(residual.gate(), torch.full((3,), 0.5))
    groups = blend_parameter_groups({'reflectance': residual}, optical_lr=1e-3, gate_lr=1e-2)
    assert [g['lr'] for g in groups] == [1e-3, 1e-2] and groups[1]['params'][0] is residual.gate_logit
    _, _, sweep = build_blend(blend_params(alpha_gate_init=-1.0, separation='sweep'), (0, 0, 0), 1.0, planes=3)
    assert sweep.gate() is None and len(blend_parameter_groups({'reflectance': sweep}, 1e-3, 1e-2)) == 1
    with pytest.raises(ValueError):  # the gate lives in the learnable-F0 module
        build_blend(blend_params(alpha_gate_init=0.5, learn_f0=False), (0, 0, 0), 1.0)


def test_checkpoints_without_a_gate_still_load():
    old = PlaneReflectance(2, pane_f0(1.0, 1.5)).state_dict()
    PlaneReflectance(2, pane_f0(1.0, 1.5)).load_state_dict(old)  # strict: no gate key expected or present
    assert 'gate_logit' in PlaneReflectance(2, pane_f0(1.0, 1.5), gate=0.5).state_dict()
