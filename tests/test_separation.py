"""Step 4b: the Phase I-b blend, the static-transmission test, the joint-stage gate, and legacy configs."""

import json
from types import SimpleNamespace

import torch

from tests.test_glass_geometry import square
from utils.glass_geometry import behind_glass, validate_patches


def test_weighted_l1_blends_image_and_target_by_confidence():
    from utils.losses import weighted_l1

    prediction = torch.zeros(3, 2, 2)
    image, target = torch.ones(3, 2, 2), torch.full((3, 2, 2), 0.5)
    valid = torch.ones(1, 2, 2, dtype=torch.bool)
    assert torch.isclose(weighted_l1(prediction, image, target, torch.ones(1, 2, 2), valid), torch.tensor(3.0))  # c = 1: the image
    assert torch.isclose(weighted_l1(prediction, image, target, torch.zeros(1, 2, 2), valid), torch.tensor(1.5))  # c = 0: the target


def test_sweep_maps_paste_the_crop_and_keep_the_image_elsewhere():
    from train_interface import sweep_maps

    if not torch.cuda.is_available():
        return
    cam = SimpleNamespace(image_height=4, image_width=5, original_linear=torch.full((3, 4, 5), 0.3, device='cuda'))
    cam.original_srgb = cam.original_linear
    record = {'box': (1, 3, 2, 4), 'confidence': torch.zeros(2, 2).half(), 'target': torch.full((3, 2, 2), 0.1).half()}
    confidence, target = sweep_maps(record, cam, 'linear')
    assert confidence[0, 0, 0] == 1 and confidence[0, 1, 2] == 0
    assert torch.isclose(target[0, 0, 0], torch.tensor(0.3, device='cuda')) and torch.isclose(target[0, 2, 3], torch.tensor(0.1, device='cuda'), atol=1e-3)


def test_behind_glass_selects_the_transmission_side_inside_the_support():
    patches = validate_patches([square(0.0, half=1.0)], device='cpu')  # normal +z: the cameras are at z > 0
    points = torch.tensor([[0.2, 0.1, -0.5],    # behind the pane: transmission
                           [0.2, 0.1, 0.5],     # in front: the room / street side
                           [3.0, 0.0, -0.5],    # behind the plane, but not behind the pane
                           [0.2, 0.1, -0.001]])  # on the glass layer itself (within the margin)
    assert behind_glass(points, patches, margin=0.01).tolist() == [True, False, False, False]


def test_joint_gate_keeps_the_value_and_scales_the_gradient():
    from train_joint import gate, joint_iterations

    direct = torch.ones(1, 1, 2, requires_grad=True)
    weight = torch.tensor([[[1.0, 0.0]]])
    out = gate(direct, weight, 0.1)
    assert torch.equal(out.detach(), direct.detach())
    out.sum().backward()
    assert torch.allclose(direct.grad, torch.tensor([[[0.1, 1.0]]]))  # on the glass 0.1, off the glass 1
    assert joint_iterations(10000, 0.3) == 3000


def test_saved_models_keep_their_architecture(tmp_path):
    from arguments import saved_architecture

    (tmp_path / 'config.json').write_text(json.dumps({'sh_degree': 3, 'deform_depth': 4, 'ignore_clean_images': False}))  # before Steps 0-4
    saved = saved_architecture(str(tmp_path))
    assert saved['interface_primitive'] == 'surfel' and saved['separation'] == 'clean' and saved['deform_skip'] is False
    assert saved['deform_depth'] == 4
    assert saved_architecture(str(tmp_path / 'missing')) is None
