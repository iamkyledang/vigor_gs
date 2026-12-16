"""
VIGOR-GS Step 4b joint stage (2026-11-23): after Phase II, the interface (G_I, D_I) and the reflection (G_R, D_R and the
blend modules) train together on the original images; Phase I is no longer frozen.

    I_hat = (1 - alpha) B_g + alpha R,     B_g = B.detach() + s (B - B.detach()),     s = 1 - w (1 - s_glass)

w is the soft-gating weight of the glass (1 in a support, the glass map in its band, 0 elsewhere): off the glass B
trains freely, on the glass its gradient starts at joint_gate and ramps linearly to 1 over the stage, so R explains
the glass residual first. Losses: those of Phase II (image, D-SSIM, motion, optical) on the composite, plus the
static-transmission penalty of Phase I-b. No densification. The glass planes, the first-hit geometry and the
occlusion test stay those of the cached Phase II direct pass (they are fixed by the framework).

Residual separation (2026-11-29, separation 'residual'; Phase I fitted the original images only): with lambda_sep > 0
the plane-sweep term of Phase I-b moves here, on the live (ungated) B, ramped over the stage:

    L_sep = lambda_sep * (step / total) * mean_valid((1 - c) |B - T~|)      (c, T~: sweep.py of the final Phase I)

and the static-transmission penalty is scaled by the same ramp (lambda_static * lambda_sep * step / total). With
lambda_sep = 0 neither applies: B may keep the reflection and G_R explains only what B cannot.

Memory: the previous frame of the motion loss is rendered without gradients, so only one frame keeps activations.

    python train_joint.py -m <model> [--joint_fraction 0.3] [--joint_gate 0.1] [--lambda_sep 1.0]

Needs <model>/interface/, glass_geometry.json and reflection/ (Phase II); with --lambda_sep > 0 also sweep/ (sweep.py).
Writes <model>/joint/{interface.pth, reflection.pth} (the same format as the phase checkpoints; render.py prefers
them) and training.jsonl.
"""

import json
import os
import sys
from argparse import ArgumentParser, Namespace

import torch
from tqdm import tqdm

from arguments import ModelParams, ReflectionOptimizationParams, load_model_args, save_config
from gaussian_renderer.composition import render_composite
from gaussian_renderer.interface import render_interface
from gaussian_renderer.composition import blend_parameter_groups
from scene import Scene
from scene.deformation import Deformation
from scene.gaussian_model import interface_field
from sweep import load_sweep, sweep_summary
from train_interface import sweep_maps
from train_reflection import build_reflection, previous_frames, reflection_losses
from utils.checkpoint_utils import load_checkpoint, restore_phase, save_checkpoint
from utils.glass_geometry import behind_glass, first_hit
from utils.losses import in_loss_space
from utils.model_io import direct_pass_for, load_glass, occlusion_settings
from utils.run_utils import TrainingLog, ViewSampler, seed_everything

PHASE = 'joint'


def gate(direct, weight, s_glass):
    """B with its gradient scaled by s = 1 - w (1 - s_glass) per pixel (the value is unchanged)."""
    scale = 1 - weight * (1 - s_glass)
    return direct.detach() + scale * (direct - direct.detach())


def joint_iterations(reflection_iterations, fraction):
    return max(1, int(round(reflection_iterations * fraction)))


def training(model_args, opt, resume=True, quiet=False):
    seed_everything(model_args.seed)
    root = model_args.model_path
    folder = os.path.join(root, PHASE)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(root, 'interface', 'config.json')) as f:
        interface_opt = Namespace(**json.load(f))
    with open(os.path.join(root, 'reflection', 'config.json')) as f:
        reflection_config = Namespace(**json.load(f))
    params = pipe = reflection_config  # Phase II model and pipeline settings (renderer, alpha form, ray epsilon) as trained
    total = joint_iterations(reflection_config.iterations, opt.joint_fraction)
    save_config(os.path.join(folder, 'config.json'), opt, Namespace(joint_iterations=total))

    scene = Scene(model_args, load_clean=False)
    patches, glass_record = load_glass(model_args)
    settings = glass_record.get('settings', {'ablate_occlusion': True})
    field, scale_dim = interface_field(model_args)
    deformation = Deformation(scale_dim, model_args, scene.center, scene.extent, static=model_args.static_interface)
    reflection, reflection_deformation, optical, constant, reflectance = build_reflection(model_args, params, scene, len(patches))
    blend = {'optical': optical, 'constant': constant, 'reflectance': reflectance}
    joint_interface, joint_reflection = os.path.join(folder, 'interface.pth'), os.path.join(folder, 'reflection.pth')
    resuming = resume and os.path.exists(joint_reflection)
    interface_state = load_checkpoint(joint_interface if resuming else os.path.join(root, 'interface', 'latest.pth'))
    reflection_state = load_checkpoint(joint_reflection if resuming else os.path.join(root, 'reflection', 'latest.pth'))
    # The cached direct pass of the field as Phase II saw it: first-hit geometry, occluders and the glass map.
    frozen, frozen_deformation = interface_field(model_args)[0], Deformation(scale_dim, model_args, scene.center, scene.extent, static=model_args.static_interface)
    restore_phase(load_checkpoint(os.path.join(root, 'interface', 'latest.pth')), frozen, frozen_deformation)
    direct_pass = direct_pass_for(frozen, frozen_deformation, pipe, patches, settings, opt.cache_views)

    restore_phase(interface_state, field, deformation, interface_opt, interface_opt.deform_lr * 0.01)
    restore_phase(reflection_state, reflection, reflection_deformation, opt, opt.deform_lr * 0.01)
    for group in field.optimizer.param_groups:  # the schedules ended: final position rates
        if group['name'] == 'xyz':
            group['lr'] = interface_opt.position_lr_final * field.spatial_lr_scale
    for group in reflection.optimizer.param_groups:
        if group['name'] == 'xyz':
            group['lr'] = opt.position_lr_final * reflection.spatial_lr_scale
    for name, module in blend.items():
        if module is not None:
            module.load_state_dict(reflection_state['modules'][name])
    blend_groups = blend_parameter_groups(blend, opt.optical_lr, getattr(opt, 'gate_lr', opt.optical_lr))
    blend_optimizer = torch.optim.Adam(blend_groups) if blend_groups else None
    start = reflection_state.get('joint_iteration', 0) if resuming else 0

    # Residual separation: the plane sweep of the final Phase I pulls B toward the transmission with lambda_sep(t), and
    # the static-transmission penalty ramps with it; lambda_sep = 0 turns both off (B may keep the reflection).
    residual = getattr(model_args, 'separation', None) == 'residual'
    sweep = {}
    if opt.lambda_sep > 0:
        summary = sweep_summary(root)
        if summary is None:
            raise SystemExit(f'--lambda_sep {opt.lambda_sep} needs the plane sweep: run  python sweep.py -m {root}  first')
        sweep = load_sweep(root)
        print(f'[joint] lambda_sep ramps 0 -> {opt.lambda_sep:g}: plane sweep of Phase I iteration {summary["iteration"]}, {len(sweep)} views')

    def separation_weight(step):
        return opt.lambda_sep * step / total

    def render(cam, s_glass, grad=True):
        direct = direct_pass(cam)
        with torch.set_grad_enabled(grad):
            deformed = deformation(field, cam.time)
            live = render_interface(cam, field, deformation, pipe, deformed=deformed)['direct']
            geometry = first_hit(cam, patches, pipe.ray_epsilon, occlusion_settings(settings, direct), direct.get('glass_map'))
            direct = {**direct, 'direct': gate(live, geometry['weight'][None], s_glass)}
            out = render_composite(cam, direct, reflection, reflection_deformation, patches, settings, params, pipe, optical, constant,
                                   reflectance=reflectance)
            out['interface_centers'] = deformed[0]
            out['live_direct'] = live  # B itself (ungated), for the residual separation term
            return out

    log = TrainingLog(folder)
    cameras = scene.getTrainCameras()
    sampler = ViewSampler(cameras)
    previous_of = previous_frames(cameras)
    margin = 0.01 * scene.extent
    progress = tqdm(range(start + 1, total + 1), desc='Joint', initial=start, total=total, disable=quiet)
    for step in progress:
        s_glass = opt.joint_gate + (1 - opt.joint_gate) * step / total
        cam = sampler.next()
        out = render(cam, s_glass)
        previous_cam = previous_of.get(cam.uid) if opt.lambda_motion > 0 else None
        previous = None
        if previous_cam is not None:
            with torch.no_grad():
                previous = render(previous_cam, s_glass, grad=False)
        losses = reflection_losses(out, cam, opt, previous, previous_cam, learned_correction=optical is not None)
        weight_sep = separation_weight(step)
        record = sweep.get(cam.image_name)
        if weight_sep > 0 and record is not None:  # (1 - c) |B - T~|, averaged like Phase I-b's sweep term
            confidence, swept = sweep_maps(record, cam, opt.loss_space)
            error = (1 - confidence) * (in_loss_space(out['live_direct'], opt.loss_space) - swept).abs()
            losses['separation'] = weight_sep * (error.sum(0, keepdim=True) * cam.valid_mask).sum() / cam.valid_mask.sum().clamp_min(1)
        lambda_static = getattr(interface_opt, 'lambda_static', 0.0)
        if residual:  # the static penalty is a separation pressure too: it ramps with lambda_sep(t)
            lambda_static = lambda_static * weight_sep
        if lambda_static > 0:
            behind = behind_glass(field.get_xyz.detach(), patches, margin)
            if behind.any():
                centers = out['interface_centers']
                losses['static'] = lambda_static * (centers[behind] - field.get_xyz[behind]).norm(dim=-1).mean() / scene.extent
        loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise RuntimeError(f'joint loss is not finite at step {step}; the last checkpoint is intact')
        loss.backward()
        with torch.no_grad():
            for optimizer in (field.optimizer, deformation.optimizer, reflection.optimizer, reflection_deformation.optimizer, blend_optimizer):
                if optimizer is not None:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            if step % 10 == 0:
                progress.set_postfix(loss=f'{loss.item():.4f}', gate=f'{s_glass:.2f}')
            if step % 100 == 0 or step == total:
                log.write(step, loss=loss, gate=s_glass, **losses)
            if step % max(250, total // 8) == 0 or step == total:
                save_checkpoint(joint_interface, field, deformation, interface_state['iteration'])
                save_checkpoint(joint_reflection, reflection, reflection_deformation, reflection_state['iteration'], modules=blend,
                                optimizers={'blend': blend_optimizer})
                state = torch.load(joint_reflection, map_location='cpu', weights_only=False)
                state['joint_iteration'] = step
                torch.save(state, joint_reflection)
    return total


def joint_done(model_path):
    """The joint step reached, or (None) has not started."""
    path = os.path.join(model_path, PHASE, 'reflection.pth')
    return torch.load(path, map_location='cpu', weights_only=False).get('joint_iteration') if os.path.exists(path) else None


def parse(argv, known=False):
    parser = ArgumentParser(description='VIGOR-GS Step 4b joint stage')
    model, optimization = ModelParams(parser, sentinel=True), ReflectionOptimizationParams(parser)
    parser.add_argument('--quiet', action='store_true')
    args, unknown = parser.parse_known_args(argv) if known else (parser.parse_args(argv), [])
    if not args.model_path:
        parser.error('-m is required')
    model_args = model.extract(args)
    model_args.model_path = os.path.abspath(model_args.model_path)
    return load_model_args(model_args), optimization.extract(args), args


def main(argv=None, known=False):
    model_args, opt, args = parse(sys.argv[1:] if argv is None else argv, known)
    total = training(model_args, opt, quiet=args.quiet)
    print('Joint stage done:', os.path.join(model_args.model_path, PHASE), f'({total} steps)')


if __name__ == '__main__':
    main()
