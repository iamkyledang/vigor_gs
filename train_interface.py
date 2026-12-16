"""
VIGOR-GS Phase I: fit the interface field G_I = {G_I^0, phi_I} to the clean targets (Eq. 2-4).

    B_t = R_2D(G_I(t), C_t)                                             Eq. (2)
    L_I = (1/|Omega|) sum_u ||B_t(u) - I_t^clean(u)||_1 + lambda_s L_surf    Eq. (3), L_surf of Eq. (3a)

plus, when lambda_glass > 0, the glass-mask prior that lets the extracted patches come from this geometry (see
utils/losses.py). The deformation network D_I is used after `warm_up` iterations. With --ignore_clean_images the
targets are the original images (the no-separation ablation: one field, no Phase II).

    python train_interface.py -s <scene> -m <model> [-r 2]

Writes <model>/config.json (the model settings every later step reuses), <model>/interface/{config.json,
latest.pth, training.jsonl, point_cloud.ply}. --resume continues <model>/interface/latest.pth.
"""

import os
import sys
from argparse import ArgumentParser

import numpy as np
import torch
from tqdm import tqdm

from arguments import MODEL_CONFIG, InterfaceOptimizationParams, ModelParams, PipelineParams, save_config, saved_architecture
from gaussian_renderer.interface import render_interface
from scene import Scene
from scene.deformation import Deformation, time_noise_offset
from scene.gaussian_model import interface_field
from utils.checkpoint_utils import load_checkpoint, restore_phase, restore_rng_state, save_checkpoint
from utils.color_utils import linear2srgb, srgb2linear
from utils.glass_geometry import behind_glass
from utils.image_utils import masked_psnr
from utils.losses import dssim, glass_prior_loss, in_loss_space, pixel_l1, surface_loss, weighted_l1
from utils.run_utils import TrainingLog, ViewSampler, phase_dir, seed_everything

PHASE = 'interface'


def fits_original(model_args):
    """True when Phase I fits the original images: the no-separation ablation, or Step 4 ('sweep' separation, no
    reflection-removed images; inside the glass the sweep blend of Phase I-b applies on top), or 'residual' separation
    (the original images only: no Phase I-b sweep, no static penalty). Configs before Step 4 have no `separation` and
    keep the clean images."""
    return model_args.ignore_clean_images or getattr(model_args, 'separation', 'clean') in ('sweep', 'residual')


def interface_target(cam, model_args, space='linear'):
    """I_t^clean, or the original image (fits_original), in `space` ('linear' or 'srgb')."""
    if fits_original(model_args):
        return cam.original_srgb if space == 'srgb' else cam.original_linear
    return cam.clean_srgb if space == 'srgb' else cam.clean_linear


def sweep_maps(record, cam, space):
    """Full-size (confidence (1, H, W), target (3, H, W) in `space`) of a plane-sweep record: c = 1 and the original
    image outside the swept crop."""
    from utils.color_utils import linear2srgb

    y0, y1, x0, x1 = record['box']
    confidence = torch.ones(1, cam.image_height, cam.image_width, device='cuda')
    confidence[:, y0:y1, x0:x1] = record['confidence'].float().cuda()
    target = (cam.original_srgb if space == 'srgb' else cam.original_linear).clone()
    crop = record['target'].float().cuda()
    target[:, y0:y1, x0:x1] = linear2srgb(crop) if space == 'srgb' else crop
    return confidence, target


def interface_losses(out, cam, target, opt, iteration, sweep=None):
    """
    The terms of L_I for one view, as a dict of scalar tensors (already weighted). `target` is in opt.loss_space.
    sweep: the view's plane-sweep record (Phase I-b, Step 4): the image term becomes c |B - I| + (1 - c) |B - T~| and
    D-SSIM compares with c I + (1 - c) T~.
    """
    valid = cam.valid_mask
    prediction = in_loss_space(out['direct'], opt.loss_space)
    if sweep is not None:
        confidence, swept = sweep_maps(sweep, cam, opt.loss_space)
        losses = {'rgb': weighted_l1(prediction, target, swept, confidence, valid)}
        target = confidence * target + (1 - confidence) * swept
    else:
        losses = {'rgb': pixel_l1(prediction, target, valid)}
    if opt.lambda_dssim > 0:
        losses['dssim'] = opt.lambda_dssim * dssim(prediction, target)
    if opt.lambda_surface > 0 and iteration >= opt.surface_from_iter:
        losses['surface'] = opt.lambda_surface * surface_loss(out['normal'], out['depth_normal'], out['surface_valid'] & valid, out.get('flatness'))
    if opt.lambda_glass > 0:
        losses['glass'] = opt.lambda_glass * glass_prior_loss(out['glass_map'], cam.glass_mask, valid)
    return losses


@torch.no_grad()
def evaluate_interface(cameras, field, deformation, pipe, model_args):
    """
    Mean PSNR of B_t against its target (sRGB, valid pixels: the space of metrics.py) and IoU of the glass map with
    the mask.
    """
    psnrs, ious = [], []
    for cam in cameras:
        if not (cam.has_clean or fits_original(model_args)):
            continue
        out = render_interface(cam, field, deformation, pipe, surface=True)
        valid = cam.valid_mask
        psnrs.append(masked_psnr(linear2srgb(out['direct']), interface_target(cam, model_args, 'srgb'), valid))
        predicted, annotated = (out['glass_map'] > 0.5) & valid, cam.glass_mask & valid
        union = (predicted | annotated).sum().item()
        ious.append((predicted & annotated).sum().item() / union if union else 1.0)
    return {'psnr': float(np.mean(psnrs)) if psnrs else None, 'glass_iou': float(np.mean(ious)) if ious else None}


@torch.no_grad()
def glass_layer_candidates(field, deformation, views, pipe, depth_tolerance=0.05):
    """
    (N,) bool: Gaussians that contribute to the glass map in at least one of `views` (Step 1 promotion): present
    (p > 0.5) and transparent (o < 0.5), with their projected center inside the training glass mask and their depth on
    the first present surface there (surface-pass depth, within `depth_tolerance`, relative).
    """
    candidates = torch.zeros(field.num_points, dtype=torch.bool, device='cuda')
    present = (field.get_occupancy[:, 0] > 0.5) & (field.get_opacity[:, 0] < 0.5)
    for cam in views:
        deformed = deformation(field, cam.time)
        out = render_interface(cam, field, deformation, pipe, surface=True, deformed=deformed)
        pixel = out['viewspace_points'][0].floor().long()
        H, W = cam.image_height, cam.image_width
        inside = out['visibility_filter'] & (pixel[:, 0] >= 0) & (pixel[:, 0] < W) & (pixel[:, 1] >= 0) & (pixel[:, 1] < H)
        u, v = pixel[:, 0].clamp(0, W - 1), pixel[:, 1].clamp(0, H - 1)
        z = deformed[0] @ cam.world_view_transform[:3, 2] + cam.world_view_transform[3, 2]
        surface = out['surface_depth'][0, v, u]
        on_surface = (z - surface).abs() < depth_tolerance * surface.clamp_min(1e-6)
        candidates |= present & inside & cam.glass_mask[0, v, u] & cam.valid_mask[0, v, u] & on_surface
    return candidates


def build_interface(model_args, scene):
    field, scale_dim = interface_field(model_args)
    deformation = Deformation(scale_dim, model_args, scene.center, scene.extent, static=model_args.static_interface).cuda()
    return field, deformation


def training(model_args, opt, pipe, resume=False, quiet=False):
    if resume:  # the architecture is that of the saved model (configs from before a setting existed keep its old meaning)
        for name, value in (saved_architecture(model_args.model_path) or {}).items():
            setattr(model_args, name, value)
    seed_everything(model_args.seed)
    folder = phase_dir(model_args.model_path, PHASE, resume)
    save_config(os.path.join(model_args.model_path, MODEL_CONFIG), model_args)
    save_config(os.path.join(folder, 'config.json'), model_args, pipe, opt)

    scene = Scene(model_args, load_clean=not fits_original(model_args))
    field, deformation = build_interface(model_args, scene)
    start = 0
    if resume:
        state = load_checkpoint(os.path.join(folder, 'latest.pth'))
        restore_phase(state, field, deformation, opt, opt.deform_lr)
        restore_rng_state(state)
        start = state['iteration']
    else:
        colors = srgb2linear(torch.as_tensor(scene.point_cloud.colors, dtype=torch.float32))
        field.create_from_points(scene.point_cloud.points, colors, scene.extent)
        field.training_setup(opt)
        deformation.training_setup(opt.deform_lr)

    # Step 4 Phase I-b: a plane sweep made from this run's Phase I-a (at or before `start`) is used from here on.
    sweep, patches = {}, None
    if getattr(model_args, 'separation', 'clean') == 'sweep' and not model_args.ignore_clean_images:
        from sweep import load_sweep, sweep_summary
        from utils.model_io import load_glass

        summary = sweep_summary(model_args.model_path)
        if summary is not None and start >= summary['iteration']:
            sweep = load_sweep(model_args.model_path)
            patches, _ = load_glass(model_args)
            tqdm.write(f'[Phase I-b] plane sweep of iteration {summary["iteration"]}: {len(sweep)} views; static transmission behind {len(patches)} glass planes')
    margin = 0.01 * scene.extent

    log = TrainingLog(folder)
    sampler = ViewSampler(scene.getTrainCameras())
    frame_count = len({cam.time for cam in scene.getTrainCameras()})
    surface = opt.lambda_glass > 0
    progress = tqdm(range(start + 1, opt.iterations + 1), desc='Phase I', initial=start, total=opt.iterations, disable=quiet)
    ema = None
    for iteration in progress:
        field.update_learning_rate(iteration)
        deformation.update_learning_rate(opt.deform_lr, iteration, opt.position_lr_max_steps)  # one decay over Phase I-a + I-b
        if iteration % 1000 == 0:
            field.oneupSHdegree()

        cam = sampler.next()
        deforming = iteration > opt.warm_up
        noise = time_noise_offset(frame_count, opt.time_noise, opt.time_noise_until, iteration) if deforming else 0.0
        deformed = deformation(field, cam.time, enabled=deforming, time_offset=noise)
        out = render_interface(cam, field, deformation, pipe, surface=surface, deformed=deformed)
        losses = interface_losses(out, cam, interface_target(cam, model_args, opt.loss_space), opt, iteration, sweep.get(cam.image_name))
        if patches is not None and opt.lambda_static > 0 and deforming:
            behind = behind_glass(field.get_xyz.detach(), patches, margin)
            if behind.any():  # the transmission is static (Step 4): no deformation behind the glass
                losses['static'] = opt.lambda_static * (deformed[0][behind] - field.get_xyz[behind]).norm(dim=-1).mean() / scene.extent
        loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise RuntimeError(f'Phase I loss is not finite at iteration {iteration}; the last checkpoint is intact')
        loss.backward()

        with torch.no_grad():
            visible = out['visibility_filter']
            if iteration < opt.densify_until_iter:
                field.update_max_radii(out['radii'], visible)
                gradient = out['viewspace_points'].grad
                gradient = gradient[0] * out['screen_scale'] if 'screen_scale' in out else gradient[:, :2]  # gsplat: pixels -> NDC
                field.add_densification_stats(gradient.norm(dim=-1, keepdim=True), visible)
            field.optimizer.step()
            field.optimizer.zero_grad(set_to_none=True)
            if deformation.optimizer is not None:
                deformation.optimizer.step()
                deformation.optimizer.zero_grad(set_to_none=True)
            if iteration < opt.densify_until_iter:
                reset = opt.presence_reset_interval
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    field.densify_and_prune(opt.densify_grad_threshold, opt.min_presence, scene.extent, opt.max_screen_size,
                                            prune_large=bool(reset) and iteration > reset)
                # Not on the last iteration of a run: its test, checkpoint and glass extraction would see the clamped
                # presence (Phase I-a of a sweep ends at 15k, a multiple of 3000; Wayve's patches were rejected so).
                if reset and iteration % reset == 0 and iteration != opt.iterations:
                    field.reset_presence()
                if hasattr(field, 'promote_flat') and iteration >= opt.surface_from_iter and iteration % opt.flat_interval == 0:
                    views = [sampler.cameras[i] for i in np.random.default_rng(iteration).choice(len(sampler.cameras), min(opt.flat_views, len(sampler.cameras)), replace=False)]
                    promoted = field.promote_flat(glass_layer_candidates(field, deformation, views, pipe), opt.flat_ratio)
                    if promoted:
                        tqdm.write(f'[Phase I {iteration}] {promoted} Gaussians promoted to the glass layer ({int(field.is_flat.sum())} flat)')

            ema = loss.item() if ema is None else 0.9 * ema + 0.1 * loss.item()
            if iteration % 10 == 0:
                progress.set_postfix(loss=f'{ema:.4f}', points=field.num_points)
            record = {}
            if iteration % opt.test_interval == 0 or iteration == opt.iterations:
                record.update({f'test_{k}': v for k, v in evaluate_interface(scene.getTestCameras(), field, deformation, pipe, model_args).items()})
                tqdm.write(f'[Phase I {iteration}] test {record}')
            if iteration % opt.report_interval == 0 or record:
                log.write(iteration, loss=loss, points=field.num_points, **losses, **record)
            if iteration % opt.checkpoint_interval == 0 or iteration == opt.iterations:
                save_checkpoint(os.path.join(folder, 'latest.pth'), field, deformation, iteration)
    field.save_ply(os.path.join(folder, 'point_cloud.ply'))
    return scene, field, deformation


def parse(argv, known=False):
    """Parsed settings of this step; with `known`, arguments of other steps are left in args.unknown (train.py)."""
    parser = ArgumentParser(description='VIGOR-GS Phase I: interface field on the clean targets')
    model, pipeline, optimization = ModelParams(parser), PipelineParams(parser), InterfaceOptimizationParams(parser)
    parser.add_argument('--resume', action='store_true', help='continue <model>/interface/latest.pth')
    parser.add_argument('--quiet', action='store_true')
    args, unknown = parser.parse_known_args(argv) if known else (parser.parse_args(argv), [])
    if not args.source_path or not args.model_path:
        parser.error('-s and -m are required')
    args.unknown = unknown
    return model.extract(args), optimization.extract(args), pipeline.extract(args), args


def main(argv=None, known=False):
    model_args, opt, pipe, args = parse(sys.argv[1:] if argv is None else argv, known)
    model_args.model_path = os.path.abspath(model_args.model_path)
    training(model_args, opt, pipe, resume=args.resume, quiet=args.quiet)
    print('Phase I done:', os.path.join(model_args.model_path, PHASE))


if __name__ == '__main__':
    main()
