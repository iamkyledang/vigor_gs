"""
Ablation `no_reflection_field` (ablations.py; the A2/A3 ablations merged): no dedicated reflection field G_R.

The reflection R_t is the frozen interface field G_I itself (with its deformation D_I), mirrored across each glass
plane and rendered exactly as G_R is in Phase II (gaussian_renderer/reflection_raster.render_reflection_raster, mode
'exact': the mirrored camera of Eq. 9b). Whatever lands behind the glass after mirroring (the transmission) is cut by
the renderer's soft near plane at the glass, and the glass layer itself (Gaussians within glass_margin of a plane, the
ones the occluder pass of utils/model_io.DirectPass leaves out) is left out of R. Everything else is Phase II as in the
repository: the first-hit rule, soft gating, alpha (learnable F0 per plane and h_psi, build_blend with the Phase II
defaults) and the Phase II loss (L1 + D-SSIM in sRGB, L_motion, L_opt; train_reflection.reflection_losses). Only alpha
is trained. Because G_I is frozen, R_t of a view never changes: it is rendered once per view and cached (float16, host
RAM), so the training iterations are cheap.

    python train_no_reflection_field.py -m <model> [Phase II flags, e.g. --iterations 5000]

Needs <model>/interface (a complete Phase I with the hybrid primitive) and the final, accepted glass_geometry.json.
Writes <model>/alpha_only/{config.json, latest.pth, training.jsonl}, the test renders <model>/test/ours_<iterations>/
(renders, gt, glass_masks, valid_masks, direct, reflection, alpha, patches; as render.py --components) and
<model>/render_stats.json; metrics.py and diagnose_glass.py then score it like any Phase II model.

Joint stage (ablations.py, after the alpha-only Phase II; the counterpart of train_joint.py for this variant):

    python train_no_reflection_field.py -m <model> [Phase II flags] --joint [--joint_fraction 0.3] [--joint_gate 0.1]

G_I (with D_I) and alpha train together for joint_fraction x the Phase II iterations, on the same losses as
train_joint.py (Phase II losses on the composite plus the static-transmission penalty), with B's gradient on the glass
gated the same way (train_joint.gate). R is the mirrored G_I as above, but re-rendered at every step from the current
G_I (no cache; no gradient flows through R, so G_I trains through B only, as in the joint stage of `full`). The
first-hit geometry, occluders and glass map stay those of the frozen Phase I direct pass, as in train_joint.py.
Writes <model>/joint/{config.json, interface.pth, alpha.pth, training.jsonl} and the test renders
<model>/test/joint_<iterations>/ (the Phase II renders test/ours_<iterations>/ stay untouched).
"""

import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from arguments import save_config
from gaussian_renderer.composition import build_blend, reflection_weight
from scene import Scene
from utils.glass_geometry import first_hit, on_patches
from utils.model_io import direct_pass_for, load_glass, load_interface, occlusion_settings
from utils.run_utils import TrainingLog, ViewSampler, seed_everything

PHASE = 'alpha_only'
JOINT = 'joint'


class MirroredInterface:
    """
    G_I in the role of the reflection field for render_reflection_raster: the same Gaussians, deformed by D_I at the
    view's time, with the effective opacity p * o of the direct image, minus the glass layer.
    """

    def __init__(self, field, deformation, patches, margin):
        if not hasattr(field, 'effective_scales'):
            raise SystemExit('no_reflection_field needs the hybrid interface (3D Gaussians); this model has 2D surfels')
        self.field, self.deformation, self.patches, self.margin = field, deformation, patches, margin
        self.active_sh_degree = field.active_sh_degree
        self.get_features = field.get_features.detach()
        self.get_opacity = None  # set by deform(), which the renderer calls first

    @torch.no_grad()
    def deform(self, _field, time, enabled=True, time_offset=0.0):
        centers, rotations, scales = self.deformation(self.field, time)
        scales = self.field.effective_scales(scales)
        opacity = self.field.get_effective_opacity.detach()
        if self.margin > 0 and self.patches:
            opacity = opacity * (~on_patches(centers, self.patches, self.margin)).float()[:, None]
        self.get_opacity = opacity
        return centers.detach(), rotations.detach(), scales.detach()


class LiveMirroredInterface(MirroredInterface):
    """MirroredInterface of a G_I that keeps training (joint stage): colors and opacity are read at every call."""

    def __init__(self, field, deformation, patches, margin):
        if not hasattr(field, 'effective_scales'):
            raise SystemExit('no_reflection_field needs the hybrid interface (3D Gaussians); this model has 2D surfels')
        self.field, self.deformation, self.patches, self.margin = field, deformation, patches, margin
        self.active_sh_degree = field.active_sh_degree
        self.get_opacity = None

    @property
    def get_features(self):
        return self.field.get_features.detach()


@torch.no_grad()
def reflection_of(cam, geometry, mirrored, patches):
    from gaussian_renderer.reflection_raster import render_reflection_raster

    return render_reflection_raster(cam, mirrored, mirrored.deform, geometry, patches, 'exact', True, 0.0)['reflection']


class ReflectionCache:
    """R_t per (view, time), float16 in host RAM: G_I is frozen, so it never changes."""

    def __init__(self, mirrored, patches):
        self.mirrored, self.patches, self.entries = mirrored, patches, {}

    def __call__(self, cam, geometry):
        key = (cam.uid, float(cam.time))
        if key not in self.entries:
            self.entries[key] = reflection_of(cam, geometry, self.mirrored, self.patches).half().cpu()
        return self.entries[key].cuda(non_blocking=True).float()


def compose(cam, direct_pass, reflection, patches, settings, params, pipe, blend):
    """Eq. (6) with R_t = the mirrored G_I: composite, direct, reflection, alpha, h, geometry."""
    direct = direct_pass(cam)
    geometry = first_hit(cam, patches, pipe.ray_epsilon, occlusion_settings(settings, direct), direct.get('glass_map'))
    r = reflection(cam, geometry)
    optical, constant, reflectance = blend
    alpha, h = reflection_weight(geometry, cam, params, optical, constant, reflectance)
    composite = (1 - alpha) * direct['direct'] + alpha * r
    return {'composite': composite, 'direct': direct['direct'], 'reflection': r, 'alpha': alpha, 'h': h, 'geometry': geometry}


def _save(path, iteration, modules, optimizer):
    state = {'iteration': iteration, 'modules': {name: module.state_dict() for name, module in modules.items() if module is not None},
             'optimizer': optimizer.state_dict() if optimizer is not None else None,
             'rng': {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(), 'numpy': np.random.get_state()}}
    temporary = str(path) + '.tmp'
    torch.save(state, temporary)
    os.replace(temporary, path)


def training(model_args, pipe, params, opt, quiet=False):
    """Train alpha (resuming <model>/alpha_only/latest.pth), then render the test views. Returns the method name."""
    from train_reflection import previous_frames, reflection_losses

    seed_everything(model_args.seed)
    patches, record = load_glass(model_args)
    if not record.get('accepted', True):
        raise SystemExit('glass_geometry.json failed the extraction checks (accepted: false)')
    settings = record.get('settings', {'ablate_occlusion': True})
    folder = Path(model_args.model_path) / PHASE
    folder.mkdir(parents=True, exist_ok=True)
    save_config(str(folder / 'config.json'), model_args, pipe, params, opt)

    scene = Scene(model_args, load_clean=False)
    field, deformation, _ = load_interface(model_args, scene)
    deformation.requires_grad_(False)
    blend = [module.cuda() if module is not None else None for module in build_blend(params, scene.center, scene.extent, len(patches))]
    modules = dict(zip(('optical', 'constant', 'reflectance'), blend))
    trainable = [p for module in blend if module is not None for p in module.parameters()]
    optimizer = torch.optim.Adam(trainable, lr=opt.optical_lr) if trainable else None
    mirrored = MirroredInterface(field, deformation, patches, settings.get('glass_margin', 0.0))

    checkpoint = folder / 'latest.pth'
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        for name, module in modules.items():
            if module is not None and name in state['modules']:
                module.load_state_dict(state['modules'][name])
        if optimizer is not None and state.get('optimizer') is not None:
            optimizer.load_state_dict(state['optimizer'])
        rng = state.get('rng') or {}
        if 'torch' in rng:
            torch.set_rng_state(rng['torch'])
            torch.cuda.set_rng_state(rng['cuda'])
            np.random.set_state(rng['numpy'])
        start = state['iteration']

    if start < opt.iterations:
        direct_pass = direct_pass_for(field, deformation, pipe, patches, settings, opt.cache_views)
        reflection = ReflectionCache(mirrored, patches)
        log = TrainingLog(str(folder))
        cameras = scene.getTrainCameras()
        sampler = ViewSampler(cameras)
        previous_of = previous_frames(cameras)
        progress = tqdm(range(start + 1, opt.iterations + 1), desc='alpha only (no reflection field)', initial=start, total=opt.iterations, disable=quiet)
        ema = None
        for iteration in progress:
            cam = sampler.next()
            out = compose(cam, direct_pass, reflection, patches, settings, params, pipe, blend)
            previous_cam = previous_of.get(cam.uid) if opt.lambda_motion > 0 else None
            previous = compose(previous_cam, direct_pass, reflection, patches, settings, params, pipe, blend) if previous_cam is not None else None
            losses = reflection_losses(out, cam, opt, previous, previous_cam, learned_correction=modules['optical'] is not None)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f'alpha-only loss is not finite at iteration {iteration}; the last checkpoint is intact')
            if optimizer is not None and loss.requires_grad:
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                ema = loss.item() if ema is None else 0.9 * ema + 0.1 * loss.item()
                if iteration % 10 == 0:
                    progress.set_postfix(loss=f'{ema:.4f}')
                if iteration % opt.report_interval == 0 or iteration == opt.iterations:
                    glass = out['geometry']['visible']
                    alpha_mean = float(out['alpha'][0][glass].mean()) if glass.any() else None
                    log.write(iteration, loss=loss, alpha_mean_on_glass=alpha_mean, **losses)
                if iteration % opt.checkpoint_interval == 0 or iteration == opt.iterations:
                    _save(checkpoint, iteration, modules, optimizer)
        del direct_pass, reflection
        torch.cuda.empty_cache()
    for module in blend:
        if module is not None:
            module.eval().requires_grad_(False)
    return render_test(model_args.model_path, scene, field, deformation, mirrored, patches, settings, params, pipe, blend, opt.iterations)


def joint_training(model_args, pipe, params, opt, quiet=False):
    """The joint stage of no_reflection_field (see the module docstring). Returns the test method name."""
    from gaussian_renderer.interface import render_interface
    from scene.deformation import Deformation
    from scene.gaussian_model import interface_field
    from train_joint import gate, joint_iterations
    from train_reflection import previous_frames, reflection_losses
    from utils.checkpoint_utils import load_checkpoint, restore_phase, save_checkpoint
    from utils.glass_geometry import behind_glass

    seed_everything(model_args.seed)
    root = Path(model_args.model_path)
    phase_two = root / PHASE / 'latest.pth'
    if not phase_two.exists():
        raise SystemExit(f'{phase_two} not found: train the alpha-only Phase II first (without --joint)')
    phase_two_state = torch.load(phase_two, map_location='cpu', weights_only=False)
    if phase_two_state['iteration'] < opt.iterations:
        raise SystemExit(f'the alpha-only Phase II is at {phase_two_state["iteration"]} of {opt.iterations} iterations; finish it first')
    patches, record = load_glass(model_args)
    settings = record.get('settings', {'ablate_occlusion': True})
    folder = root / JOINT
    folder.mkdir(parents=True, exist_ok=True)
    with open(root / 'interface' / 'config.json') as f:
        interface_opt = Namespace(**json.load(f))
    total = joint_iterations(opt.iterations, opt.joint_fraction)
    save_config(str(folder / 'config.json'), model_args, pipe, params, opt, Namespace(joint_iterations=total))

    scene = Scene(model_args, load_clean=False)
    field, scale_dim = interface_field(model_args)
    deformation = Deformation(scale_dim, model_args, scene.center, scene.extent, static=model_args.static_interface)
    joint_interface, joint_alpha = folder / 'interface.pth', folder / 'alpha.pth'
    resuming = joint_interface.exists() and joint_alpha.exists()
    interface_state = load_checkpoint(str(joint_interface if resuming else root / 'interface' / 'latest.pth'))
    # The cached direct pass of the field as Phase II saw it: first-hit geometry, occluders and the glass map.
    frozen, frozen_deformation = interface_field(model_args)[0], Deformation(scale_dim, model_args, scene.center, scene.extent,
                                                                             static=model_args.static_interface)
    restore_phase(load_checkpoint(str(root / 'interface' / 'latest.pth')), frozen, frozen_deformation)
    direct_pass = direct_pass_for(frozen, frozen_deformation, pipe, patches, settings, opt.cache_views)
    restore_phase(interface_state, field, deformation, interface_opt, interface_opt.deform_lr * 0.01)
    for group in field.optimizer.param_groups:  # the schedules ended: final position rate
        if group['name'] == 'xyz':
            group['lr'] = interface_opt.position_lr_final * field.spatial_lr_scale

    blend = [module.cuda() if module is not None else None for module in build_blend(params, scene.center, scene.extent, len(patches))]
    modules = dict(zip(('optical', 'constant', 'reflectance'), blend))
    state = torch.load(joint_alpha if resuming else phase_two, map_location='cpu', weights_only=False)
    for name, module in modules.items():
        if module is not None and name in state['modules']:
            module.load_state_dict(state['modules'][name])
    trainable = [p for module in blend if module is not None for p in module.parameters()]
    optimizer = torch.optim.Adam(trainable, lr=opt.optical_lr) if trainable else None
    if resuming and optimizer is not None and state.get('optimizer') is not None:
        optimizer.load_state_dict(state['optimizer'])
    start = state.get('joint_iteration', 0) if resuming else 0
    mirrored = LiveMirroredInterface(field, deformation, patches, settings.get('glass_margin', 0.0))
    optical, constant, reflectance = blend

    def render(cam, s_glass, grad=True):
        direct = direct_pass(cam)
        with torch.set_grad_enabled(grad):
            deformed = deformation(field, cam.time)
            live = render_interface(cam, field, deformation, pipe, deformed=deformed)['direct']
            geometry = first_hit(cam, patches, pipe.ray_epsilon, occlusion_settings(settings, direct), direct.get('glass_map'))
            r = reflection_of(cam, geometry, mirrored, patches)  # the current G_I, mirrored; no gradient
            alpha, h = reflection_weight(geometry, cam, params, optical, constant, reflectance)
            b = gate(live, geometry['weight'][None], s_glass)
            return {'composite': (1 - alpha) * b + alpha * r, 'direct': b, 'reflection': r, 'alpha': alpha, 'h': h,
                    'geometry': geometry, 'interface_centers': deformed[0]}

    def save(step):
        save_checkpoint(str(joint_interface), field, deformation, interface_state['iteration'])
        alpha_state = {'iteration': opt.iterations, 'joint_iteration': step,
                       'modules': {name: module.state_dict() for name, module in modules.items() if module is not None},
                       'optimizer': optimizer.state_dict() if optimizer is not None else None}
        temporary = str(joint_alpha) + '.tmp'
        torch.save(alpha_state, temporary)
        os.replace(temporary, joint_alpha)

    if start < total:
        log = TrainingLog(str(folder))
        cameras = scene.getTrainCameras()
        sampler = ViewSampler(cameras)
        previous_of = previous_frames(cameras)
        margin = 0.01 * scene.extent
        progress = tqdm(range(start + 1, total + 1), desc='Joint (no reflection field)', initial=start, total=total, disable=quiet)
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
            lambda_static = getattr(interface_opt, 'lambda_static', 0.0)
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
                for optim in (field.optimizer, deformation.optimizer, optimizer):
                    if optim is not None:
                        optim.step()
                        optim.zero_grad(set_to_none=True)
                if step % 10 == 0:
                    progress.set_postfix(loss=f'{loss.item():.4f}', gate=f'{s_glass:.2f}')
                if step % 100 == 0 or step == total:
                    glass = out['geometry']['visible']
                    alpha_mean = float(out['alpha'][0][glass].mean()) if glass.any() else None
                    log.write(step, loss=loss, gate=s_glass, alpha_mean_on_glass=alpha_mean, **losses)
                if step % max(250, total // 8) == 0 or step == total:
                    save(step)
        del direct_pass
        torch.cuda.empty_cache()
    for module in blend:
        if module is not None:
            module.eval().requires_grad_(False)
    field_eval = LiveMirroredInterface(field, deformation, patches, settings.get('glass_margin', 0.0))
    return render_test(model_args.model_path, scene, field, deformation, field_eval, patches, settings, params, pipe, blend, opt.iterations,
                       name=f'joint_{opt.iterations}')


@torch.no_grad()
def render_test(model_path, scene, field, deformation, mirrored, patches, settings, params, pipe, blend, iteration, name=None):
    """The test views as render.py --components writes them (no video), timed the same way (CUDA events per frame)."""
    from render import patch_image, save_image
    from PIL import Image

    root = Path(model_path)
    name = name or f'ours_{iteration}'
    folder = root / 'test' / name
    for sub in ('renders', 'gt', 'glass_masks', 'valid_masks', 'direct', 'reflection', 'alpha', 'patches'):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    direct_pass = direct_pass_for(field, deformation, pipe, patches, settings, capacity=1)  # every frame rendered
    no_cache = lambda cam, geometry: reflection_of(cam, geometry, mirrored, patches)  # noqa: E731  (timed per frame)
    milliseconds = []
    cameras = scene.getTestCameras()
    for cam in tqdm(cameras, desc='Rendering test (no reflection field)'):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        out = compose(cam, direct_pass, no_cache, patches, settings, params, pipe, blend)
        end.record()
        torch.cuda.synchronize()
        milliseconds.append(begin.elapsed_time(end))
        filename = cam.image_name + '.png'
        save_image(out['composite'], folder / 'renders' / filename, linear=True)
        save_image(cam.original_srgb, folder / 'gt' / filename)
        save_image(cam.glass_mask.float(), folder / 'glass_masks' / filename)
        save_image(cam.valid_mask.float(), folder / 'valid_masks' / filename)
        save_image(out['direct'], folder / 'direct' / filename, linear=True)
        save_image(out['reflection'], folder / 'reflection' / filename, linear=True)
        save_image(out['alpha'], folder / 'alpha' / filename)
        Image.fromarray(patch_image(out['geometry']['patch'])).save(folder / 'patches' / filename)
    if not milliseconds:
        raise RuntimeError('No test views to render')
    timed = milliseconds[1:] if len(milliseconds) > 1 else milliseconds  # the first frame carries the CUDA warm-up
    stats_path = root / 'render_stats.json'
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    stats.setdefault('test', {})[name] = {'frames': len(cameras), 'mean_ms': float(np.mean(timed)), 'fps': 1000.0 / float(np.mean(timed)),
                                          'first_frame_ms': float(milliseconds[0]), 'gpu': torch.cuda.get_device_name(),
                                          'peak_vram_mb': torch.cuda.max_memory_allocated() / 2**20}
    stats_path.write_text(json.dumps(stats, indent=2))
    print(f'[ INFO ] test/{name}: {len(cameras)} views, {np.mean(timed):.1f} ms per frame (no reflection field)')
    return name


def main(argv=None, known=False):
    import train_reflection

    argv = list(sys.argv[1:] if argv is None else argv)
    joint = '--joint' in argv  # the joint stage after the alpha-only Phase II
    model_args, pipe, params, opt, args = train_reflection.parse([a for a in argv if a != '--joint'], known)
    if model_args.ignore_clean_images:
        raise SystemExit('The no-separation model has no glass planes.')
    method = (joint_training if joint else training)(model_args, pipe, params, opt, quiet=args.quiet)
    print('no_reflection_field done:', os.path.join(model_args.model_path, 'test', method))
    return method


if __name__ == '__main__':
    main()
