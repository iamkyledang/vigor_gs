"""
Command-line settings of every VIGOR-GS step.

Each step script parses `ModelParams` and `PipelineParams` plus its own group, and writes what it used to
`<model>/<step>/config.json`. `ModelParams` (the scene, resolution, field architecture and Phase I ablations) is
also written to `<model>/config.json` by Phase I; later steps start from it and only change what is passed
explicitly (`load_model_args`), so a Phase II run cannot silently use another scene or architecture.

Loss weights follow the per-pixel normalization of the framework (docs/framework.pdf, "Reading the losses").
Values that the framework does not fix are implementation choices, listed in docs/implementation_details.md.
"""

import json
import os
import sys
from argparse import ArgumentParser, Namespace


class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, sentinel: bool = False):
        group = parser.add_argument_group(name)
        self.names = []
        for key, value in list(vars(self).items()):
            if key == 'names':
                continue
            name = key.lstrip('_')
            self.names.append(name)
            flags = ['--' + name] + (['-' + name[0]] if key.startswith('_') else [])
            kwargs = {'default': None if sentinel else value}
            if isinstance(value, bool) and value:
                # A switch that is on by default is turned off with --no_<name>.
                group.add_argument('--no_' + name, dest=name, action='store_false', **kwargs)
                continue
            if isinstance(value, bool):
                kwargs['action'] = 'store_true'
            else:
                kwargs['type'] = type(value)
            group.add_argument(*flags, **kwargs)

    def extract(self, args) -> Namespace:
        values = {name: getattr(args, name) for name in self.names}
        if values.get('source_path'):
            values['source_path'] = os.path.abspath(values['source_path'])
        return Namespace(**values)


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self._source_path = ''
        self._model_path = ''
        self._resolution = 1  # downsampling factor of the COLMAP images
        self.data_device = 'cpu'  # where the uint8 images wait between iterations: cpu (host RAM) or cuda
        self.clean_images = 'clean_image'  # clean targets, under <scene>/colmap/ (aligned) or <scene>/
        self.init_points = 80000  # SfM points kept to initialize G_I (0 keeps all)
        self.sh_degree = 3
        self.seed = 0
        # Deformation MLPs D_I and D_R (Eq. 1), canonical-space deformation of Yang et al. (their 8 x 256 network,
        # 10 / 6 encoding frequencies, input re-injected halfway). Models trained before deform_skip existed load
        # without the skip (scene/deformation.py).
        self.deform_depth = 8
        self.deform_width = 256
        self.deform_xyz_freqs = 10
        self.deform_time_freqs = 6
        self.deform_skip = True
        self.max_interface_points = 1000000
        # Step 1: 'hybrid' = 3D Gaussians (gsplat) with a flattened glass layer; 'surfel' = 2D disks (models before Step 1).
        self.interface_primitive = 'hybrid'
        # Step 4: 'sweep' = Phase I fits the original images, then (Phase I-b) inside the glass a confidence blend of
        # the image and the plane-sweep target, with a joint stage after Phase II; 'clean' = Phase I fits the
        # reflection-removed images and stays frozen (models before Step 4). 'residual' (2026-11-29) = Phase I fits the
        # original images only (no plane sweep, no static penalty: the Phase I of the no-separation ablation); Phase II
        # adds G_R with a per-plane alpha gate (alpha_gate_init); the joint stage pulls B toward the plane-sweep
        # transmission with a weight ramped from 0 to lambda_sep (0: never).
        self.separation = 'sweep'
        # Phase I ablations. They are part of the model, so they are stored with it and apply to every later step.
        # no separation: one field fits the original images, no Phase II. With separation 'sweep' no clean images are
        # read anyway; the flag then turns off the plane sweep of Phase I-b (the name dates from the 'clean' design).
        self.ignore_clean_images = False
        self.ablate_factorization = False  # no occupancy: the interface has a single opacity (p = 1)
        self.static_interface = False  # no D_I: G_I does not move over time
        super().__init__(parser, 'Model', sentinel)


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.depth_ratio = 0.0  # 2DGS depth: 0 = expected depth, 1 = median depth
        self.tile_size = 16  # reflected-ray renderer tiles
        self.ray_cutoff = 3.5  # Mahalanobis radius of a reflection Gaussian
        self.ray_epsilon = 0.0001  # offset of a reflected ray start from its glass hit, world units
        self.max_tile_entries = 64000000  # (Gaussian, tile) pairs of one reflected-ray render; an error if exceeded
        self.debug = False
        super().__init__(parser, 'Rendering')


class InterfaceOptimizationParams(ParamGroup):
    """Phase I: Eq. (3)-(4)."""

    def __init__(self, parser):
        self.iterations = 30000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30000
        self.feature_lr = 0.0025
        self.occupancy_lr = 0.025
        self.opacity_lr = 0.025
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.deform_lr = 0.00016
        self.percent_dense = 0.01
        self.lambda_surface = 0.05  # lambda_s of Eq. (3)
        self.surface_from_iter = 1000
        self.lambda_glass = 0.05  # glass-mask prior (not in Eq. 3): lets Phase I geometry carry the glass patches
        self.lambda_dssim = 0.2  # D-SSIM weight, as 3DGS / RT-Splatting; 0 gives the plain L1 of Eq. (3)
        self.loss_space = 'srgb'  # image losses on sRGB-encoded renders (the metrics' space); 'linear' = literal Eq. (3)
        self.warm_up = 3000  # iterations before D_I is used (canonical field first), as Yang et al.
        self.time_noise = 0.1  # std of the noise added to t, in frame intervals (Yang et al.); 0 disables it
        self.time_noise_until = 20000  # the noise decays linearly to 0 at this iteration
        self.densify_from_iter = 500
        # 20000 (2026-11-23, was 15000): densification and glass-layer promotion continue 5k iterations into Phase I-b,
        # so the interface can add Gaussians for the transmission the plane-sweep target reveals (Phase I-a ends at 15k).
        self.densify_until_iter = 20000
        self.densification_interval = 100
        self.densify_grad_threshold = 0.0002
        self.min_presence = 0.005  # prune disks whose occupancy falls below this
        self.presence_reset_interval = 3000  # clamp the occupancy to 0.01 (2DGS/3DGS opacity reset); 0 disables it
        self.max_screen_size = 20  # pixels; after the first reset, larger disks are pruned
        # Step 1 hybrid field: every flat_interval iterations (from surface_from_iter while densifying), Gaussians that
        # contribute to the glass map in flat_views sampled views and whose smallest scale < flat_ratio x the middle
        # one become glass-layer disks.
        self.flat_interval = 500
        # Step 4 (separation 'sweep'): Phase I-a runs sweep_at x iterations on the original images, then glass
        # extraction and the plane sweep; Phase I-b continues with the sweep and lambda_static x mean |delta mu| / extent
        # for Gaussians behind a glass support (the transmission is static).
        self.sweep_at = 0.5
        self.lambda_static = 1.0
        self.flat_views = 4
        self.flat_ratio = 0.1
        self.test_interval = 5000
        self.checkpoint_interval = 5000
        self.report_interval = 100
        super().__init__(parser, 'Phase I optimization')


class GlassParams(ParamGroup):
    """The fixed glass patches P = {(n_k, d_k, S_k)} of Sec. 1 and the first-hit rule of Eq. (9); stored in glass_geometry.json."""

    def __init__(self, parser):
        self.glass_geometry = ''  # known patches (JSON); empty = extract them from the Phase I geometry
        self.max_patches = 8  # upper bound on K, the number of glass planes (each with a voted support; Step 3)
        # Step 3 extraction (utils/patch_extraction.py).
        self.support_views = 36  # training views used for votes, samples and the quality check
        self.static_vote = 0.5  # static glass: the surface point lands in the neighbours' masks this often
        self.frame_ring = True  # also fit planes to Phase I depth on a ring just outside the mask (frames)
        self.ring_inner = 2  # ring, pixels from the mask boundary
        self.ring_outer = 6
        self.support_vote = 0.5  # a support cell is glass in at least this share of the views that see it
        self.support_min_views = 2
        self.support_band = 0.05  # soft-gating band around a support, fraction of its size
        self.plane_min_gain = 0.02  # a plane must add this share of the static glass pixels
        self.plane_merge_angle = 3.0  # degrees: closer planes are merged ...
        self.plane_merge_offset = 0.01  # ... when also closer than this fraction of the scene extent
        # Glass surface 'on the plane' within vote_max RANSAC thresholds (default, "v5"); with vote_spread > 0 instead
        # within vote_spread x the robust depth spread of the plane's inliers, at most vote_max thresholds.
        self.vote_spread = 0.0
        self.vote_max = 10.0
        self.plane_min_consistency = 0.0  # > 0: reject planes where fewer masked support pixels have the glass surface on them
        self.plane_threshold = 0.01  # RANSAC inlier distance, fraction of the scene extent
        self.plane_min_inliers = 100
        self.plane_max_points = 12000  # surface samples used by RANSAC
        self.plane_min_coverage = 0.5  # refuse patches that miss more than half of the annotated glass
        self.plane_min_precision = 0.5  # or that put glass where the annotation has none
        # First visible hit (Eq. 9): a glass hit is dropped when the frozen direct pass is opaque there (alpha at
        # least occlusion_alpha) and its depth is in front of the glass by more than occlusion_tolerance (relative).
        self.occlusion_tolerance = 0.02
        self.occlusion_alpha = 0.5
        self.ablate_occlusion = False  # literal Eq. (9): only the patches decide
        super().__init__(parser, 'Glass patches')


class SweepParams(ParamGroup):
    """Step 4a plane sweep (sweep.py, utils/parallax.py)."""

    def __init__(self, parser):
        self.sweep_hypotheses = 64  # depths, uniform in inverse depth from the glass plane to sweep_far
        self.sweep_far = 20.0  # x scene extent
        self.sweep_offsets = '2,4,6,8'  # neighbouring training frames at +- these offsets
        self.sweep_percentile = 0.2  # the low-percentile composite (target and NCC reference)
        self.sweep_window = 7  # NCC window, pixels
        super().__init__(parser, 'Plane sweep')


class ReflectionParams(ParamGroup):
    """Phase II model: Sec. 3 (rays, virtual camera, Fresnel weight) and its ablations."""

    def __init__(self, parser):
        self.max_reflection_points = 500000
        self.reflection_init_points = 50000
        self.eta_air = 1.0
        self.eta_glass = 1.5
        self.pure_fresnel = False  # h_psi = 0 (Eq. 11 without the learned correction)
        self.optical_bound = 0.0  # > 0 bounds h_psi to +-bound with tanh; 0 = unbounded, as in Eq. (11)
        # 'raster': gsplat renders the field mirrored across each glass plane with the real camera (exact for planar
        # glass, no tile budget); 'rays': the per-pixel reflected-ray kernel. The pinhole ablation always uses rays.
        self.reflection_renderer = 'raster'
        # Step 3: alpha = w * sigmoid(logit F_k + h_psi) ('sigmoid') or Eq. (11)'s clip(F + h_psi) ('clip'); F0 learnable
        # per glass plane, initialised at the two-surface pane value (--no_learn_f0 keeps the fixed Schlick F0).
        self.alpha_form = 'sigmoid'
        self.learn_f0 = True
        # Residual separation: alpha x s_k, a learnable gate per glass plane starting here. < 0: 0.5 for separation
        # 'residual', no gate otherwise; 0: no gate. Needs learn_f0 (the gate lives in the F0 module).
        self.alpha_gate_init = -1.0
        # Ablations of Phase II.
        self.ablate_virtual_camera = False  # G_R is queried along the unreflected real rays
        self.pinhole_virtual_camera = False  # rays start at the Eq. (9b) pose c_v instead of each glass hit
        self.ablate_fresnel = False  # alpha is one learned constant on the glass instead of F(theta) + h_psi
        self.static_reflection = False  # no D_R: G_R does not move over time
        super().__init__(parser, 'Phase II model')


class ReflectionOptimizationParams(ParamGroup):
    """Phase II: Eq. (7)-(8)."""

    def __init__(self, parser):
        self.iterations = 30000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.025
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.deform_lr = 0.00016
        self.optical_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_motion = 0.1  # lambda_m of Eq. (7)
        self.lambda_optical = 0.01  # lambda_o of Eq. (7)
        self.lambda_dssim = 0.2
        self.loss_space = 'srgb'  # as in Phase I
        self.warm_up = 1000  # iterations before D_R is used
        self.time_noise = 0.1
        self.time_noise_until = 20000
        self.densify_from_iter = 500
        self.densify_until_iter = 15000
        self.densification_interval = 100
        self.densify_grad_threshold = 0.00002  # on 3D position gradients x scene extent (both reflection renderers)
        self.min_presence = 0.005
        self.presence_reset_interval = 3000
        self.cache_views = 32  # frozen direct renders kept in host RAM
        # Step 4b joint stage (separation 'sweep'): joint_fraction x iterations more, B, G_R, D_I, D_R and alpha
        # together; B's gradient on the glass scaled by 1 - w (1 - s), s ramping from joint_gate to 1.
        self.joint_fraction = 0.3
        self.joint_gate = 0.1
        self.gate_lr = 0.01  # the per-plane alpha gate (residual separation); 10x optical_lr so it can open or close in a few hundred steps
        # Residual separation, joint stage: lambda_sep(t) (1 - c) |B - T~| on the glass (T~, c: the plane sweep of the
        # final Phase I), lambda_sep(t) ramping linearly from 0 to lambda_sep; 1 = the strength of Phase I-b's sweep
        # term in the 'sweep' design. The static-transmission penalty ramps with it (lambda_static x lambda_sep(t)).
        # 0: neither (B may keep the reflection).
        self.lambda_sep = 0.0
        self.test_interval = 5000
        self.checkpoint_interval = 5000
        self.report_interval = 100
        super().__init__(parser, 'Phase II optimization')


MODEL_CONFIG = 'config.json'


def save_config(path, *namespaces):
    values = {}
    for namespace in namespaces:
        values.update(vars(namespace))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(values, f, indent=2)


ARCHITECTURE = ('sh_degree', 'deform_depth', 'deform_width', 'deform_xyz_freqs', 'deform_time_freqs', 'deform_skip', 'interface_primitive',
                'separation', 'ignore_clean_images', 'ablate_factorization', 'static_interface')
# What a setting meant in configs saved before it existed (Step 0: no skip; Step 1: 2D disks; Step 4: clean images).
LEGACY_DEFAULTS = {'deform_skip': False, 'interface_primitive': 'surfel', 'separation': 'clean'}


def saved_architecture(model_path):
    """{name: value} of the architecture settings of a trained model (legacy meanings for missing ones), or None."""
    path = os.path.join(model_path, MODEL_CONFIG)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        saved = json.load(f)
    return {k: saved.get(k, LEGACY_DEFAULTS.get(k)) for k in ARCHITECTURE if k in saved or k in LEGACY_DEFAULTS}


def load_model_args(model_args: Namespace) -> Namespace:
    """
    The `ModelParams` saved by Phase I, updated with the values given on this command line (a `ModelParams`
    parsed with `sentinel=True` holds None for everything not given).
    """
    path = os.path.join(model_args.model_path, MODEL_CONFIG)
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found: train Phase I first (train_interface.py -m {model_args.model_path})')
    with open(path) as f:
        saved = json.load(f)
    given = {k: v for k, v in vars(model_args).items() if v is not None and k != 'model_path'}
    architecture = ARCHITECTURE
    changed = [k for k in architecture if k in given and given[k] != saved.get(k) and not (isinstance(given[k], bool) and not given[k])]
    if changed:
        raise ValueError(f'{", ".join(changed)} belong to the trained Phase I model ({path}) and cannot change in a later step')
    saved.update({k: v for k, v in given.items() if not (isinstance(v, bool) and not v)})
    saved['model_path'] = model_args.model_path
    return Namespace(**saved)


def command_line():
    return ' '.join(sys.argv)
