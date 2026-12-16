"""
Fresnel weight and the two-term blend of Phase II and inference (Eq. 6, 10, 11, 13):

    F0 = ((eta_a - eta_g) / (eta_a + eta_g))^2,   F(theta) = F0 + (1 - F0)(1 - cos theta)^5                Eq. (10)
    alpha_t(u) = clip_[0,1](F(theta_t(u)) + h_psi(u, t)) on the selected glass, 0 elsewhere                   Eq. (11)
    I_hat_t(u) = (1 - alpha_t(u)) B_t(u) + alpha_t(u) R_t(u)                                                  Eq. (6)

h_psi is a small MLP, zero at initialization (pure Fresnel) and penalized by L_opt (Eq. 7c). The framework writes
it as a function of the pixel u and the time t; its input here is the glass point x_t(u) hit by the pixel's ray
(normalized by the scene), the time and cos theta_t(u). Given the camera, x_t(u) is a function of u, and unlike raw
pixel coordinates it names the same spot of the glass in every view, so a correction learned in the training
views applies to the same glass in a test view. It is evaluated on the glass pixels only.

Ablations: --pure_fresnel (h_psi = 0), --ablate_fresnel (F(theta) replaced by one learned constant sigmoid(c) on
the glass; h_psi, if enabled, adds on top of it).

Step 3 (2026-11-23; `--alpha_form sigmoid`, the default for new models):

    F_k(theta) = F0_k + (1 - F0_k)(1 - cos theta)^5,  F0_k = sigmoid(phi_k) learnable per glass plane,
                 initialised at the two-surface pane value 2F/(1 + F) (0.077 for eta 1.5)
    alpha_t(u) = w(u) * sigmoid(logit F_k(theta_t(u)) + h_psi(u, t))

w(u) is the soft-gating weight of utils/glass_geometry.first_hit (1 in a voted support, the Phase I glass map in its
band, 0 off the glass). With h_psi = 0 it is w * Schlick; unlike the clip it never saturates, so gradients never die.
A reflection config written before Step 3 has no `alpha_form` and keeps the clip of Eq. (11) with the fixed F0.

Residual separation (2026-11-29, `--separation residual`): alpha is also multiplied by a learnable gate per glass
plane, s_k = sigmoid(gamma_k), starting at 0.5 (RESIDUAL_GATE) and trained at gate_lr, so a plane whose reflection
does not lower the loss can switch it off:

    alpha_t(u) = s_k * w(u) * sigmoid(logit F_k(theta_t(u)) + h_psi(u, t))
"""

import torch
from torch import nn

from gaussian_renderer.reflection import ray_bundle, render_reflection
from utils.glass_geometry import dynamic_virtual_camera, first_hit

ALPHA_FORMS = ('sigmoid', 'clip')


def schlick(cosine, eta_air, eta_glass):
    f0 = ((eta_air - eta_glass) / (eta_air + eta_glass)) ** 2
    return schlick_f0(cosine, f0)


def schlick_f0(cosine, f0):
    return f0 + (1 - f0) * (1 - cosine).clamp(0, 1) ** 5


def pane_f0(eta_air, eta_glass):
    """Normal-incidence reflectance of a pane with two surfaces (incoherent multiple reflections): 2F / (1 + F)."""
    f = ((eta_air - eta_glass) / (eta_air + eta_glass)) ** 2
    return 2 * f / (1 + f)


def alpha_form(params):
    form = getattr(params, 'alpha_form', 'clip')  # configs before Step 3 have none: Eq. (11) as trained
    if form not in ALPHA_FORMS:
        raise ValueError(f'alpha_form {form!r}, expected one of {ALPHA_FORMS}')
    return form


class PlaneReflectance(nn.Module):
    """
    F0_k = sigmoid(phi_k): one learnable normal-incidence reflectance per glass plane. With `gate` (residual
    separation, 2026-11-29), also s_k = sigmoid(gamma_k), a learnable per-plane gate that multiplies alpha, starting at
    `gate`: a plane whose reflection does not help can switch it off. Models without a gate keep their checkpoints.
    """

    def __init__(self, planes, initial, gate=None):
        super().__init__()
        count = max(int(planes), 1)
        self.logit = nn.Parameter(torch.full((count,), float(torch.logit(torch.tensor(float(initial))))))
        self.gate_logit = nn.Parameter(torch.full((count,), float(torch.logit(torch.tensor(float(gate)))))) if gate else None

    def forward(self):
        return torch.sigmoid(self.logit)

    def gate(self):
        """s_k per plane, or None without a gate."""
        return None if self.gate_logit is None else torch.sigmoid(self.gate_logit)


class OpticalCorrection(nn.Module):
    """h_psi(u, t) = MLP(gamma(x_hat_t(u)), gamma(t), cos theta_t(u)); zero-initialized output layer."""

    def __init__(self, center, extent, bound=0.0, xyz_freqs=4, time_freqs=2, width=64):
        super().__init__()
        self.bound = float(bound)
        self.register_buffer('center', torch.as_tensor(center, dtype=torch.float32).reshape(3))
        self.register_buffer('extent', torch.tensor(max(float(extent), 1e-6)))
        self.register_buffer('xyz_freqs', 2.0 ** torch.arange(xyz_freqs))
        self.register_buffer('time_freqs', 2.0 ** torch.arange(time_freqs))
        in_dim = 3 * (1 + 2 * xyz_freqs) + (1 + 2 * time_freqs) + 1
        self.net = nn.Sequential(nn.Linear(in_dim, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def encode(x, freqs):
        phase = x[..., None] * freqs * torch.pi
        return torch.cat([x, phase.sin().flatten(-2), phase.cos().flatten(-2)], -1)

    def forward(self, points, time, cosine):
        """points (P, 3) glass hits, cosine (P,) -> h (P,)."""
        x = (points - self.center) / self.extent
        t = points.new_full((points.shape[0], 1), float(time))
        h = self.net(torch.cat([self.encode(x, self.xyz_freqs), self.encode(t, self.time_freqs), cosine[:, None]], -1))[:, 0]
        return self.bound * torch.tanh(h / self.bound) if self.bound > 0 else h


class ConstantReflectance(nn.Module):
    """Ablation --ablate_fresnel: one learned reflection weight sigmoid(c) for every glass pixel."""

    def __init__(self, initial):
        super().__init__()
        self.logit = nn.Parameter(torch.logit(torch.tensor(float(initial))))

    def forward(self):
        return torch.sigmoid(self.logit)


RESIDUAL_GATE = 0.5  # the alpha gate's starting value for separation 'residual' (alpha_gate_init < 0, the default)


def alpha_gate_value(params):
    """
    The starting value of the per-plane alpha gate s_k, or 0.0 for none. alpha_gate_init < 0 (the default) means
    RESIDUAL_GATE for separation 'residual' and no gate otherwise; configs written before the gate existed have none.
    train_reflection.py writes the resolved value into reflection/config.json.
    """
    value = float(getattr(params, 'alpha_gate_init', 0.0))
    if value < 0:
        value = RESIDUAL_GATE if getattr(params, 'separation', None) == 'residual' else 0.0
    if not 0 <= value < 1:
        raise ValueError(f'alpha_gate_init {value}: expected a value in (0, 1), 0 for no gate or a negative one for the default')
    return value


def build_blend(params, center, extent, planes=1):
    """
    (optical, constant, reflectance) modules of a Phase II model; any may be None. `reflectance` (learnable F0 per
    glass plane, Step 3) exists with `learn_f0` (configs before Step 3 have none) unless the Fresnel term is ablated;
    it also holds the per-plane alpha gate when alpha_gate_value(params) > 0 (residual separation).
    """
    optical = None if params.pure_fresnel else OpticalCorrection(center, extent, params.optical_bound)
    constant = ConstantReflectance(schlick(torch.tensor(1.0), params.eta_air, params.eta_glass)) if params.ablate_fresnel else None
    learn = getattr(params, 'learn_f0', False) and not params.ablate_fresnel
    gate = alpha_gate_value(params)
    if gate and not learn:
        raise ValueError('The alpha gate lives in the learnable-F0 module: it needs learn_f0 and the Fresnel term (no --no_learn_f0 / --ablate_fresnel)')
    reflectance = PlaneReflectance(planes, pane_f0(params.eta_air, params.eta_glass), gate or None) if learn else None
    return optical, constant, reflectance


def blend_parameter_groups(modules, optical_lr, gate_lr):
    """Adam parameter groups of the blend modules: the alpha gate at gate_lr, everything else at optical_lr. Without a
    gate, one group (the optimizer state of checkpoints written before the gate loads as before)."""
    gates, others = [], []
    for module in modules.values():
        if module is None:
            continue
        for name, parameter in module.named_parameters():
            (gates if name == 'gate_logit' else others).append(parameter)
    groups = [{'params': others, 'lr': optical_lr}] if others else []
    if gates:
        groups.append({'params': gates, 'lr': gate_lr})
    return groups


def ray_mode(params):
    if params.ablate_virtual_camera:
        return 'unreflected'
    return 'pinhole' if params.pinhole_virtual_camera else 'exact'


REFLECTION_RENDERERS = ('raster', 'rays')


def reflection_renderer(params):
    """
    'raster' (gsplat on the mirrored field, gaussian_renderer/reflection_raster.py) or 'rays' (the per-pixel ray
    kernel). A config written before the raster renderer existed has no `reflection_renderer` and keeps 'rays', so
    old models render as they were trained. The pinhole ablation is always rendered with rays.
    """
    renderer = getattr(params, 'reflection_renderer', 'rays')
    if renderer not in REFLECTION_RENDERERS:
        raise ValueError(f'reflection_renderer {renderer!r}, expected one of {REFLECTION_RENDERERS}')
    return 'rays' if ray_mode(params) == 'pinhole' else renderer


def reflection_weight(geometry, view, params, optical=None, constant=None, reflectance=None):
    """alpha (1, H, W) of Eq. (11) (or its Step 3 form) and the correction h (1, H, W), zero off the glass."""
    visible = geometry['visible']
    weight = geometry.get('weight', visible.float())
    if constant is not None:
        base = constant().expand_as(geometry['cosine'])
    elif reflectance is not None:
        base = schlick_f0(geometry['cosine'], reflectance()[geometry['patch'].clamp_min(0).long()])
    else:
        base = schlick(geometry['cosine'], params.eta_air, params.eta_glass)
    h = torch.zeros_like(geometry['cosine'])
    if optical is not None and visible.any():
        h = h.masked_scatter(visible, optical(geometry['hits'][visible], view.time, geometry['cosine'][visible]))
    if alpha_form(params) == 'sigmoid':
        alpha = weight * torch.sigmoid(torch.logit(base.clamp(1e-6, 1 - 1e-6)) + h)
    else:
        alpha = torch.where(visible, weight * (base + h).clamp(0, 1), torch.zeros_like(base))
    gate = reflectance.gate() if reflectance is not None else None
    if gate is not None:  # residual separation: alpha x s_k of the selected plane (alpha is already 0 off the glass)
        alpha = alpha * gate[geometry['patch'].clamp_min(0).long()]
    return alpha[None], h[None]


def render_composite(view, direct, reflection_field, reflection_deformation, patches, settings, params, pipe,
                     optical=None, constant=None, deforming=True, time_offset=0.0, reflectance=None):
    """
    I_hat_t of Eq. (6) for one view.

    direct: {'direct', 'depth', 'alpha'} of the frozen interface (utils/model_io.DirectPass); settings: the first-hit
    rule of glass_geometry.json. Returns composite, direct, reflection, alpha, h (zero off the glass), geometry, the
    Eq. (9b) virtual-camera poses and what densification of G_R needs.
    """
    from utils.model_io import occlusion_settings

    geometry = first_hit(view, patches, pipe.ray_epsilon, occlusion_settings(settings, direct), direct.get('glass_map'))
    mode = ray_mode(params)
    if reflection_renderer(params) == 'raster':
        from gaussian_renderer.reflection_raster import render_reflection_raster

        out = render_reflection_raster(view, reflection_field, reflection_deformation, geometry, patches, mode, deforming, time_offset)
        poses = [dynamic_virtual_camera(view, geometry, patches, k, pipe.ray_epsilon) for k in range(len(patches))]
    else:
        bundle = ray_bundle(view, geometry, patches, mode, pipe.ray_epsilon)
        out = render_reflection(view, reflection_field, reflection_deformation, bundle, patches, pipe, deforming, time_offset)
        poses = bundle['poses']
    alpha, h = reflection_weight(geometry, view, params, optical, constant, reflectance)
    composite = (1 - alpha) * direct['direct'] + alpha * out['reflection']
    out.update(composite=composite, direct=direct['direct'], alpha=alpha, h=h, geometry=geometry, poses=poses)
    return out
