"""
VIGOR-GS end to end: Phase I -> glass patches -> Phase II -> test renders -> metrics.

With --separation sweep (Step 4, the default for new models), the chain is: Phase I-a (sweep_at x the Phase I
iterations, on the original images) -> glass patches -> plane sweep (sweep.py) -> Phase I-b (the rest of Phase I,
with the sweep's confidence blend and the static-transmission penalty) -> glass patches again (from the final Phase
I) -> Phase II -> joint stage (train_joint.py) -> test renders -> metrics. Every step is skipped when done.
Models whose config has no `separation` (before Step 4) keep the chain above.

With --separation residual (2026-11-29): Phase I on the original images only (no plane sweep, no static penalty) ->
glass patches -> Phase II (alpha with a per-plane gate) -> [plane sweep, only with --lambda_sep > 0] -> joint stage
(B pulled toward the sweep transmission with a weight ramped from 0 to --lambda_sep) -> test renders -> metrics.

    python train.py -s <scene> -m <model> [-r 2] [any flag of the steps below]

    train_interface.py   Phase I (Eq. 2-4)               skipped when its checkpoint reached its iterations,
    extract_glass.py     patches P (Sec. 1, Eq. 9)        resumed when it stopped earlier
    train_reflection.py  Phase II (Eq. 5-8)
    render.py            test views, with --components
    metrics.py           results.json

Every flag goes to the steps that know it, so a flag two steps share (--iterations, --lambda_dssim, the learning
rates) sets both phases. Settings for one step only go in --interface_args / --glass_args / --reflection_args, e.g.
--reflection_args "--iterations 20000 --lambda_motion 0.05". A flag that no step knows is an error. With
--ignore_clean_images (the no-separation ablation) there is no Phase II: the direct image is rendered and scored.
"""

import os
import shlex
import sys
from argparse import ArgumentParser, Namespace

import torch

import extract_glass
import metrics
import render
import sweep as sweep_step
import train_interface
import train_joint
import train_reflection
from arguments import (GlassParams, InterfaceOptimizationParams, ModelParams, PipelineParams, ReflectionOptimizationParams, ReflectionParams,
                       SweepParams, load_model_args, saved_architecture)
from utils.model_io import GLASS_GEOMETRY

STEP_FLAGS = {'--resume', '--quiet'}


def known_flags():
    flags = set(STEP_FLAGS)
    for group in (ModelParams, PipelineParams, InterfaceOptimizationParams, GlassParams, SweepParams, ReflectionParams, ReflectionOptimizationParams):
        parser = ArgumentParser(add_help=False)
        group(parser)
        flags |= {option for action in parser._actions for option in action.option_strings}
    return flags


def unknown_flags(tokens):
    flags = known_flags()
    return [t.split('=')[0] for t in tokens if t.startswith('-') and not t.lstrip('-').replace('.', '', 1).isdigit() and t.split('=')[0] not in flags]


def without_source(tokens):
    """The tokens without -s / --source_path and its value: later steps read the scene from the model config."""
    kept, skip = [], False
    for token in tokens:
        if skip:
            skip = False
        elif token in ('-s', '--source_path'):
            skip = True
        elif not token.startswith('--source_path='):
            kept.append(token)
    return kept


def checkpoint_iteration(path):
    return torch.load(path, map_location='cpu', weights_only=False)['iteration'] if os.path.exists(path) else None


def run_phase(module, argv, phase, model_path):
    """Train one phase: skip it when finished, resume it when interrupted."""
    parsed = module.parse(argv, known=True)
    opt = parsed[1] if module is train_interface else parsed[3]
    done = checkpoint_iteration(os.path.join(model_path, phase, 'latest.pth'))
    if done is not None and done >= opt.iterations:
        print(f'[ INFO ] {phase}: already at iteration {done}, skipped')
        return
    module.main(argv + (['--resume'] if done is not None and '--resume' not in argv else []), known=True)


def saved_setting(model_path, given, name):
    """An architecture setting: the saved model's (legacy meaning when its config predates it), else the given one."""
    saved = saved_architecture(model_path)
    return saved.get(name, getattr(given, name)) if saved is not None else getattr(given, name)


def glass_source(model_path):
    path = os.path.join(model_path, GLASS_GEOMETRY)
    if not os.path.exists(path):
        return None
    import json

    return json.load(open(path)).get('source')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    outer = ArgumentParser(add_help=False)
    for step in ('interface', 'glass', 'sweep', 'reflection', 'joint'):
        outer.add_argument(f'--{step}_args', default='')
    outer.add_argument('--only_interface', action='store_true', help='stop after Phase I')
    outer.add_argument('--skip_render', action='store_true')
    outer.add_argument('--skip_metrics', action='store_true')
    outer.add_argument('--skip_lpips', action='store_true')
    chain, shared = outer.parse_known_args(argv)
    if '-h' in shared or '--help' in shared:
        print(__doc__)
        return
    unknown = unknown_flags(shared + shlex.split(chain.interface_args) + shlex.split(chain.glass_args) + shlex.split(chain.sweep_args)
                            + shlex.split(chain.reflection_args) + shlex.split(chain.joint_args))
    if unknown:
        raise SystemExit(f'Unknown arguments (no step uses them): {" ".join(unknown)}')

    interface_args = shared + shlex.split(chain.interface_args)
    given, interface_opt = train_interface.parse(interface_args, known=True)[:2]
    model_path = os.path.abspath(given.model_path)
    later = without_source(shared)
    separating = not saved_setting(model_path, given, 'ignore_clean_images')
    sweeping = saved_setting(model_path, given, 'separation') == 'sweep' and separating
    residual = saved_setting(model_path, given, 'separation') == 'residual' and separating  # Phase I on the original images only
    if sweeping:  # Step 4
        first = max(1, int(round(interface_opt.iterations * interface_opt.sweep_at)))
        if sweep_step.sweep_summary(model_path) is None:
            run_phase(train_interface, interface_args + ['--iterations', str(first)], 'interface', model_path)  # Phase I-a
            if glass_source(model_path) != f'phase_i_iteration_{first}':
                extract_glass.main(later + shlex.split(chain.glass_args), known=True)
            sweep_step.main(later + shlex.split(chain.sweep_args), known=True)
        run_phase(train_interface, interface_args, 'interface', model_path)  # Phase I-b
    else:
        run_phase(train_interface, interface_args, 'interface', model_path)
    if chain.only_interface:
        return
    model_args = load_model_args(Namespace(model_path=model_path))
    if not model_args.ignore_clean_images:
        final = f'phase_i_iteration_{interface_opt.iterations}'
        if chain.glass_args or not os.path.exists(os.path.join(model_path, GLASS_GEOMETRY)) or ((sweeping or residual) and glass_source(model_path) != final):
            extract_glass.main(later + shlex.split(chain.glass_args), known=True)
        run_phase(train_reflection, later + shlex.split(chain.reflection_args), 'reflection', model_path)
        if sweeping or residual:
            reflection_opt = train_reflection.parse(later + shlex.split(chain.reflection_args), known=True)[3]
            joint_argv = later + shlex.split(chain.reflection_args) + shlex.split(chain.joint_args)
            joint_opt = train_joint.parse(joint_argv, known=True)[1]
            total = train_joint.joint_iterations(reflection_opt.iterations, joint_opt.joint_fraction)
            if (train_joint.joint_done(model_path) or 0) < total:
                if residual and joint_opt.lambda_sep > 0 and sweep_step.sweep_summary(model_path) is None:
                    sweep_step.main(later + shlex.split(chain.sweep_args), known=True)  # from the final Phase I and its planes
                train_joint.main(joint_argv, known=True)
    if not chain.skip_render:
        render.main(['-m', model_path, '--skip_train', '--components'])
    if not chain.skip_metrics:
        metrics.evaluate([model_path], skip_lpips=chain.skip_lpips)


if __name__ == '__main__':
    main()
