"""
FPS of a TR-Gaussians run (its own code and environment: run from the TR-Gaussians folder).

    python fps_trgs.py --model <run with cfg_args> --source <tr_gaussians_data scene> --out fps.json --label "..."

Timed per test view, as evaluate.py's render_set renders one image: render_2_gs(view, gaussians, glass_gaussians, ...)
with the settings of the lab run (train_mode=False, opt_stage=2, --max_mirror 1, plane model in eval mode, mask_path
cleared). Metrics and image saving are outside the timed region. Resolution: the run's cfg_args (-r it trained at).
"""

import sys
from argparse import ArgumentParser

import torch

import fps_common


def main():
    cli = ArgumentParser()
    cli.add_argument('--model', required=True)
    cli.add_argument('--source', required=True)
    cli.add_argument('--out', required=True)
    cli.add_argument('--label', default='TR-Gaussians')
    cli.add_argument('--iteration', type=int, default=30000)
    cli.add_argument('--max_mirror', type=int, default=1)
    cli.add_argument('--warmup', type=int, default=1)
    cli.add_argument('--repeats', type=int, default=3)
    opts = cli.parse_args()

    from arguments import ModelParams, OptimizationParams, PipelineParams, get_combined_args
    from gaussian_renderer import GaussianModel, render_2_gs
    from scene import Scene

    fps_common.with_argv(opts.model, opts.source)
    parser = ArgumentParser()
    model, pipeline = ModelParams(parser, sentinel=True), PipelineParams(parser)
    OptimizationParams(parser)
    args = get_combined_args(parser)
    dataset, pipe = model.extract(args), pipeline.extract(args)

    with torch.no_grad():
        dataset.mask_path = ''
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=opts.iteration, shuffle=False,
                      dataset_type='mirrornerf' if pipe.is_mirror else 'rtr')
        glass_gaussians = scene.glass_gaussians
        background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device='cuda')
        gaussians.plane_model.eval_mode = True
        views = scene.getTestCameras()

        def run(view):
            render_2_gs(view, gaussians, glass_gaussians, pipe, bg_color=background, scaling_modifier=1.0,
                        train_mode=False, opt_stage=2, is_mirror=pipe.is_mirror, max_mirror=opts.max_mirror)

        size = (views[0].image_width, views[0].image_height)
        fps_common.measure(opts.label, views, run, size, opts.out, warmup=opts.warmup, repeats=opts.repeats,
                           extra={'method': 'TR-Gaussians', 'model': opts.model, 'iteration': scene.loaded_iter,
                                  'resolution': dataset.resolution, 'max_mirror': opts.max_mirror})


if __name__ == '__main__':
    sys.exit(main())
