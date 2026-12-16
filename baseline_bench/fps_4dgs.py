"""
FPS of a 4DGaussians run (its own code and environment: run from the 4DGaussians folder).

    python fps_4dgs.py --model <run with cfg_args> --source <vigor_gs_data scene>/colmap --configs arguments/hypernerf/default.py \
        --out fps.json --label "..." [-- --no_ds]

Timed per test view, as render.py's render_set renders one image: render(view, gaussians, pipeline, background,
cam_type) at the final iteration (the deformation field is evaluated inside render). The test cameras are read from
the dataset (image loading) before timing. Arguments after `--` are passed to the run's parser exactly as the lab run
passed them to render.py (e.g. --no_ds for WayveScene101: render.py's command-line defaults override cfg_args).
Resolution: the run's cfg_args (-r it trained at).
"""

import sys
from argparse import ArgumentParser

import torch

import fps_common


def main():
    argv = sys.argv[1:]
    passthrough = []
    if '--' in argv:
        passthrough = argv[argv.index('--') + 1:]
        argv = argv[:argv.index('--')]
    cli = ArgumentParser()
    cli.add_argument('--model', required=True)
    cli.add_argument('--source', required=True)
    cli.add_argument('--configs', required=True)
    cli.add_argument('--out', required=True)
    cli.add_argument('--label', default='4DGS')
    cli.add_argument('--iteration', type=int, default=14000)
    cli.add_argument('--warmup', type=int, default=1)
    cli.add_argument('--repeats', type=int, default=3)
    opts = cli.parse_args(argv)

    from arguments import ModelHiddenParams, ModelParams, PipelineParams, get_combined_args
    from gaussian_renderer import GaussianModel, render
    from scene import Scene
    from utils.config_compat import load_config
    from utils.params_utils import merge_hparams

    fps_common.with_argv(opts.model, opts.source, ['--configs', opts.configs, *passthrough])
    parser = ArgumentParser()
    model, pipeline, hyper = ModelParams(parser, sentinel=True), PipelineParams(parser), ModelHiddenParams(parser)
    parser.add_argument('--configs', type=str)
    args = get_combined_args(parser)
    args = merge_hparams(args, load_config(args.configs))
    dataset, hp, pipe = model.extract(args), hyper.extract(args), pipeline.extract(args)

    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, hp)
        scene = Scene(dataset, gaussians, load_iteration=opts.iteration, shuffle=False)
        cam_type = scene.dataset_type
        background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device='cuda')
        test = scene.getTestCameras()
        views = [test[i] for i in range(len(test))]  # FourDGSdataset loads the image on access: do it before timing

        def run(view):
            render(view, gaussians, pipe, background, cam_type=cam_type)

        size = (views[0].image_width, views[0].image_height)
        fps_common.measure(opts.label, views, run, size, opts.out, warmup=opts.warmup, repeats=opts.repeats,
                           extra={'method': '4DGS', 'model': opts.model, 'iteration': scene.loaded_iter,
                                  'resolution': dataset.resolution, 'configs': opts.configs, 'extra_args': passthrough})


if __name__ == '__main__':
    sys.exit(main())
