"""
FPS of a SpectroMotion run (its own code: run from the SpectroMotion folder).

    python fps_spectromotion.py --model <run with cfg_args> --source <scene> --out fps.json --label "SpectroMotion / vsgd"

Timed per test view, the work of render.py's render_set for one image: deform.step, the normals and reflection
directions, deform_env.step and render(...) at the loaded iteration. The view is moved to the GPU before and back after,
outside the timed region. Resolution: the run's cfg_args.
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
    cli.add_argument('--label', default='SpectroMotion')
    cli.add_argument('--warmup', type=int, default=1)
    cli.add_argument('--repeats', type=int, default=3)
    opts = cli.parse_args()

    from arguments import ModelParams, OptimizationParams, PipelineParams, get_combined_args
    from gaussian_renderer import GaussianModel, render
    from scene import DeformEnvModel, DeformModel, Scene
    from utils.general_utils import reflect, safe_normalize

    fps_common.with_argv(opts.model, opts.source)
    parser = ArgumentParser()
    model, optimization, pipeline = ModelParams(parser, sentinel=True), OptimizationParams(parser), PipelineParams(parser)
    args = get_combined_args(parser)
    dataset, opt, pipe = model.extract(args), optimization.extract(args), pipeline.extract(args)

    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, dataset.brdf_envmap_res)
        scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
        chunk_size = getattr(dataset, 'deform_chunk_size', 32768)
        deform = DeformModel(chunk_size=chunk_size)
        deform.load_weights(dataset.model_path)
        deform_env = DeformEnvModel(dataset.t_multires, chunk_size=chunk_size)
        deform_env.load_weights(dataset.model_path)
        background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device='cuda')
        views = scene.getTestCameras()
        iteration = scene.loaded_iter

        def prepare(view):
            view.load2device()
            return view

        def release(view):
            view.load2device('cpu')

        def run(view):
            xyz = gaussians.get_xyz
            time_input = view.fid.unsqueeze(0).expand(xyz.shape[0], -1)
            d_xyz, d_rotation, d_scaling = deform.step(xyz.detach(), time_input)
            gb_pos = gaussians.get_xyz + d_xyz
            view_pos = view.camera_center.repeat(gaussians.get_opacity.shape[0], 1)
            d_viewdir_normalized = safe_normalize(view_pos - gb_pos)
            normal, _ = gaussians.get_normal(gaussians.get_scaling, gaussians.get_rotation, d_scaling, d_rotation, d_viewdir_normalized)
            reflvec = safe_normalize(reflect(d_viewdir_normalized, normal))
            d_reflvec = deform_env.step(reflvec.detach(), time_input)
            render(view, gaussians, pipe, background, d_xyz, d_rotation, d_scaling, d_reflvec, iteration, opt)

        size = (views[0].image_width, views[0].image_height)
        fps_common.measure(opts.label, views, run, size, opts.out, prepare=prepare, release=release, warmup=opts.warmup,
                           repeats=opts.repeats, extra={'method': 'SpectroMotion', 'model': opts.model,
                                                        'iteration': iteration, 'resolution': dataset.resolution})


if __name__ == '__main__':
    sys.exit(main())
