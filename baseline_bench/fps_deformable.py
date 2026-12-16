"""
FPS of a Deformable 3DGS run (its own code: run from the Deformable-3D-Gaussians folder).

    python fps_deformable.py --model <run with cfg_args> --source <scene> --out fps.json --label "Deformable 3DGS / vsgd"

Timed per test view, as render.py's own timing loop: deform.step(xyz, t) + render(...). The view is moved to the GPU
before and back after (load2gpu_on_the_fly), outside the timed region. Resolution: the run's cfg_args (-r it trained at).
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
    cli.add_argument('--label', default='Deformable 3DGS')
    cli.add_argument('--warmup', type=int, default=1)
    cli.add_argument('--repeats', type=int, default=3)
    opts = cli.parse_args()

    from arguments import ModelParams, PipelineParams, get_combined_args
    from gaussian_renderer import GaussianModel, render
    from scene import DeformModel, Scene

    fps_common.with_argv(opts.model, opts.source)
    parser = ArgumentParser()
    model, pipeline = ModelParams(parser, sentinel=True), PipelineParams(parser)
    args = get_combined_args(parser)
    dataset, pipe = model.extract(args), pipeline.extract(args)

    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
        deform = DeformModel(dataset.is_blender, dataset.is_6dof, chunk_size=getattr(dataset, 'deform_chunk_size', 8192))
        deform.load_weights(dataset.model_path)
        background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device='cuda')
        views = scene.getTestCameras()
        on_the_fly = dataset.load2gpu_on_the_fly

        def prepare(view):
            if on_the_fly:
                view.load2device()
            return view

        def release(view):
            if on_the_fly:
                view.load2device('cpu')

        def run(view):
            xyz = gaussians.get_xyz
            time_input = view.fid.unsqueeze(0).expand(xyz.shape[0], -1)
            d_xyz, d_rotation, d_scaling = deform.step(xyz.detach(), time_input)
            render(view, gaussians, pipe, background, d_xyz, d_rotation, d_scaling, dataset.is_6dof)

        size = (views[0].image_width, views[0].image_height)
        fps_common.measure(opts.label, views, run, size, opts.out, prepare=prepare, release=release, warmup=opts.warmup,
                           repeats=opts.repeats, extra={'method': 'Deformable 3DGS', 'model': opts.model,
                                                        'iteration': scene.loaded_iter, 'resolution': dataset.resolution})


if __name__ == '__main__':
    sys.exit(main())
