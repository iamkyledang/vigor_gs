"""
FPS of the runs trained with the vigor_gs_viet_huynh code (run from that folder):

    --kind vigor  vigor_gs_viet_huynh (VIGOR-GS, deformation MLPs): render_vigor.py's composite per test view:
                  render_direct (interface + its deformation) then render_composite (reflection + its deformation,
                  virtual camera, blend), cfg_args of <model>/reflection
    --kind rt     RT-Splatting (trained with this code's train.py, static): render.py's render(cam, gaussians, pipe, bg)

    python fps_viet.py --kind vigor --model <run> --source <vigor_gs_data scene> --out fps.json --label "..."

Resolution: the run's cfg_args (-r it trained at). Views stay where the run's data_device put them (untimed).
"""

import os
import sys
from argparse import ArgumentParser

import torch

import fps_common


def main():
    cli = ArgumentParser()
    cli.add_argument('--kind', choices=('vigor', 'rt'), required=True)
    cli.add_argument('--model', required=True)
    cli.add_argument('--source', required=True)
    cli.add_argument('--out', required=True)
    cli.add_argument('--label', default='')
    cli.add_argument('--warmup', type=int, default=1)
    cli.add_argument('--repeats', type=int, default=3)
    opts = cli.parse_args()

    from arguments import ModelParams, PipelineParams, get_combined_args

    fps_common.with_argv(opts.model, opts.source)
    parser = ArgumentParser()
    model, pipeline = ModelParams(parser, sentinel=True), PipelineParams(parser)

    with torch.no_grad():
        if opts.kind == 'rt':
            from gaussian_renderer import GaussianModel, render
            from scene import Scene

            args = get_combined_args(parser)
            dataset, pipe = model.extract(args), pipeline.extract(args)
            gaussians = GaussianModel(dataset.sh_degree, dataset)
            scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
            background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device='cuda')
            iteration = scene.loaded_iter

            def run(cam):
                render(cam, gaussians, pipe, background)['final_rendering']

            method = 'RT-Splatting'
        else:
            from gaussian_renderer.vigor import render_composite, render_direct
            from utils.plane_utils import load_plane
            from utils.vigor_utils import PLANE_FILE, REFLECTION_DIR, load_interface, load_reflection

            args = get_combined_args(parser, cfg_subdir=REFLECTION_DIR)
            dataset, pipe = model.extract(args), pipeline.extract(args)
            scene, interface, interface_deform = load_interface(dataset, -1)
            reflection, reflection_deform, blend, iteration = load_reflection(dataset, -1)
            if reflection is None:  # shared-field ablation: the interface doubles as the reflection field
                reflection, reflection_deform = interface, interface_deform
            normal, offset, _ = load_plane(os.path.join(dataset.model_path, PLANE_FILE))
            background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device='cuda')
            use_virtual_camera = not getattr(dataset, 'ablate_virtual_camera', False)

            def run(cam):
                direct_out = render_direct(cam, interface, interface_deform, pipe, background)
                render_composite(cam, direct_out['direct'], direct_out['glass_map'], reflection, pipe, normal, offset,
                                 reflection_offsets=reflection_deform.step(reflection.get_xyz, cam.time), blend=blend,
                                 use_virtual_camera=use_virtual_camera)['composite']

            method = 'vigor_gs_viet_huynh'

        views = scene.getTestCameras()
        size = (views[0].image_width, views[0].image_height)
        fps_common.measure(opts.label or method, views, run, size, opts.out, warmup=opts.warmup, repeats=opts.repeats,
                           extra={'method': method, 'model': opts.model, 'iteration': iteration,
                                  'resolution': dataset.resolution})


if __name__ == '__main__':
    sys.exit(main())
