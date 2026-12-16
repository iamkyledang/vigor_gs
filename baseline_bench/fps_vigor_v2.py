"""
FPS of a VIGOR-GS v2 run (residual_lambda0 of vigor_gs_v2; run from the code it was trained with, the lab's
/user-data/Lighting_GS_ablations/vigor_gs_quan_dang, in the VIGOR-GS environment):

    python fps_vigor_v2.py --model <run folder with config.json, interface/, reflection/, joint/> --out fps.json --label "..."

The frames are measure_fps_main.py's (the timing of the vigor_gs_quan_dang rows): model_args_for + composite_frames,
i.e. render.py's test pass of the joint stage (load_interface(joint=True), load_reflection(joint=True): the content of
test/joint_<iterations>, the folder the table scores), every frame rendered (direct pass not cached). Timed with
fps_common.measure (idle GPU wait, 1 warm-up + 3 timed passes, CUDA events around one test-view render), the same
record as the other baselines' fps.json. Nothing in the run folder is written (measure_fps_main.py would write its
timing over render_stats.json / results.json under ours_<iteration>, which in these folders is another render).
"""

import sys
from argparse import ArgumentParser
from pathlib import Path

import fps_common


def main():
    cli = ArgumentParser()
    cli.add_argument('--model', required=True)
    cli.add_argument('--out', required=True)
    cli.add_argument('--label', default='vigor_gs_quan_dang v2')
    cli.add_argument('--warmup', type=int, default=1)
    cli.add_argument('--repeats', type=int, default=3)
    opts = cli.parse_args()

    import measure_fps_main as main_fps

    model_args = main_fps.model_args_for(opts.model)
    cameras, frame, _ = main_fps.composite_frames(model_args)
    if not (Path(opts.model) / 'joint' / 'reflection.pth').exists():
        raise SystemExit(f'{opts.model}: no joint stage (joint/reflection.pth): not the joint_<iterations> model')
    size = (cameras[0].image_width, cameras[0].image_height)
    fps_common.measure(opts.label, cameras, frame, size, opts.out, warmup=opts.warmup, repeats=opts.repeats,
                       extra={'method': 'vigor_gs_quan_dang v2', 'model': opts.model, 'scored_folder': 'test/joint_30000',
                              'timing': 'measure_fps_main.composite_frames (joint stage)',
                              'resolution': model_args.resolution})


if __name__ == '__main__':
    sys.exit(main())
