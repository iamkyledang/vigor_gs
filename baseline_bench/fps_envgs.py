"""
FPS of an EnvGS run (EasyVolcap; its own code and environment: run from the EnvGS folder).

    python fps_envgs.py --config configs/exps/envgs/vigor/envgs_<scene>.yaml --out fps.json --label "..."

Builds the runner exactly as `evc-test -c <config>` does (easyvolcap.scripts.main.test, dry run), loads the final
model (data/trained_model/<exp>/latest.pt) and times, per test view (val_dataloader = split.json test views), what
the runner's test_generator does for one image except the evaluator and visualizer: self.model(batch) under the
same inference_mode / no_grad / autocast settings (Gaussian rasterization, environment Gaussians, OptiX ray tracing,
composition). Loading the batch and moving it to the GPU (to_cuda) are outside the timed region.
Resolution: the dataset config's ratio (1.0, or 0.5 = 1635x612 for WayveScene101).
"""

import sys
from argparse import ArgumentParser

import torch

import fps_common


def main():
    cli = ArgumentParser()
    cli.add_argument('--config', required=True)
    cli.add_argument('--out', required=True)
    cli.add_argument('--label', default='EnvGS')
    cli.add_argument('--warmup', type=int, default=1)
    cli.add_argument('--repeats', type=int, default=3)
    opts = cli.parse_args()

    sys.argv = [sys.argv[0], '-t', 'test', '-c', opts.config]  # parsed by easyvolcap.engine at import time
    from easyvolcap.engine import cfg  # noqa: E402
    from easyvolcap.scripts.main import test  # noqa: E402
    from easyvolcap.utils.data_utils import add_iter, to_cuda  # noqa: E402

    runner = test(cfg, dry_run=True)
    epoch = runner.load_network()
    runner.maybe_jit_model()
    runner.model.train(runner.test_using_train_mode)
    batches = list(runner.val_dataloader)  # CPU batches (image loading), before timing
    it = epoch * runner.ep_iter - 1
    total_iter = getattr(runner, 'total_iter', runner.epochs * runner.ep_iter)
    meta = batches[0]['meta']
    size = (int(torch.as_tensor(meta['W']).reshape(-1)[0]), int(torch.as_tensor(meta['H']).reshape(-1)[0]))

    def prepare(batch):
        return to_cuda(add_iter(batch, it, total_iter))

    def run(batch):
        with torch.inference_mode(runner.test_using_inference_mode), torch.no_grad(), \
                torch.cuda.amp.autocast(enabled=runner.test_use_amp, cache_enabled=runner.test_amp_cached):
            runner.model(batch)

    fps_common.measure(opts.label, batches, run, size, opts.out, prepare=prepare, warmup=opts.warmup, repeats=opts.repeats,
                       extra={'method': 'EnvGS', 'config': opts.config, 'model': str(runner.trained_model), 'epoch': epoch})


if __name__ == '__main__':
    sys.exit(main())
