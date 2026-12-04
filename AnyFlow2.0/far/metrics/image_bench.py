"""Image benchmark adapter for the shared distributed evaluation entry."""

import os
from pathlib import Path
import sys


class ImageBenchEvaluator:
    def __init__(self, cfg, device):
        options = cfg['val']['eval_cfg']['val_image_bench']
        if options.get('bench_source'):
            sys.path.insert(0, options['bench_source'])
        from bench_image import ImageBench

        self.evaluator = ImageBench(runtime=options['runtime'])
        self.cfg = cfg

    def evaluate(self, result_dir):
        dataset = self.cfg['datasets']['val_image_bench']
        return self.evaluator.evaluate_distributed(
            os.path.join(result_dir, 'samples'), records_path=dataset['prompt_path'],
            caption_key=dataset.get('caption_key', 'prompt'), model=self.cfg['name'],
            generation_config=dict(
                pipeline=self.cfg['val']['val_pipeline'],
                num_inference_steps=int(Path(result_dir).name.removeprefix('sample_step_')),
                iteration=Path(result_dir).parent.name.removeprefix('iter_'),
                scheduler=self.cfg['models'].get('scheduler_cfg', {}),
                height=dataset.get('height', 1024), width=dataset.get('width', 1024),
                checkpoint=self.cfg['models']['transformer_cfg'].get('pretrained_path'),
            ),
        )
