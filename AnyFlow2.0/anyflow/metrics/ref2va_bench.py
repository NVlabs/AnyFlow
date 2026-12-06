import os


class Ref2VABenchEvaluator:
    def __init__(self, device, metadata_path, asset_root):
        from anyflow_ref2va_bench import Ref2VABench
        self.evaluator = Ref2VABench(
            cache_dir='experiments/pretrained_models', devices=[str(device)],
            metadata_path=metadata_path, asset_root=asset_root,
        )

    def evaluate(self, result_dir):
        return self.evaluator.evaluate(
            os.path.join(result_dir, 'samples'), os.path.join(result_dir, 'evaluation'), model='val_ref2va_bench',
        )
