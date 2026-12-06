import os


class VABenchEvaluator:
    def __init__(self, save_root_dir, device, samples_per_prompt=5):
        from anyflow_bench import AnyFlowBench
        self.evaluator = AnyFlowBench(
            cache_dir='experiments/pretrained_models', devices=[str(device)], width=1280, height=704,
            vbench_samples_per_prompt=samples_per_prompt,
        )

    def evaluate(self, result_dir):
        return self.evaluator.evaluate(
            os.path.join(result_dir, 'samples'), os.path.join(result_dir, 'evaluation'), model='val_vabench',
        )
