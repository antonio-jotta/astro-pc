"""Lossless controller-output and pruning-event trace for the upstream PC trainer."""
import numpy as np


class ScheduleTrace:
    def __init__(self, model):
        self.masks = [model.phago[i].alive_mask.clone() for i in range(len(model.layers))]
        self.gains = []
        self.removals = []

    def append(self, model, metrics):
        self.gains.append(metrics['astro_controller_effective_gains'])
        step = len(self.gains)
        for layer, count in enumerate(metrics['phago_num_newly_pruned_layers']):
            if count:
                mask = model.phago[layer].alive_mask
                flat_indices = (self.masks[layer] & ~mask).flatten().nonzero().flatten().tolist()
                if len(flat_indices) != int(count):
                    raise ValueError(f'Pruning-event count mismatch at step {step}, layer {layer}')
                self.removals.extend((step, layer, index) for index in flat_indices)
                self.masks[layer].copy_(mask)

    def save(self, path):
        with path.open('xb') as f:
            np.savez_compressed(f, gains=np.array(self.gains, dtype=np.float32),
                                removals=np.array(self.removals, dtype=np.int32).reshape(-1, 3))
