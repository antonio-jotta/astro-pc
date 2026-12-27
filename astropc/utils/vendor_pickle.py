"""Pickle module for torch.load on trusted checkpoints from the pinned MNIST implementation."""

import pickle
from pickle import load as load


class Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "pc" and name in ("FractionalLayerMemory", "FractionalPlasticityState"):
            module = "astropc.core.memory"
        elif module in ("pc", "controller", "early_stopping", "config", "model", "data", "engine"):
            module = f"astropc.core.{module}"
        elif module == "controller_configs":
            module = "astropc.core.config"
        elif module == "astro_phagocytosis":
            module = "astropc.core.phagocytosis"
        return super().find_class(module, name)
