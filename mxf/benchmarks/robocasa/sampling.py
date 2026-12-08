"""Sample the upstream Gym kitchen with reproducible counter-region ordering."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np


@contextmanager
def ordered_counter_regions():
    from robocasa.models.fixtures.counter import Counter

    original = Counter.get_reset_regions

    def regions(counter, env, ref=None, *args, **kwargs):
        result = original(counter, env, ref, *args, **kwargs)
        if ref is None or len(result) < 2:
            return result
        # Upstream deduplicates referenced counter geoms with set(XML elements).
        # Their identity order changes between processes before the seeded draw.
        ordered = sorted(result.values(), key=lambda region: (tuple(region["offset"]), tuple(region["size"])))
        return {f"geom_{i}": region for i, region in enumerate(ordered)}

    with patch.object(Counter, "get_reset_regions", regions):
        yield


def make_kitchen(task, split, seed, **kwargs):
    import gymnasium as gym
    import robocasa  # noqa: F401 - registers the upstream Gym environments

    class SeededKitchen(gym.Wrapper):
        def reset(self, **options):
            with ordered_counter_regions():
                return self.env.reset(**options)

    np.random.seed(seed)
    # The upstream Gym constructor also samples a kitchen before the first reset.
    with ordered_counter_regions():
        return SeededKitchen(gym.make(f"robocasa/{task}", split=split, seed=seed, **kwargs))
