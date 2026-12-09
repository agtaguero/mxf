"""Record upstream kitchen sampling and reproduce its region order in the scorer."""
from contextlib import contextmanager
import random
from unittest.mock import patch

import numpy as np


def global_rng():
    return {"numpy": np.random.get_state(), "python": random.getstate()}


def restore_global_rng(state):
    np.random.set_state(tuple(state["numpy"]))
    version, internal, gaussian = state["python"]
    random.setstate((version, tuple(internal), gaussian))


def reset_rng(gym):
    """Random streams immediately before a reset of the persistent native Gym."""
    return {"kitchen": gym.unwrapped.env.rng.bit_generator.state, **global_rng()}


def restore_reset_rng(gym, state):
    gym.unwrapped.env.rng.bit_generator.state = state["kitchen"]
    restore_global_rng(state)


@contextmanager
def ordered_counter_regions(*, record=None, replay=None):
    from robocasa.models.fixtures.counter import Counter

    original = Counter.get_reset_regions
    index = 0

    def regions(counter, env, ref=None, *args, **kwargs):
        nonlocal index
        result = original(counter, env, ref, *args, **kwargs)
        if ref is None or len(result) < 2:
            return result
        def geometry(region):
            return tuple(region["offset"]), tuple(region["size"])

        # The set of XML elements upstream has a process-dependent iteration order.
        if record is not None:
            record.append({"counter": counter.name, "regions": [(k, *geometry(v)) for k, v in result.items()]})
            return result
        if replay is not None:
            if index >= len(replay):
                raise ValueError("Extra RoboCasa counter-region draw during replay")
            entry = replay[index]
            index += 1
            expected = [(k, (tuple(offset), tuple(size))) for k, offset, size in entry["regions"]]
            if (entry["counter"] != counter.name
                    or sorted(g for _, g in expected) != sorted(map(geometry, result.values()))):
                raise ValueError("RoboCasa counter-region candidates differ from the native draw")
            by_geometry = {geometry(v): v for v in result.values()}
            return {k: by_geometry[g] for k, g in expected}
        # Standalone diagnostics can regenerate a case without a native recording.
        ordered = sorted(result.values(), key=geometry)
        return {f"geom_{i}": region for i, region in enumerate(ordered)}

    with patch.object(Counter, "get_reset_regions", regions):
        yield
    if replay is not None and index != len(replay):
        raise ValueError("Missing RoboCasa counter-region draws during replay")


@contextmanager
def record_counter_regions(path):
    from mxf.records import write_json
    draws = []
    with ordered_counter_regions(record=draws):
        yield
    write_json(path, draws)


def make_kitchen(task, split, seed, *, global_state=None, native_sampling=False, **kwargs):
    import gymnasium as gym
    import robocasa  # noqa: F401 - registers the upstream Gym environments

    class SeededKitchen(gym.Wrapper):
        def reset(self, **options):
            with ordered_counter_regions():
                return self.env.reset(**options)

    if global_state is None:
        np.random.seed(seed)
    else:
        restore_global_rng(global_state)
    if native_sampling:
        return gym.make(f"robocasa/{task}", split=split, seed=seed, **kwargs)
    # The upstream Gym constructor also samples a kitchen before the first reset.
    with ordered_counter_regions():
        return SeededKitchen(gym.make(f"robocasa/{task}", split=split, seed=seed, **kwargs))
