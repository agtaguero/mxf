"""Preserve independent policy and native environment random streams."""
import random
from contextlib import contextmanager

import numpy as np


class EnvironmentRNG:
    """LIBERO env.seed uses NumPy's global RNG; isolate it from global seed 7.

    One state is carried across environment construction, tasks and episodes.
    No concurrent calls occur inside a suite worker.
    """
    def __init__(self, seed):
        self.state = np.random.RandomState(seed).get_state()

    @contextmanager
    def active(self):
        previous = np.random.get_state()
        np.random.set_state(self.state)
        try:
            yield
        finally:
            self.state = np.random.get_state()
            np.random.set_state(previous)

    def call(self, function, *args, **kwargs):
        with self.active():
            return function(*args, **kwargs)
