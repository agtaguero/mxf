"""Raw 256 RGB boundary and serial action queue, without camera resampling."""
from collections import deque

import numpy as np

BOUNDARY = 'libero-raw256-suite.v1'
RGB_FIELDS = ('agentview_image', 'robot0_eye_in_hand_image')
STATE_FIELDS = {'robot0_eef_pos': 3, 'robot0_eef_quat': 4, 'robot0_gripper_qpos': 2}
STATE_DTYPES = (np.float32, np.float64)


def observation_input(observation):
    """Keep native pixels and state precision through the upstream axis-angle conversion."""
    result = {}
    for name in RGB_FIELDS:
        value = observation[name]
        if not isinstance(value, np.ndarray) or value.shape != (256, 256, 3) or value.dtype != np.uint8:
            raise ValueError('LIBERO requires raw 256x256 uint8 RGB: ' + name)
        result[name] = np.ascontiguousarray(value)
    for name, size in STATE_FIELDS.items():
        value = np.asarray(observation[name])
        if value.shape != (size,) or value.dtype not in STATE_DTYPES or not np.isfinite(value).all():
            raise ValueError('Invalid native LIBERO state: ' + name)
        result[name] = np.ascontiguousarray(value)
    return result


class SuitePolicy:
    def __init__(self, policy, instructions, seed):
        self.policy, self.instructions = policy, instructions
        self.instruction = None
        self.queue = deque()
        self.resets = self.actions = self.forwards = 0
        self.needs_reset = True
        self.seed = seed
        policy.reset(seed)

    def select_task(self, task_id):
        self.instruction = self.instructions[task_id]
        self.needs_reset = True

    def reset(self):
        self.queue.clear()
        self.policy.reset_episode()
        self.resets += 1
        self.needs_reset = False

    def get_action(self, observation):
        prepared = observation_input(observation)
        if self.needs_reset or self.instruction is None:
            raise ValueError('Select a task and reset the episode before inference')
        if not self.queue:
            chunk = np.asarray(self.policy.predict_chunk(prepared, self.instruction))
            if (chunk.ndim != 2 or chunk.shape[1] != 7
                    or not 1 <= self.policy.execution_horizon <= len(chunk) <= 100
                    or not np.isfinite(chunk[:self.policy.execution_horizon]).all()):
                raise ValueError('Invalid LIBERO action chunk')
            self.queue.extend(chunk[:self.policy.execution_horizon])
            self.forwards += 1
        self.actions += 1
        return self.queue.popleft()

    def summary(self):
        return {'boundary': BOUNDARY, 'algorithm_resets': self.resets, 'action_batches': self.actions,
                'model_forwards': self.forwards, 'inference_order': 'serial_task_episode_action',
                'policy_seed': self.seed, 'policy_seeded_once': True}
