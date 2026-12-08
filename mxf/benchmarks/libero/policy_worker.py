"""Independent checkpoint process for the serial LIBERO suite API."""
import argparse
import hashlib
import json
from pathlib import Path

from mxf.runtime.policy_rpc import serve
from mxf.paths import ROOT
from mxf.resources import verify_weights, digest
from .openpi import Adapter
from .observations import BOUNDARY, SuitePolicy
from .policy import registered_manifest


def create_policy(config):
    if (not isinstance(config, dict) or set(config) != {'schema', 'vla_key', 'manifest_path',
            'model_manifest_sha256', 'instructions', 'seed', 'boundary'}
            or config['schema'] != 'libero-suite-policy.v1' or config['boundary'] != BOUNDARY
            or config['vla_key'] != 'pi05-libero' or type(config['seed']) is not int
            or not 0 <= config['seed'] < 2**31):
        raise ValueError('Unsupported frozen LIBERO metric policy configuration')
    instructions = config['instructions']
    if (not isinstance(instructions, dict) or not 1 <= len(instructions) <= 10
            or any(not isinstance(key, str) or not key or len(key) > 256
                   or not isinstance(value, str) or not value.strip() or len(value) > 4096
                   for key, value in instructions.items())):
        raise ValueError('Invalid frozen LIBERO task instructions')
    manifest = registered_manifest(ROOT, config["manifest_path"])
    if digest(manifest) != config["model_manifest_sha256"]:
        raise ValueError("Policy manifest differs from the request")
    import random
    import numpy as np
    import torch
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    verify_weights("libero")
    policy = Adapter(ROOT / "weights/libero", ROOT / "upstream/openpi")
    return SuitePolicy(policy, instructions, config['seed'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--identity', required=True)
    parser.add_argument('--socket', type=Path, required=True)
    parser.add_argument('--ready', type=Path, required=True)
    args = parser.parse_args()
    with args.config.open('rb') as stream:
        raw = stream.read(4 * 1024**2 + 1)
    if len(raw) > 4 * 1024**2 or hashlib.sha256(raw).hexdigest() != args.identity:
        raise ValueError('LIBERO metric policy request changed or exceeds its budget')
    config = json.loads(raw)
    policy = create_policy(config)

    def ready():
        import os
        import sys
        temporary = args.ready.with_suffix('.tmp')
        if args.ready.exists():
            raise FileExistsError('Use a fresh policy readiness path')
        with temporary.open('x') as stream:
            json.dump({'schema': 'native-policy-ready.v1', 'pid': os.getpid(),
                'identity': args.identity, 'socket': args.socket.name,
                'model_manifest_sha256': config['model_manifest_sha256'], 'boundary': BOUNDARY,
                'validation_status': 'LOADED_NOT_QUALIFIED'}, stream)
        temporary.replace(args.ready)

    methods = ('select_task', 'reset', 'get_action', 'summary')
    serve(args.socket, args.identity, {name: getattr(policy, name) for name in methods}, ready=ready, timeout_seconds=None)


if __name__ == '__main__':
    main()
