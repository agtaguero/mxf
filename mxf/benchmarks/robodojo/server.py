"""Serve the upstream RoboDojo checkpoint from this checkout on loopback."""
import asyncio
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit
from mxf.resources import file_digest, read_lock, verify_weights
from mxf.paths import project_file


def setup_paths(root: Path, source: Path) -> None:
    xpolicy = source / "XPolicyLab"
    openpi = xpolicy / "policy/Pi_05/openpi"
    sys.path[:0] = [str(source), str(xpolicy), str(openpi / "src"), str(openpi / "packages/openpi-client/src")]
    os.environ["OPENPI_DATA_HOME"] = str(root / ".runtime/cache/openpi")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["WANDB_MODE"] = "disabled"


def bind_local_inputs(root: Path) -> Path:
    """Resolve the registered tokenizer without writing OpenPI cache metadata."""
    from openpi.shared import download

    tokenizer = read_lock("robodojo/policy.json", root)["tokenizer"]
    fixed = project_file(tokenizer["path"], root)
    if file_digest(fixed) != tokenizer["sha256"]:
        raise ValueError("Unexpected RoboDojo tokenizer")

    def local_only(location, **_kwargs):
        if str(location) == "gs://big_vision/paligemma_tokenizer.model":
            return fixed
        if "://" in str(location):
            raise ValueError("Unregistered remote RoboDojo input")
        return Path(location).expanduser().resolve(strict=True)

    download.maybe_download = local_only
    return fixed


def run_server(config, ready_fd):
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig
    from XPolicyLab.policy.Pi_05.model import Model

    server = PolicyServer(Model(config), PolicyServerConfig(
        host=config["host"], port=config["port"],
        ws_ping_interval_s=config.get("ws_ping_interval_s", 20.0),
        ws_ping_timeout_s=config.get("ws_ping_timeout_s", 20.0),
    ))

    async def run():
        await server.start()
        try:
            # The upstream server owns the listener and reports the OS-assigned port.
            if ready_fd is not None:
                with os.fdopen(ready_fd, "wb") as notice:
                    notice.write(urlsplit(server.url).port.to_bytes(2, "big"))
            await server.serve_forever()
        finally:
            await server.stop()

    asyncio.run(run())


def serve(args, root: Path, source: Path) -> None:
    spec = read_lock("robodojo/policy.json", root)["checkpoints"][str(args.seed)]
    checkpoint = project_file(spec["path"], root).resolve()
    if args.checkpoint is not None and args.checkpoint.expanduser().resolve() != checkpoint:
        raise ValueError(f"Checkpoint directory differs from the registered training seed {args.seed}")
    verify_weights("robodojo", root, training_seed=args.seed)
    setup_paths(root, source)
    bind_local_inputs(root)
    for required in ("params/_METADATA", "params/manifest.ocdbt", "assets/arx_x5_sim/norm_stats.json"):
        if not (checkpoint / required).is_file():
            raise FileNotFoundError(checkpoint / required)
    if (checkpoint / "model.safetensors").exists():
        raise RuntimeError("The admitted RoboDojo checkpoint uses Orbax/JAX, not a Torch override")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["JAX_PLATFORMS"] = "cuda"
    import yaml

    cfg = yaml.safe_load((source / "XPolicyLab/policy/Pi_05/deploy.yml").read_text())
    cfg.update({"model_path": str(checkpoint), "checkpoint_num": 59999, "bench_name": "RoboDojo",
                "task_name": args.task, "seed": args.seed, "env_cfg_type": "arx_x5", "action_type": "joint",
                "train_config_name": spec["train_config_name"],
                "action_dim": 14, "host": "127.0.0.1",
                "port": cfg["port"] if args.port is None else args.port, "protocol": "ws"})
    print(json.dumps({"event": "starting_official_policy_server", "checkpoint": spec["path"],
                      "task": args.task, "checkpoint_seed": args.seed, "train_config_name": cfg["train_config_name"],
                      "inference_rng_initial_seed": getattr(args, "policy_seed", None) or 0,
                      "episode_reset_rewinds_rng": False, "host": cfg["host"], "port": cfg["port"]}), flush=True)
    policy_seed = getattr(args, "policy_seed", None)
    if policy_seed is None:
        run_server(cfg, getattr(args, "ready_fd", None))
        return
    # The pinned factory initializes _rng internally. Set it once at construction,
    # before the WS server admits any observations. Episode reset clears history.
    from openpi.policies import policy_config
    import jax
    original = policy_config.create_trained_policy
    def seeded_policy(*factory_args, **kwargs):
        policy = original(*factory_args, **kwargs)
        policy._rng = jax.random.key(policy_seed)
        return policy
    policy_config.create_trained_policy = seeded_policy
    try:
        run_server(cfg, getattr(args, "ready_fd", None))
    finally:
        policy_config.create_trained_policy = original
