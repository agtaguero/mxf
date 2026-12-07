"""RoboCasa policy IO and state checks over the shared bounded transport."""
from pathlib import Path

from mxf.runtime.policy_process import JsonPolicyTransport
from . import io, native_input
from .policy import (PROTOCOL, HORIZON, EXECUTION_HORIZON, MAX_PACKET, _digest,
                     _chunk, _validate_state, encode_observation)
from mxf.runtime.policy_protocol import (PolicyError, PolicyTimeout as PolicyTimeout, PolicyRemoteError as PolicyRemoteError,
    validate_rng as _validate_rng)


PAIRED_SOCKET = Path("/run/sim-pair/control/robocasa.sock")


class JsonPolicyProcess(JsonPolicyTransport):
    protocol = PROTOCOL
    max_packet = MAX_PACKET
    forward_operations = frozenset({'predict', 'predict_native'})

    def _validate_metadata(self, metadata):
        if (metadata.get("profile") != io.PROFILE or metadata.get("prediction_horizon") != HORIZON
                or metadata.get("action_width") != 12
                or metadata.get("action_dtype") != "float64"
                or metadata.get("execution_horizon") != EXECUTION_HORIZON):
            raise PolicyError("Worker declared incompatible RoboCasa mobile model dimensions")

    def _validate_state(self, state):
        _validate_state(state, self.identity_sha256)

    def predict_chunk(self, observation, instruction=None):
        if instruction is not None:
            observation = {**observation, "instruction": instruction}
        return self._predict("predict", encode_observation(observation))

    def predict_native(self, inputs):
        return self._predict("predict_native", native_input.encode(inputs))

    def _predict(self, operation, encoded):
        response = self._request(operation, encoded)
        try:
            actions = _chunk(response["actions"])
            evidence = response["forward"]
            if evidence.get("real_model_forward") is not True and not self.allow_synthetic:
                raise ValueError("A real checkpoint forward is required")
            if (type(evidence.get("index")) is not int or evidence["index"] != self.forward_count + 1
                    or evidence.get("observation_sha256") != encoded["observation_sha256"]
                    or evidence.get("actions_sha256") != _digest(actions.astype("<f8").tobytes())
                    or evidence.get("identity_sha256") != self.identity_sha256):
                raise ValueError("Forward evidence does not match request/actions/model")
            for key in ("rng_before", "rng_after"):
                _validate_rng(evidence[key])
            if self._last_rng is not None and evidence["rng_before"] != self._last_rng:
                raise ValueError("Forward RNG is discontinuous with acknowledged state")
            self.forward_count, self.last_forward = evidence["index"], evidence
            self._last_rng = evidence["rng_after"]
            return actions
        except Exception as error:
            self.close(error=error)
            raise PolicyError(f"Invalid native policy forward: {error}") from error
