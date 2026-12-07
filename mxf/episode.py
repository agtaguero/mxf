"""Validate policy episode termination against the original horizon."""


def policy_record(result, registry_horizon, manifest_entry):
    benchmark = result.get("physics_backend") or result.get("backend")
    if benchmark != "motrixsim" or result.get("rgb_renderer") != "motrixsim":
        return None
    if result.get("mode", "independent_policy") != "independent_policy" or not result.get("policy_identity"):
        return None
    actions = result.get("policy_action_count", result.get("steps"))
    horizon = result.get("policy_horizon", result.get("horizon"))
    if type(actions) is not int or type(horizon) is not int or horizon != registry_horizon or not (0 < actions <= horizon):
        return None
    reason = result.get("end_reason")
    success = result.get("success")
    terminal = ((reason == "success" and success is True) or
                (success is False and (reason == "horizon" and actions == horizon or
                                       reason == "task_failure" and result.get("task_failed") is True)))
    forwards = result.get("forwards", result.get("policy_forwards", 0))
    if not terminal or type(forwards) is not int or not 1 <= forwards <= actions:
        return None
    binding = manifest_entry.get("policy_binding", {})
    return {"actions": actions, "horizon": horizon, "end_reason": reason, "success": success,
            "seed": result["seed"], "layout": result.get("layout"), "split": result.get("split"),
            "instruction": result.get("instruction"), "instruction_source": result.get("instruction_source"),
            "policy_sha256": result["policy_identity"], "binding": binding,
            "scorer": result.get("scorer"), "episode_score": result.get("episode_score")}
