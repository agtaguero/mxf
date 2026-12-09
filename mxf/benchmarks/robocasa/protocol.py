"""Compare the official sequential reset stream and registered task horizons."""

from collections import defaultdict

from mxf.protocol import check_policy_stream, rates
from mxf.records import write_json
from mxf.runtime.runner import read, run
from .run import compare_case


def evaluate_group(group, work, args, *, carry=None):
    options = ["--folder", work, "--task", group["task"], "--seed", group["seed"],
               "--split", group["split"], "--episodes", group["episodes"]]
    sampled = (work / "sampling-after.json").is_file()
    if carry is not None:
        if sampled:
            if read(work, "stream-in.json") != carry:
                raise ValueError("Saved native kitchens belong to a different preceding RNG stream")
        else:
            write_json(work / "stream-in.json", carry)
        options.append("--previous")
    if not sampled:
        run("robocasa", "mxf.benchmarks.robocasa.sequence", "mujoco", *options)
    run("robocasa", "mxf.benchmarks.robocasa.sequence", "motrixsim", *options)
    result = {"native": [], "motrixsim": []}
    previous = {k: carry[k] if carry is not None else None for k in result}
    for slot in range(group["episodes"]):
        episode = work / f"episode-{slot:03}"
        case = compare_case(episode, scored=True)["case"]
        if case["prompt_mode"] != "policy" or any(case[k] != group[k] for k in ("task", "split", "seed", "horizon")):
            raise ValueError("Kitchen reset or horizon differs from the protocol group")
        for engine in result:
            row = read(episode / engine)
            backend = "mujoco" if engine == "native" else "motrixsim"
            if (row["horizon_source"] != "official_dataset_registry" or row["rgb_renderer"] != backend
                    or row["backend"] != backend or row["forwards"] != (row["steps"] + 4) // 5
                    or engine == "motrixsim" and (row["scored_actions"] != row["steps"]
                                                  or row["scorer"] != "RoboCasa.Kitchen._post_action+Gym._check_success")):
                raise ValueError("Kitchen rollout differs from the official scoring or policy cadence")
            previous[engine] = check_policy_stream(row, previous[engine], row["steps"], group["horizon"], row["forwards"])
            result[engine].append({"slot": slot, **case, **{k: row[k] for k in
                ("success", "steps", "end_reason", "policy_stream")}})
    return {**result, "carry": {**previous, "environment": read(work, "sampling-after.json")}}


def summarize(manifest, folder):
    groups = defaultdict(lambda: {"native": [], "motrixsim": []})
    for group in manifest["groups"]:
        result = read(folder / group["key"], "group.json")
        for engine in ("native", "motrixsim"):
            groups[group["task_set"] or "other"][engine].extend(result[engine])
    return {"task_sets": {name: {k: rates(v) for k, v in rows.items()} for name, rows in groups.items()}}
