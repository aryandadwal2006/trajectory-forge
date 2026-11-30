import hashlib
import json
import math

import pandas as pd
import ray
import torch


def _validate_record(record):
    steps = record.get("steps", [])
    if not steps:
        raise ValueError("A trajectory must contain at least one step")
    for step in steps:
        if not math.isfinite(float(step["reward"])):
            raise ValueError("Rewards must be finite numbers")


@ray.remote
def _ray_validate(record):
    _validate_record(record)


@ray.remote
def _filter_partition(records, min_reward, min_length, max_length):
    return [
        record
        for record in records
        if (min_reward is None or record["total_reward"] >= min_reward)
        and record["length"] >= min_length
        and (max_length is None or record["length"] <= max_length)
    ]


def _ensure_ray():
    if not ray.is_initialized():
        ray.init(num_cpus=2, include_dashboard=False, ignore_reinit_error=True, logging_level="ERROR")


def validate_trajectory(record):
    try:
        _ensure_ray()
        ray.get(_ray_validate.remote(record))
    except Exception:
        _validate_record(record)


def prepare_trajectory(record):
    rewards = torch.tensor([step["reward"] for step in record["steps"]], dtype=torch.float64)
    gamma = torch.tensor(record["gamma"], dtype=torch.float64)
    returns = torch.empty_like(rewards)
    running = torch.zeros((), dtype=torch.float64)
    for index in range(len(rewards) - 1, -1, -1):
        running = rewards[index] + gamma * running
        returns[index] = running
    payload = dict(record)
    payload["steps"] = [step if isinstance(step, dict) else step.model_dump() for step in record["steps"]]
    payload["returns"] = returns.tolist()
    payload["total_reward"] = float(rewards.sum().item())
    return payload


def fingerprint_trajectory(record):
    content = {"task": record["task"], "steps": record["steps"], "gamma": record["gamma"]}
    encoded = json.dumps(content, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


def curate_records(records, filters):
    if not records:
        return []
    partitions = [records[index::min(4, len(records))] for index in range(min(4, len(records)))]
    try:
        _ensure_ray()
        filtered = ray.get([
            _filter_partition.remote(
                partition,
                filters.min_reward,
                filters.min_length,
                filters.max_length,
            )
            for partition in partitions
        ])
        filtered = [record for partition in filtered for record in partition]
    except Exception:
        filtered = [
            record
            for record in records
            if (filters.min_reward is None or record["total_reward"] >= filters.min_reward)
            and record["length"] >= filters.min_length
            and (filters.max_length is None or record["length"] <= filters.max_length)
        ]
    if not filtered:
        return []
    frame = pd.DataFrame(filtered).drop_duplicates(subset=["fingerprint"])
    return frame.to_dict(orient="records")
