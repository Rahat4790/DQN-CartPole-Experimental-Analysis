"""Robustness tests for the trained DQN CartPole-v1 baseline checkpoints.

Run in the same directory as dqn_network.py and results/:
    python test_dqn_robustness.py --episodes 200

No gradient calculations, training, or checkpoint modifications are performed.
Uses greedy action selection (epsilon = 0) throughout.

Scenarios (matched reset seeds across all conditions):
  standard:         Unmodified CartPole-v1 initial state.
  angle_5deg:       Start the pole at +5 or -5 degrees (alternating episodes).
  angle_10deg:      Start the pole at +10 or -10 degrees.
  cart_dv_0.5:      At environment step 100, add +/-0.5 m/s to cart velocity.
  cart_dv_1.0:      At environment step 100, add +/-1.0 m/s to cart velocity.
  pole_dw_0.5:      At environment step 100, add +/-0.5 rad/s to pole angular velocity.

The velocity changes approximate instantaneous disturbances by directly modifying
CartPole's simulation state. They are NOT an implementation of a physical external
force with a specified duration or force magnitude.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from dqn_network import DQN


@dataclass(frozen=True)
class Scenario:
    name: str
    label: str
    kind: str
    magnitude: float = 0.0


SCENARIOS = (
    Scenario("standard", "Standard reset", "none"),
    Scenario("angle_5deg", "Start at +/-5 deg", "initial_angle", math.radians(5.0)),
    Scenario("angle_10deg", "Start at +/-10 deg", "initial_angle", math.radians(10.0)),
    Scenario("cart_dv_0.5", "Cart velocity +/-0.5 m/s", "cart_velocity", 0.5),
    Scenario("cart_dv_1.0", "Cart velocity +/-1.0 m/s", "cart_velocity", 1.0),
    Scenario("pole_dw_0.5", "Pole rate +/-0.5 rad/s", "pole_rate", 0.5),
)

# These are the same three baseline models used in the original seed analysis.
BASELINE_CHECKPOINTS = (
    Path("results/baseline/seed_42/dqn_checkpoint.pth"),
    Path("results/sensitivity/seeds/seed_123/dqn_checkpoint.pth"),
    Path("results/sensitivity/seeds/seed_2024/dqn_checkpoint.pth"),
)


def sample_standard_deviation(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def write_csv(path: Path, fields: list[str], records: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def load_policy(checkpoint_path: Path) -> tuple[DQN, int]:
    # Load ONLY your own trusted project checkpoints.
    data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    weights = data["policy_net_state_dict"]
    hidden = int(data.get("hidden_units", weights["layer1.weight"].shape[0]))
    model = DQN(n_observations=4, n_actions=2, hidden_units=hidden)
    model.load_state_dict(weights)
    model.eval()
    return model, int(data.get("seed", -1))


def change_simulation_state(env, index: int, new_value: float) -> np.ndarray:
    """Update CartPole's underlying state and return the observation seen by DQN."""
    raw_env = env.unwrapped
    if raw_env.state is None:
        raise RuntimeError("CartPole state is unavailable; call env.reset first.")
    state = np.asarray(raw_env.state, dtype=np.float64).copy()
    state[index] = new_value
    raw_env.state = state
    return state.astype(np.float32)


def add_to_simulation_state(env, index: int, difference: float) -> np.ndarray:
    raw_env = env.unwrapped
    state = np.asarray(raw_env.state, dtype=np.float64)
    return change_simulation_state(env, index, float(state[index] + difference))


def play_episode(env, model: DQN, scenario: Scenario, eval_seed: int, episode_index: int):
    obs, _ = env.reset(seed=eval_seed)
    sign = +1.0 if episode_index % 2 == 0 else -1.0
    change_applied = False

    if scenario.kind == "initial_angle":
        # State indices: [cart position, cart velocity, pole angle, pole angular velocity].
        obs = change_simulation_state(env, 2, sign * scenario.magnitude)
        change_applied = True

    total_return = 0.0
    terminated = False
    truncated = False

    for step in range(500):
        # Step 100 is immediately before selecting action 101.
        if step == 100:
            if scenario.kind == "cart_velocity":
                obs = add_to_simulation_state(env, 1, sign * scenario.magnitude)
                change_applied = True
            elif scenario.kind == "pole_rate":
                obs = add_to_simulation_state(env, 3, sign * scenario.magnitude)
                change_applied = True

        with torch.inference_mode():
            tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            action = int(model(tensor).argmax(dim=1).item())

        obs, reward, terminated, truncated, _ = env.step(action)
        total_return += float(reward)
        if terminated or truncated:
            break

    return total_return, terminated, truncated, change_applied


def make_chart(checkpoint_summaries: list[dict], out_path: Path) -> None:
    names = [scenario.name for scenario in SCENARIOS]
    values = []
    deviations = []
    for name in names:
        group = [row["mean_return"] for row in checkpoint_summaries if row["scenario"] == name]
        values.append(float(np.mean(group)))
        deviations.append(sample_standard_deviation(group))

    x = np.arange(len(SCENARIOS))
    fig, ax = plt.subplots(figsize=(12.5, 6.0), dpi=160)
    ax.bar(x, values, color="0.79", edgecolor="black", width=0.66, linewidth=0.8, zorder=2)
    ax.errorbar(x, values, yerr=deviations, fmt="none", ecolor="black", capsize=4,
                elinewidth=1.25, zorder=3)

    symbols = ["o", "s", "^"]
    seed_values = sorted({r["training_seed"] for r in checkpoint_summaries})
    for seed_index, seed in enumerate(seed_values):
        for i, name in enumerate(names):
            match = [r["mean_return"] for r in checkpoint_summaries
                     if r["scenario"] == name and r["training_seed"] == seed]
            if match:
                ax.scatter(i + (seed_index-1) * 0.115, match[0],
                           color="black", marker=symbols[seed_index % 3],
                           facecolors="white" if seed_index == 1 else "black",
                           s=46, zorder=4,
                           label=f"Seed {seed}" if i == 0 else None)

    ax.set_xticks(x, [scenario.label for scenario in SCENARIOS], rotation=17, ha="right")
    ax.set_xlabel("Evaluation condition (no exploration, epsilon = 0)")
    ax.set_ylabel("Mean episode return / steps")
    ax.set_title("DQN CartPole-v1: robustness of three baseline checkpoints")
    ax.axhline(500, color="0.2", linestyle="--", linewidth=1, label="500-step horizon")
    ax.set_ylim(0, 540)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.7, color="0.75")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate DQN robustness without training.")
    parser.add_argument("--episodes", type=int, default=200,
                        help="Evaluation episodes per scenario per checkpoint (default 200).")
    parser.add_argument("--seed-base", type=int, default=10000,
                        help="Gymnasium reset seeds begin here (default 10000).")
    parser.add_argument("--output", type=Path, default=Path("results/robustness_evaluation"),
                        help="Where to save CSV files and the figure.")
    args = parser.parse_args()
    if args.episodes < 2:
        parser.error("Please choose at least two episodes per scenario.")

    missing = [str(path) for path in BASELINE_CHECKPOINTS if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing baseline checkpoints. Run this script from the project root.\n"
            + "\n".join(missing)
        )

    args.output.mkdir(parents=True, exist_ok=True)
    episode_rows = []
    per_checkpoint_rows = []

    for ckpt_index, checkpoint in enumerate(BASELINE_CHECKPOINTS, start=1):
        model, training_seed = load_policy(checkpoint)
        print(f"[{ckpt_index}/3] Loaded training seed {training_seed}: {checkpoint}", flush=True)
        env = gym.make("CartPole-v1")
        try:
            for scenario in SCENARIOS:
                scores = []
                successes = 0
                disturbances_applied = 0
                for episode in range(args.episodes):
                    eval_seed = args.seed_base + episode
                    episode_return, terminated, truncated, applied = play_episode(
                        env, model, scenario, eval_seed, episode
                    )
                    scores.append(episode_return)
                    successes += int(episode_return >= 500)
                    disturbances_applied += int(applied)
                    episode_rows.append({
                        "scenario": scenario.name,
                        "checkpoint": str(checkpoint).replace("\\", "/"),
                        "training_seed": training_seed,
                        "evaluation_episode": episode + 1,
                        "evaluation_reset_seed": eval_seed,
                        "episode_return": int(episode_return),
                        "reached_500": int(episode_return >= 500),
                        "terminated": int(terminated),
                        "truncated": int(truncated),
                        "disturbance_applied": int(applied),
                        "direction": "+" if episode % 2 == 0 else "-",
                    })

                per_checkpoint_rows.append({
                    "scenario": scenario.name,
                    "training_seed": training_seed,
                    "checkpoint": str(checkpoint).replace("\\", "/"),
                    "n_episodes": args.episodes,
                    "mean_return": round(float(np.mean(scores)), 4),
                    "sd_return": round(sample_standard_deviation(scores), 4),
                    "min_return": int(np.min(scores)),
                    "max_return": int(np.max(scores)),
                    "success_rate_pct": round(100.0 * successes / args.episodes, 2),
                    "disturbance_applied_count": disturbances_applied,
                })
                print(f"  {scenario.name:16s} mean={np.mean(scores):7.2f}  "
                      f"500-step={100.0 * successes/args.episodes:5.1f}% "
                      f"disturbance_applied={disturbances_applied}/{args.episodes}",
                      flush=True)
        finally:
            env.close()

    aggregate_rows = []
    for scenario in SCENARIOS:
        group = [r for r in per_checkpoint_rows if r["scenario"] == scenario.name]
        seed_means = [float(r["mean_return"]) for r in group]
        success_rates = [float(r["success_rate_pct"]) for r in group]
        aggregate_rows.append({
            "scenario": scenario.name,
            "description": scenario.label,
            "training_seeds": len(seed_means),
            "episodes_per_seed": args.episodes,
            "mean_of_seed_means": round(float(np.mean(seed_means)), 4),
            "sd_across_seed_means": round(sample_standard_deviation(seed_means), 4),
            "mean_success_rate_pct": round(float(np.mean(success_rates)), 2),
        })

    write_csv(args.output / "robustness_episode_returns.csv", list(episode_rows[0]), episode_rows)
    write_csv(args.output / "robustness_per_checkpoint.csv", list(per_checkpoint_rows[0]), per_checkpoint_rows)
    write_csv(args.output / "robustness_summary.csv", list(aggregate_rows[0]), aggregate_rows)
    figure_path = args.output / "robustness_comparison.png"
    make_chart(per_checkpoint_rows, figure_path)
    print(f"\nFinished. Reports and figure saved under: {args.output.resolve()}")
    print("Note: These tests change initial states or inject velocity jumps; they do not retrain DQN.")


if __name__ == "__main__":
    main()
