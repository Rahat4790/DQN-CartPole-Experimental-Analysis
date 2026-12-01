"""Evaluate all DQN experiment checkpoints using matched CartPole reset seeds.
Run from the project root: python evaluate_all_checkpoints.py
"""
from pathlib import Path
import csv
import re
import numpy as np
import torch
import gymnasium as gym
from dqn_network import DQN

ROOT = Path('results')
OUTPUT = ROOT / 'final_evaluation'
EPISODES = 200
RESET_SEED_BASE = 10000


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(ROOT.rglob('dqn_checkpoint.pth'))
    # Only complete experimental runs, not smoke tests or preliminary tests.
    logs = {p.parent: p.parent / 'training_log.csv' for p in paths}
    paths = [p for p in paths if logs[p.parent].exists() and
             sum(1 for _ in open(logs[p.parent], encoding='utf-8')) == 601]
    if not paths:
        raise RuntimeError('No checkpoints with 600-row training logs found in results/')
    all_returns, summaries = [], []
    for index, path in enumerate(paths, 1):
        relative = str(path.parent.relative_to(ROOT)).replace('\\', '/')
        print(f'[{index}/{len(paths)}] Evaluating {relative}', flush=True)
        # weights_only=False is needed for some historical checkpoints; use trusted files only.
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        hidden = int(checkpoint.get('hidden_units', 128))
        env = gym.make('CartPole-v1')
        try:
            obs, _ = env.reset(seed=RESET_SEED_BASE)
            model = DQN(len(obs), env.action_space.n, hidden_units=hidden)
            model.load_state_dict(checkpoint['policy_net_state_dict'])
            model.eval()
            scores = []
            for ep in range(EPISODES):
                obs, _ = env.reset(seed=RESET_SEED_BASE + ep)
                total = 0.0
                for _ in range(500):
                    state = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    with torch.inference_mode():
                        action = int(model(state).argmax(dim=1).item())
                    obs, reward, terminated, truncated, _ = env.step(action)
                    total += float(reward)
                    if terminated or truncated:
                        break
                scores.append(total)
                all_returns.append([relative, checkpoint.get('seed', ''), hidden, ep + 1,
                                    RESET_SEED_BASE + ep, total])
            summaries.append([relative, checkpoint.get('seed', ''), hidden, EPISODES,
                              float(np.mean(scores)), float(np.std(scores, ddof=1)),
                              float(np.min(scores)), float(np.max(scores)),
                              sum(score == 500 for score in scores)])
        finally:
            env.close()
    with (OUTPUT / 'evaluation_returns.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['configuration_path','training_seed','hidden_units','evaluation_episode',
                         'evaluation_reset_seed','episode_return'])
        writer.writerows(all_returns)
    with (OUTPUT / 'evaluation_summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['configuration_path','training_seed','hidden_units','evaluation_episodes',
                         'mean_return','sd_return','minimum_return','maximum_return','episodes_at_500'])
        writer.writerows(summaries)
    print(f'Finished {len(summaries)} checkpoints. Output: {OUTPUT.resolve()}')

if __name__ == '__main__':
    run()
