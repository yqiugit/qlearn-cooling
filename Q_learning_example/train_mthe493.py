from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt

from env_mthe493 import DataCenterCoolingEnv493
from q_tabular import QLearnerTabular, Discretizer


def run(seed: int = 7, episodes: int = 1000, render_every: int = 0):
    env = DataCenterCoolingEnv493(
        n_clusters=4,
        granularity=0.1,
        sensor_noise_std=0.10,
        step_minutes=5.0,
        T_env_base=19.5,
        airflow_cooling_gain=1.2,
        energy_weight=3.5,
        max_airflow_total=0.45,
        cold_mult=2.0,
        hot_mult=0.4
    )
    disc = Discretizer(bins_t=8, t_min=15.0, t_max=35.0)
    agent = QLearnerTabular(n_actions=env.action_space.n, n_dims=env.n, disc=disc, seed=seed)

    ep_returns = []
    best_ret = -1e9
    best_Q = None

    for ep in range(1, episodes + 1):
        obs, info = env.reset(seed=seed + ep)
        done = False
        ret = 0.0
        steps = 0
        while not done:
            a, key = agent.act(obs)
            next_obs, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated
            agent.learn(key, a, r, next_obs, terminated)
            ret += r
            obs = next_obs
            steps += 1

            if render_every and (ep % render_every == 0):
                env.render()

        ep_returns.append(ret)
        if ret > best_ret:
            best_ret = ret
            best_Q = dict(agent.Q)

        if ep % 10 == 0 or ep == 1:
            print(f"Episode {ep:4d} | Return {ret:9.2f} | eps={agent.eps:.3f} | states={len(agent.Q)} | steps={steps}")

    os.makedirs('runs', exist_ok=True)
    # Plot learning curve
    plt.figure(figsize=(8,5))
    x = np.arange(len(ep_returns))
    window = max(1, len(x)//20)
    ma = np.convolve(ep_returns, np.ones(window)/window, mode='same')
    plt.plot(x, ep_returns, label='Return')
    plt.plot(x, ma, label=f'MA({window})')
    plt.xlabel('Episode'); plt.ylabel('Return'); plt.title('Q-Learning on DataCenterCoolingEnv493 (Patched)'); plt.legend()
    out_plot = os.path.join('runs', 'learning_curve.png')
    plt.savefig(out_plot, dpi=150, bbox_inches='tight')
    print(f"Saved plot to {out_plot}")

    # Save best Q
    np.save(os.path.join('runs', 'best_q.npy'), {'Q': best_Q}, allow_pickle=True)
    print('Saved best policy to runs/best_q.npy')

    # Greedy evaluation for KPIs
    print('Evaluating one day with greedy policy...')
    obs, info = env.reset(seed=seed + 10000)
    done = False
    temps = []
    while not done:
        key = disc.digitize(obs)
        q = agent.Q.get(key, np.zeros(env.action_space.n, dtype=np.float32))
        a = int(np.argmax(q))
        obs, r, terminated, truncated, info = env.step(a)
        temps.append(info['true_temp'])
        done = terminated or truncated

    temps = np.array(temps)
    rci = env.compute_rci(temps)
    cpk = env.compute_cpk(temps)
    print(f"RCI_HIGH={rci['RCI_HIGH']:.2f}%  RCI_LOW={rci['RCI_LOW']:.2f}%  Cpk={cpk:.3f}")

    with open(os.path.join('runs', 'kpis.txt'), 'w', encoding='utf-8') as f:
        f.write(f"RCI_HIGH={rci['RCI_HIGH']:.4f}%\nRCI_LOW={rci['RCI_LOW']:.4f}%\nCpk={cpk:.6f}\n")

    print('Saved KPI summary to runs/kpis.txt')

    return ep_returns, rci, cpk


if __name__ == '__main__':
    run()