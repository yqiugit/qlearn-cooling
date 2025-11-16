MTHE 493 — Data Center Cooling with Q-Learning (Gymnasium)

This code matches the proposal: POMDP with noisy temperature observations,
airflow allocation under sum ≤ 1, Newton-style cooling dynamics, non-homogeneous
Poisson workload, and reward r_t = -sum(u_t) + sum_i TR_i(T_{t+1,i}).

Files
-----
- env_mthe493.py      : DataCenterCoolingEnv493 (Gymnasium Env)
- q_tabular.py        : Tabular Q-learning + discretizer
- train_mthe493.py    : Training loop + KPI evaluation (RCI, Cpk)

Run
---
pip install gymnasium numpy matplotlib
python train_mthe493.py
