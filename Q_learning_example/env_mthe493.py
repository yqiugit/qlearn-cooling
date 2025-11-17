from __future__ import annotations
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces


def _simplex_actions(n_clusters: int, granularity: float = 0.2):
    Q = int(round(1.0 / granularity))
    actions = []

    def rec(prefix, remaining_clusters, remaining_quanta):
        if remaining_clusters == 1:
            for x in range(remaining_quanta + 1):
                actions.append(prefix + [x / Q])
            return
        for x in range(remaining_quanta + 1):
            rec(prefix + [x / Q], remaining_clusters - 1, remaining_quanta - x)

    for total_q in range(Q + 1):
        rec([], n_clusters, total_q)

    import numpy as _np
    uniq = _np.unique(_np.array(actions, dtype=_np.float32), axis=0)
    return uniq


class DataCenterCoolingEnv493(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        n_clusters: int = 4,
        step_minutes: float = 5.0,
        horizon_steps: int = 288,
        sensor_noise_std: float = 0.15,
        granularity: float = 0.2,
        t_lower: float = 18.0,
        t_upper: float = 30.0,
        t_target: float = 24.0,
        T_env_base: float = 18.5,      # raised (was 15.0) to reduce intrinsic cold bias
        tau_base_hours: float = 2.0,
        airflow_cooling_gain: float = 1.6,  # reduced (was 3.0) to weaken cooling per airflow
        workload_heat_gain: float = 0.35,
        outside_temp_profile: str = "sinusoid",
        outside_amp: float = 8.0,
        outside_base: float = 22.0,
        workload_profile: str = "sinusoid",
        workload_min: float = 0.3,
        workload_max: float = 1.0,
        # NEW knobs for energy/airflow and asymmetry:
        energy_weight: float = 3.5,    # higher cost for airflow
        max_airflow_total: float = 0.6,# cap total airflow per step (<= 1.0)
        cold_mult: float = 2.0,        # scale penalty when T < t_lower
        hot_mult: float = 0.4,         # scale penalty when T > t_upper
        seed: int | None = None,
    ):
        super().__init__()
        self.n = int(n_clusters)
        self.dt_hours = step_minutes / 60.0
        self.horizon_steps = int(horizon_steps)
        self.sensor_noise_std = float(sensor_noise_std)

        self.t_lower = float(t_lower)
        self.t_upper = float(t_upper)
        self.t_target = float(t_target)

        self.T_env_base = float(T_env_base)
        self.tau_base_hours = float(tau_base_hours)
        self.airflow_cooling_gain = float(airflow_cooling_gain)
        self.workload_heat_gain = float(workload_heat_gain)

        self.outside_temp_profile = outside_temp_profile
        self.outside_amp = float(outside_amp)
        self.outside_base = float(outside_base)

        self.workload_profile = workload_profile
        self.workload_min = float(workload_min)
        self.workload_max = float(workload_max)

        self.energy_weight = float(energy_weight)
        self.max_airflow_total = float(max_airflow_total)
        self.cold_mult = float(cold_mult)
        self.hot_mult = float(hot_mult)

        self.rng = np.random.default_rng(seed)

        self.actions = _simplex_actions(self.n, granularity)
        self.action_space = spaces.Discrete(len(self.actions))

        low = np.array([0.0] * self.n, dtype=np.float32)
        high = np.array([60.0] * self.n, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self._t = 0
        self._x = None
        self._outside_t = None
        self._last_u = None

    def _outside_temp(self, step: int) -> float:
        if self.outside_temp_profile == "sinusoid":
            phase = 2 * math.pi * (step % self.horizon_steps) / self.horizon_steps
            return self.outside_base + self.outside_amp * math.sin(phase - math.pi / 2)
        return self.outside_base

    def _workload_lambda(self, step: int) -> np.ndarray:
        phase = 2 * math.pi * (step % self.horizon_steps) / self.horizon_steps
        vals = np.array([0.5 * (1 + math.sin(phase + k * 2 * math.pi / self.n)) for k in range(self.n)])
        vals = self.workload_min + (self.workload_max - self.workload_min) * vals
        return vals

    def _expected_workload(self, step: int) -> np.ndarray:
        lam = self._workload_lambda(step)
        return lam * self.dt_hours

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.rng = np.random.default_rng(seed if seed is not None else None)
        self._t = 0
        self._x = self.rng.normal(self.t_target, 0.5, size=self.n).astype(np.float32)
        self._outside_t = self._outside_temp(self._t)
        self._last_u = np.zeros(self.n, dtype=np.float32)
        obs = self._observe(self._x)
        info = {"outside_temp": self._outside_t, "true_temp": self._x.copy(), "u": self._last_u.copy()}
        return obs, info

    def _observe(self, x: np.ndarray) -> np.ndarray:
        noise = self.rng.normal(0.0, self.sensor_noise_std, size=self.n)
        y = (x + noise).astype(np.float32)
        y = np.clip(y, self.observation_space.low, self.observation_space.high)
        return y

    def _temperature_reward(self, T: float) -> float:
        if self.t_lower <= T <= self.t_upper:
            return 2.0*(-(1.0 / 36.0)) * (T - 18.0) * (T - 30.0)
        elif T < self.t_lower:
            return self.cold_mult * (math.exp(T - 18.0) - 1.0)
        else:
            return self.hot_mult * (math.exp(-(T - 30.0)) - 1.0)

    def _step_dynamics(self, x: np.ndarray, u: np.ndarray, step: int) -> np.ndarray:
        outside = self._outside_temp(step)
        T_env = min(self.T_env_base, outside - 2.0)
        wl = self._expected_workload(step)
        tau_eff = self.tau_base_hours / (1.0 + self.airflow_cooling_gain * u)
        decay = np.exp(-self.dt_hours / np.maximum(1e-6, tau_eff))
        x_new = T_env + (x - T_env) * decay
        x_new = x_new + self.workload_heat_gain * wl
        return x_new.astype(np.float32)

    def step(self, action: int):
        u_raw = self.actions[int(action)].astype(np.float32)
        # Cap the total airflow budget per step
        u = u_raw * self.max_airflow_total

        x_next = self._step_dynamics(self._x, u, self._t)
        tr = np.array([self._temperature_reward(float(T)) for T in x_next], dtype=np.float32)
        
        # ADDED THESE IN
        center_weight = 0.08
        center_penalty = center_weight * float(np.mean((x_next - self.t_target)**2))
        reward = -self.energy_weight * float(np.sum(u)) + float(np.sum(tr))

        self._x = x_next
        self._last_u = u
        self._t += 1
        terminated = self._t >= self.horizon_steps
        truncated = False

        self._outside_t = self._outside_temp(self._t)
        obs = self._observe(self._x)
        info = {
            "true_temp": self._x.copy(),
            "u": u.copy(),
            "outside_temp": float(self._outside_t),
            "temp_reward_per_cluster": tr,
            "energy_penalty": -self.energy_weight * float(np.sum(u)),
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        print(f"t={self._t}, T={np.round(self._x,2)}, u={np.round(self._last_u,2)}")

    def compute_rci(self, temps: np.ndarray, tmin_rec: float = 18.0, tmax_rec: float = 30.0,
                    tmin_all: float = 15.0, tmax_all: float = 32.0):
        T = temps.reshape(-1)
        over = T[T > tmax_rec] - tmax_rec
        under = tmin_rec - T[T < tmin_rec]
        n = float(temps.size)
        max_over = n * (tmax_all - tmax_rec)
        max_under = n * (tmin_rec - tmin_all)
        rci_high = (1.0 - (np.sum(over) / max_over)) * 100.0 if max_over > 0 else 100.0
        rci_low = (1.0 - (np.sum(under) / max_under)) * 100.0 if max_under > 0 else 100.0
        rci_high = float(max(0.0, min(100.0, rci_high)))
        rci_low = float(max(0.0, min(100.0, rci_low)))
        return {"RCI_HIGH": rci_high, "RCI_LOW": rci_low}

    def compute_cpk(self, temps: np.ndarray, lsl: float = 18.0, usl: float = 30.0) -> float:
        data = temps.reshape(-1)
        mu = float(np.mean(data))
        sigma = float(np.std(data, ddof=1)) if data.size > 1 else 0.0
        if sigma <= 0.0:
            return float("inf") if lsl < mu < usl else 0.0
        cpk = min((usl - mu) / (3.0 * sigma), (mu - lsl) / (3.0 * sigma))
        return float(cpk)
