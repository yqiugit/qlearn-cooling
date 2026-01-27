import gymnasium as gym
import numpy as np
import dynamics.cooling_dynamics as tf
import reward.reward_function as rf
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.gridspec as gridspec
import math
from collections import deque

# https://gymnasium.farama.org/introduction/create_custom_env/

class DataCentreEnv(gym.Env):
    def __init__(self, num_clusters=1, num_gpus=100, dt=5, seed=None, window_len=10):
        """Intialize enviornment variables, action/observation spaces, workload"""

        # sim params
        self._current_step = 0
        self._MAX_steps = 1500
        self.num_clusters = num_clusters
        self.num_gpus = num_gpus
        self.dt = dt
        self.base_seed = seed if seed is not None else 0

        # POMDP sliding window length
        self.window_len = window_len

        # generate workload
        self.workload_arr = []
        for i in range(self.num_clusters):
            rng = np.random.default_rng(self.base_seed + i)
            self.workload_arr.append(
                tf.generate_workload_one_cluster(
                    rng,
                    total_time=self._MAX_steps * self.dt,
                    num_gpu=self.num_gpus,
                    dt=self.dt
                )
            )
        self.workload_arr = np.array(self.workload_arr)

        # Observation is now (num_clusters, window_len): sliding window of temps (noisy)
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=60.0,
            shape=(self.num_clusters, self.window_len),
            dtype=np.float32
        )

        # Action: one discrete action per cluster
        # 0: no change, 1: +0.1, 2: -0.1
        self.action_space = gym.spaces.MultiDiscrete([3] * self.num_clusters)
        self._action_to_change = {
            0: 0.0,
            1: +0.1,
            2: -0.1,
        }

        # Sliding window buffers (filled in reset)
        self._temp_hist = [deque(maxlen=self.window_len) for _ in range(self.num_clusters)]

        # rendering helpers
        self.cluster_size = 20
        self.grid_shape = (self.cluster_size,
                           self.cluster_size * self.num_clusters)

        self._grid = None
        self._fig = None
        self._ax = None
        self._im = None
        self._fan_bar = None
        self.target_temp = 24

    def _get_obs(self):
        """observes cluster temperatures with noise, using a sliding window.
        Returns shape: (num_clusters, window_len)
        """

        baseline_std = 0.4
        proportional_std = 0.01

        obs = np.zeros((self.num_clusters, self.window_len), dtype=np.float32)

        for i in range(self.num_clusters):
            hist = np.array(self._temp_hist[i], dtype=np.float32)  # length window_len

            total_std = baseline_std + (proportional_std * np.abs(hist))
            noise = np.random.normal(loc=0.0, scale=total_std, size=self.window_len).astype(np.float32)

            obs[i, :] = hist + noise

        return obs

    def reset(self, seed=None, options=None):
        """reset env to initial state"""

        super().reset(seed=seed)

        # initialize cluster temp (to start somewhere in desirable range) and fan speed
        self._agent_temp = np.random.uniform(22, 25, size=self.num_clusters)
        self._air_temp = self._agent_temp.copy()
        self._fan_speed = np.full(self.num_clusters, 0.5 / self.num_clusters)
        self._current_step = 0

        # reset rewards and fan_speed
        self._total_reward = np.zeros(self.num_clusters)
        self._total_fan_speed = np.zeros(self.num_clusters)

        # init sliding window history with initial temp repeated
        for i in range(self.num_clusters):
            self._temp_hist[i].clear()
            for _ in range(self.window_len):
                self._temp_hist[i].append(float(self._agent_temp[i]))

        # reset rendering grid
        self._grid = np.zeros(self.grid_shape)
        for i in range(self.num_clusters):
            x0 = i * self.cluster_size
            x1 = (i + 1) * self.cluster_size
            self._grid[:, x0:x1] = self._agent_temp[i]

        return self._get_obs(), {}

    def step(self, action):
        """take a step in env by applying desired action"""

        # Apply action per cluster (expects shape (num_clusters,))
        for i in range(self.num_clusters):
            fan_delta = self._action_to_change[int(action[i])]
            # clip at 2 since we want keep relationships of airspeeds when we go above 1
            # in the normalization below
            self._fan_speed[i] = np.clip(self._fan_speed[i] + fan_delta, 0.0, 2.0)

        # normalizing fan speed if total sum is greater than 1
        total_airflow = np.sum(self._fan_speed)
        if total_airflow > 1.0:
            self._fan_speed = self._fan_speed / total_airflow

        # Update dynamics per cluster
        for i in range(self.num_clusters):

            # sample power based on workload
            power = self.workload_arr[i][self._current_step]

            # Updated temperature dynamics
            next_air_temp, next_server_temp = tf.update_temperature_rc(
                T_air=self._air_temp[i],
                T_it=self._agent_temp[i],
                airflow_percent=self._fan_speed[i],
                Q_workload=power,
                dt=self.dt,
                num_gpu=self.num_gpus
            )

            # update true temps
            self._air_temp[i] = next_air_temp
            self._agent_temp[i] = next_server_temp

            # update temp history (true server temp)
            self._temp_hist[i].append(float(self._agent_temp[i]))

            # update rendering grid for each cluster
            x0 = i * self.cluster_size
            x1 = (i + 1) * self.cluster_size
            self._grid[:, x0:x1] = self._agent_temp[i]

        # reward and fan speed of cluster i
        for i in range(self.num_clusters):
            self._total_reward[i] = rf.temperature_reward(self._agent_temp[i], T_min=18, T_max=30)
            self._total_fan_speed[i] = self._fan_speed[i]

        reward = rf.return_total_reward(self._total_fan_speed, self._total_reward, weight_temp=0.7)

        # step end condition
        terminated = np.any((self._agent_temp > 42.0) | (self._agent_temp < 14.2))
        truncated = self._current_step >= self._MAX_steps - 1

        if terminated:
            reward = -5.0

        # increment step
        self._current_step += 1

        return self._get_obs(), reward, terminated, truncated, {}

    def render(self, total_reward_sum, episode=None):
        """Rendering a heatmap of the different clusters alongside the percent of airflows
        sent to each one respectfully
        """

        clusters_per_row = 2
        cs = self.cluster_size
        n_clusters = self.num_clusters

        n_rows = math.ceil(n_clusters / clusters_per_row)

        mosaic_h = n_rows * cs
        mosaic_w = clusters_per_row * cs

        mosaic = np.zeros((mosaic_h, mosaic_w))

        for i in range(n_clusters):
            r = i // clusters_per_row
            c = i % clusters_per_row

            src = self._grid[:, i * cs:(i + 1) * cs]
            mosaic[r * cs:(r + 1) * cs, c * cs:(c + 1) * cs] = src

        if not hasattr(self, "_fig") or self._fig is None:
            self._fig = plt.figure(figsize=(12, 6 + 2 * n_rows))

            gs = gridspec.GridSpec(
                1, 2,
                figure=self._fig,
                width_ratios=[4, 1]
            )

            # setting up the temperature bar
            self._ax_heat = self._fig.add_subplot(gs[0])
            self._im = self._ax_heat.imshow(
                mosaic,
                cmap="inferno",
                vmin=0,
                vmax=60,
                origin="upper",
                interpolation="none"
            )
            self._im.set_rasterized(True)

            self._ax_heat.set_xlim(0, mosaic_w)
            self._ax_heat.set_ylim(mosaic_h, 0)
            self._ax_heat.set_aspect("equal")
            self._ax_heat.margins(0)
            self._ax_heat.set_xticks([])
            self._ax_heat.set_yticks([])

            for spine in self._ax_heat.spines.values():
                spine.set_visible(False)

            # generating the grid for the clusters
            self._boundaries = []
            for i in range(n_clusters):
                r = i // clusters_per_row
                c = i % clusters_per_row

                rect = Rectangle(
                    (c * cs - 0.5, r * cs - 0.5),
                    cs,
                    cs,
                    fill=False,
                    edgecolor="white",
                    linewidth=1
                )
                self._ax_heat.add_patch(rect)
                self._boundaries.append(rect)

            # Temperature bar
            self._cbar = self._fig.colorbar(self._im, ax=self._ax_heat)
            self._cbar.set_label("Temperature (°C)")

            self._ax_fan = self._fig.add_subplot(gs[1])
            y = np.arange(n_clusters)
            self._fan_bars = self._ax_fan.barh(y, self._fan_speed)

            self._ax_fan.set_xlim(0, 1)
            self._ax_fan.set_yticks(y)
            self._ax_fan.set_yticklabels([f"Cluster {i}" for i in y])
            self._ax_fan.set_xlabel("Percent of Airflow")

            self._ax_fan.xaxis.grid(True, linestyle='--', color='gray', alpha=0.5)

            for spine in self._ax_fan.spines.values():
                spine.set_visible(True)

            self._cluster_texts = []

        self._im.set_data(mosaic)

        # updating the fan speed bar
        for i, bar in enumerate(self._fan_bars):
            bar.set_width(self._fan_speed[i])

        # removing old cluster text
        for t in self._cluster_texts:
            t.remove()
        self._cluster_texts.clear()

        for i in range(n_clusters):
            r = i // clusters_per_row
            c = i % clusters_per_row

            # Checking if current levels are hot, cold or ok
            delta = self._agent_temp[i] - self.target_temp
            status = "OK" if abs(delta) < 1 else "HOT" if delta > 0 else "COLD"

            x = c * cs + cs / 2
            y = r * cs + cs / 2

            # data that is displayed for the cluster
            txt = self._ax_heat.text(
                x, y,
                f"Cluster {i}\nT={self._agent_temp[i]:.2f}\nPercent of Airflow={self._fan_speed[i]:.2f}\n{status}",
                ha="center",
                va="center",
                fontsize=10,
                color="white",
                bbox=dict(facecolor="black", alpha=0.5, pad=2)
            )
            # updating cluster text
            self._cluster_texts.append(txt)

        # if we are plotting during training show episode number
        if episode is not None:
            title = f"Episode {episode} | Step {self._current_step} | Total Reward = {total_reward_sum:.2f}"
        else:
            title = f"Step {self._current_step} | Total Reward = {total_reward_sum:.2f}"

        # main title for the animation
        self._fig.suptitle(
            title,
            fontsize=16,
            fontweight="bold"
        )

        plt.pause(0.01)
