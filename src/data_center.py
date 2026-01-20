import gymnasium as gym
import numpy as np
import dynamics.cooling_dynamics as tf
import reward.reward_function as rf
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# https://gymnasium.farama.org/introduction/create_custom_env/

class DataCentreEnv(gym.Env):
    def __init__(self, num_clusters = 1):
        """Intialize enviornment variables, action/observation spaces, and workload"""
        
        #sim params
        self._current_step = 0
        self._MAX_steps = 1500

        #generate workload
        self.num_clusters = num_clusters
        self.workload_arr = np.array(
                                        [tf.generate_workload_one_cluster() for _ in range(self.num_clusters)]
                                    )

        #temperature for observation space
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=60.0,
            shape=(self.num_clusters,),
            dtype=np.float32
        )

        #fan speed for action space
        self.action_space = gym.spaces.Discrete(3)
        self._action_to_change = {
            0: 0,
            1: +0.05,
            2: -0.05,
        }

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
        #TODO ADD NOISE

        #returns current temperature observation
        return self._agent_temp.astype(np.float32)


    def reset(self, seed=None, options=None):
        """reset env to initial state"""

        super().reset(seed=seed)

        self.workload_arr = np.array(
                                        [tf.generate_workload_one_cluster() for _ in range(self.num_clusters)]
                                    )

        #initialize cluster temp (to start somewhere in desriable range) and fan speed
        self._agent_temp = np.random.uniform(18, 30, size=self.num_clusters)
        self._fan_speed = np.zeros(self.num_clusters)
        self._current_step = 0

        #reset rewards and fan_speed 
        self._total_reward = np.zeros(self.num_clusters)
        self._total_fan_speed = np.zeros(self.num_clusters)

        observation = self._agent_temp.astype(np.float32) #np.array([self._agent_temp], dtype=np.float32)

        self._grid = np.zeros(self.grid_shape)
        for i in range(self.num_clusters):
            x0 = i * self.cluster_size
            x1 = (i+1) * self.cluster_size
            self._grid[:, x0:x1] = self._agent_temp[i]
        return observation, {}


    def step(self, action):
        """take a step in env by applying desired action"""

        #update temp based on dynamics
        #changed dt 500 -> 5 and V=100 -> 1000 to get resonable results
        for i in range(self.num_clusters):
            #get action and apply to fan speed 
            fan_delta = self._action_to_change[action[i]]
            self._fan_speed[i] = np.clip(self._fan_speed[i] + fan_delta , 0.0, 1.0)

            #sample power based on workload
            power = self.workload_arr[i][self._current_step]
            next_temp = tf.update_temperature(
                self._agent_temp[i],
                self._fan_speed[i],
                mass_flow_max = 0.6,
                T_supply = 18,
                Q_workload = power,
                dt = 5,
                rho = 1.2,
                c_p = 1005,
                V = 1000
            )

            #update temp
            self._agent_temp[i] = next_temp

            # update rendering grid for each cluster
            x0 = i * self.cluster_size
            x1 = (i + 1) * self.cluster_size
            self._grid[:, x0:x1] = self._agent_temp[i]

        #update observation
        observation = self._get_obs()

        #replace with terminal condition
        #terminated = self._agent_temp > 55.0
        terminated = False 

        #step end condition
        truncated = self._current_step >= self._MAX_steps - 1

        #reward and fan speed of cluster i
        for i in range(self.num_clusters):
            self._total_reward[i]= rf.temperature_reward(self._agent_temp[i])
            self._total_fan_speed[i] = self._fan_speed[i]

        #computer reward of state-action pair
        reward = rf.return_total_reward(self._total_fan_speed, self._total_reward)

        #increment step
        self._current_step += 1

        return observation, reward, terminated, truncated, {}
    
    def render(self, total_reward_sum):

        # Initialize figure and axes first time
        # Initialize figure and axes first time
        if not hasattr(self, "_fig") or self._fig is None:
            import matplotlib.gridspec as gridspec

            self._fig = plt.figure(figsize=(10, 6), constrained_layout=True)
            gs = gridspec.GridSpec(1, 2, figure = self._fig, width_ratios=[4, 1], wspace=0.3)

            # Heatmap axis
            self._ax_heat = self._fig.add_subplot(gs[0])
            self._im = self._ax_heat.imshow(
                self._grid,
                cmap="inferno",
                vmin=0,
                vmax=60,
                origin="upper",
                extent=[0, self._grid.shape[1], 0, self._grid.shape[0]]
            )
            self._ax_heat.set_xticks([])
            self._ax_heat.set_yticks([])

            # Draw cluster boundaries
            self._boundaries = []
            for i in range(self.num_clusters):
                rect = Rectangle(
                    (i * self.cluster_size, 0),
                    self.cluster_size,
                    self.cluster_size,
                    fill=False,
                    edgecolor="white",
                    linewidth=2
                )
                self._ax_heat.add_patch(rect)
                self._boundaries.append(rect)

            # Colorbar
            self._cbar = plt.colorbar(self._im, ax=self._ax_heat)
            self._cbar.set_label("Temperature (°C)")

            # Fan bar axis
            self._ax_fan = self._fig.add_subplot(gs[1])
            y = np.arange(self.num_clusters)
            self._fan_bars = self._ax_fan.barh(y, self._fan_speed, color="skyblue")
            self._ax_fan.set_ylim(-0.5, self.num_clusters - 0.5)
            self._ax_fan.set_yticks(y)
            self._ax_fan.set_yticklabels([f"Cluster {i}" for i in range(self.num_clusters)])
            self._ax_fan.set_xlabel("Fan Speed")
            self._ax_fan.set_xlim(0, 1)

        # Update heatmap data
        self._im.set_data(self._grid)

        # Update fan bars
        for i, bar in enumerate(self._fan_bars):
            bar.set_width(self._fan_speed[i])

        # Update cluster info text inside heatmap
        # First remove old texts
        if hasattr(self, "_cluster_texts"):
            for txt in self._cluster_texts:
                txt.remove()

        self._cluster_texts = []
        for i in range(self.num_clusters):
            delta = self._agent_temp[i] - self.target_temp
            status = "OK" if abs(delta) < 1 else "HOT" if delta > 0 else "COLD"

            # Place text in the center of each cluster
            x_center = i * self.cluster_size + self.cluster_size / 2
            y_center = self._grid.shape[0] / 2

            txt = self._ax_heat.text(
                x_center, y_center,
                f"Cluster {i} |\n T={self._agent_temp[i]:.2f}\nFan={self._fan_speed[i]:.2f}\n{status}",
                ha="center",
                va="center",
                fontsize=10,
                color="white",
                bbox=dict(facecolor='black', alpha=0.5, pad=2)
            )
            self._cluster_texts.append(txt)

        # Update figure title
        self._fig.suptitle(
            f"Step {self._current_step} | Total Reward = {total_reward_sum:.2f}",
            fontsize=16,
        )

        plt.pause(0.01)
