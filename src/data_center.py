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
        self.workload_arr = tf.generate_workload_one_cluster()

        #temperature for observation space
        self.observation_space = gym.spaces.Box(
            low = 0.0,
            high = 60.0,
            shape = (1,),
            dtype = np.float32
        )

        #fan speed for action space
        self.action_space = gym.spaces.Discrete(3)
        self._action_to_change = {
            0: 0,
            1: +0.05,
            2: -0.05,
        }

        self.cluster_size = 10
        self.num_clusters = num_clusters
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
        return np.array([self._agent_temp], dtype=np.float32)


    def reset(self, seed=None, options=None):
        """reset env to initial state"""

        super().reset(seed=seed)

        self.workload_arr = tf.generate_workload_one_cluster()

        #initialize cluster temp (to start somewhere in desriable range) and fan speed
        self._agent_temp = np.random.uniform(18, 30)
        self._fan_speed = 0
        self._current_step = 0

        #reset rewards and fan_speed 
        #TODO extend to multiple clusters
        self._total_reward = [0]
        self._total_fan_speed = [0]

        observation = np.array([self._agent_temp], dtype=np.float32)

        self._grid = np.full(self.grid_shape, self._agent_temp)
        return observation, {}


    def step(self, action):
        """take a step in env by applying desired action"""
        
        #get action and apply to fan speed 
        fan_delta = self._action_to_change[action]
        self._fan_speed = np.clip(self._fan_speed + fan_delta , 0.0, 1.0)

        #sample power based on workload
        power = self.workload_arr[self._current_step]

        #update temp based on dynamics
        #changed dt 500 -> 5 and V=100 -> 1000 to get resonable results
        next_temp = tf.update_temperature(
            self._agent_temp,
            self._fan_speed,
            mass_flow_max = 0.6,
            T_supply = 18,
            Q_workload = power,
            dt = 5,
            rho = 1.2,
            c_p = 1005,
            V = 1000
)

        #update temp
        self._agent_temp = next_temp

        # update rendering grid
        self._grid[:] = self._agent_temp

        #update observation
        observation = self._get_obs()

        #replace with terminal condition
        #terminated = self._agent_temp > 55.0
        terminated = False 

        #step end condition
        truncated = self._current_step >= self._MAX_steps

        # TODO: EXPAND TO MORE CLUSTERS
        #reward and fan speed of cluster 1
        cl1_reward = rf.temperature_reward(self._agent_temp)
        self._total_reward[0]= cl1_reward
        self._total_fan_speed[0] = self._fan_speed

        #computer reward of state-action pair
        reward = rf.return_total_reward(self._total_fan_speed, self._total_reward)

        #increment step
        self._current_step += 1

        return observation, reward, terminated, truncated, {}
    
    def render(self, total_reward_prev):

        # Initialize figure and axes first time
        if not hasattr(self, "_fig") or self._fig is None:
            self._fig, (self._ax_heat, self._ax_fan) = plt.subplots(
                2, 1, figsize=(6, 6),
                gridspec_kw={'height_ratios':[4,1]}
            )

            # Heatmap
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

            # Cluster boundary rectangle
            self._boundary = Rectangle(
                (0, 0),
                self.cluster_size,
                self.cluster_size,
                fill=False,
                edgecolor="white",
                linewidth=2
            )
            self._ax_heat.add_patch(self._boundary)

            # Colorbar
            self._cbar = plt.colorbar(self._im, ax=self._ax_heat)
            self._cbar.set_label("Temperature (°C)")

            # Fan bar init
            self._fan_bar = self._ax_fan.barh(
                0, 0, color="deepskyblue", height=0.5
            )[0]
            self._ax_fan.set_xlim(0, 1)
            self._ax_fan.set_ylim(-0.5, 0.5)
            self._ax_fan.set_yticks([])
            self._ax_fan.set_xlabel("Fan Speed")

        # Update heatmap
        self._im.set_data(self._grid)

        # Update fan bar
        self._fan_bar.set_width(self._fan_speed)

        # Update title with temperature, fan speed, and status
        delta = self._agent_temp - self.target_temp
        if abs(delta) < 1.0:
            status = "OK"
        elif delta > 0:
            status = "HOT"
        else:
            status = "COLD"

        temp_total_reward = total_reward_prev + self._total_reward[0]

        self._ax_heat.set_title(
            f"T = {self._agent_temp:.2f} °C | Fan = {self._fan_speed:.2f} | Reward = {temp_total_reward:.2f} | {status}"
        )

        plt.pause(0.005)
