import gymnasium as gym
import numpy as np

import dynamics.cooling_dynamics as tf
import reward.reward_function as rf
# https://gymnasium.farama.org/introduction/create_custom_env/

class DataCentreEnv(gym.Env):
    def __init__(self):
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

    def _get_obs(self):
        #TODO ADD NOISE

        #returns current temperature observation
        return np.array([self._agent_temp], dtype=np.float32)


    def reset(self, seed=None, options=None):
        """reset env to initial state"""

        super().reset(seed=seed)

        #initialize cluster temp and fan speed
        self._agent_temp = 25.0
        self._fan_speed = 0
        self._current_step = 0

        #reset rewards and fan_speed 
        #TODO extend to multiple clusters
        self._total_reward = [0]
        self._total_fan_speed = [0]

        observation = np.array([self._agent_temp], dtype=np.float32)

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

        #update observation
        observation = self._get_obs()

        #replace with terminal condition
        #terminated = self._agent_temp > 55.0
        terminated = False 

        #step end condition
        truncated = self._current_step >= self._MAX_steps

        #reward and fan speed of cluster 1
        cl1_reward = rf.temperature_reward(self._agent_temp)
        self._total_reward[0]= cl1_reward
        self._total_fan_speed[0] = self._fan_speed

        #computer reward of state-action pair
        reward = rf.return_total_reward(self._total_fan_speed, self._total_reward)

        #increment step
        self._current_step += 1

        return observation, reward, terminated, truncated, {}
