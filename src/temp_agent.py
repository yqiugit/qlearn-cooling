
from collections import defaultdict
import numpy as np
import itertools


class TempAgent:
    """Q-Learning agent for controlling temp in datacenter cluster"""

    def __init__(
        self,
        n_actions,
        learning_rate = 0.1,
        discount_factor = 0.95,
        eps = 1.0,
        eps_decay = 0.995,
        min_eps = 0.05,
        num_clusters = 1
    ):

        #intialize agent with hyperparams and empty Q table
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor

        self.eps = eps
        self.eps_decay = eps_decay
        self.min_eps = min_eps

        self.n_base_actions = n_actions   # per-cluster actions (3)
        self.action_list = list(itertools.product(range(n_actions), repeat=num_clusters))
        self.n_actions = len(self.action_list)
        self.num_clusters = num_clusters

        # Q-table: maps each state to an array of Q-values for all actions
        self.q = defaultdict(lambda: np.zeros(self.n_actions))

    def select_action(self, state):
        """chooses action to take based off eps greedy"""
        if np.random.random() < self.eps:
            #explore take a random action
            action_idx = np.random.randint(self.n_actions)
            return action_idx
        else:
            #exploit take optimal action
            return np.argmax(self.q[state])         
            
    def update(
        self,
        obs,
        action_idx,
        reward,
        terminated,
        truncated,
        next_obs
        ):
            """Update Q-value for the given state-action pair using TD learning"""

            #optimal Q-value of next state
            future_q_value = not(truncated or terminated) * np.max(self.q[next_obs])

            #bellman optimaility eq: immediate reward + discounted estimate of optimal Q-val of next state
            target = reward + (self.discount_factor * future_q_value)

            #TD error
            temporal_difference = target - self.q[obs][action_idx]

            #update Q-value
            self.q[obs][action_idx] += self.learning_rate * temporal_difference

    def epsilon_decay(self):
            """decay epsilon prob to reduce exploreation as training progresses"""
            self.eps = max(self.min_eps , self.eps * self.eps_decay)



    
            
       