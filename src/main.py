from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import data_center as dc
import temp_agent as ag

def discretize_obs(obs):
    return tuple(int(np.clip((T - 24) // 2, 0, 20)) for T in obs)

#hyper parameters
learning_rate = 0.1
discount_factor = 0.95
n_episodes = 100
start_epsilon = 1.0
epsilon_decay = 0.995
final_epsilon = 0.05
render_viz = True
num_clusters = 2

#instantiate data center eviornment
env = dc.DataCentreEnv(num_clusters= num_clusters) 

#instantiate learning agent
agent = ag.TempAgent(
    n_actions=env.action_space.n,
    learning_rate=learning_rate,
    discount_factor=discount_factor,
    eps=start_epsilon,
    eps_decay=epsilon_decay,
    min_eps=final_epsilon,
    num_clusters= num_clusters
)

reward_history = []

#training loop
for episode in tqdm(range(n_episodes)): 
    obs, info = env.reset()                     #reset enviornment at the start of every episode
    disc_obs = discretize_obs(obs)                            #convert to hashable type

    done = False                                
    total_reward = 0

    #store values for visulization of last episode
    state_history = []
    fan_history = []

    while not done:

        action_idx = agent.select_action(disc_obs)   #choose next action using eps-greedy
        action = agent.action_list[action_idx]

        # Take step in environment using selected action
        next_obs, reward, terminated, truncated, info = env.step(action)  
        # calculating total reward for episode 
        total_reward+=reward 
        if render_viz:
            env.render(total_reward)
        disc_next_obs = discretize_obs(next_obs)     

        done = truncated or terminated          #check for episode end condition

        #update Q-value based on experience
        agent.update(disc_obs, action_idx, reward, terminated, truncated, disc_next_obs) 
        disc_obs=disc_next_obs

        #TODO: Fix visualization
        # temp = obs[0]
        # state_history.append(temp)          #log temp 

        # fan_speed = env._fan_speed          
        # fan_history.append(fan_speed)       #log fan speed

    #decay exploration rate
    agent.epsilon_decay()

    reward_history.append(total_reward) #log total reward

    print(f"Episode {episode}, total reward: {total_reward:.2f}, epsilon: {agent.eps:.3f}")
    
print("traning complete")

#plot temp, action, and reward 
#TODO: Fix visualization

# plt.figure()
# plt.plot(state_history, linewidth=2)
# plt.xlabel("Time Step")
# plt.ylabel("Temperature (°C)")
# plt.title("Temperature Over Time")

# plt.figure()
# plt.scatter(range(len(fan_history)),fan_history)
# plt.xlabel("Time Step")
# plt.ylabel("Fan Speed (%)")
# plt.title("Fan Speed Over Time")
# plt.ylim(0, 1.0)
# plt.grid(alpha=0.3)

# plt.figure()
# plt.plot(reward_history)
# plt.xlabel("Episode")
# plt.ylabel("Total Reward")
# plt.title("Total Reward per Episode")
# plt.show()
