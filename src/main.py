from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import data_center as dc
import temp_agent as ag

def discretize_obs(obs):

    # Temperature Bins (1 degree bins)
    temp_bins = tuple(int(np.clip(T // 1.0, 0, 59)) for T in obs)
    
    return temp_bins

def main():
    #hyper parameters
    learning_rate = 0.01
    discount_factor = 0.95
    n_episodes = 10000
    start_epsilon = 1.0
    epsilon_decay = 0.9995
    final_epsilon = 0.0
    render_viz = False
    num_clusters = 2
    num_gpus = 100
    dt = 5
    SEED = 42

    #instantiate data center eviornment
    env = dc.DataCentreEnv(num_clusters = num_clusters, num_gpus = num_gpus, dt = dt, seed = SEED) 
    env.action_space.seed(SEED)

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

    print(f"Training Starting for {num_clusters} clusters!")
    obs, _ = env.reset(seed=SEED)

    #training loop
    for episode in tqdm(range(n_episodes)): 
        obs, _ = env.reset()                     #reset enviornment at the start of every episode
        disc_obs = discretize_obs(obs)                           #convert to hashable type
        disc_obs = discretize_obs(obs)                           #convert to hashable type

        done = False                                
        total_reward = 0

        while not done:
        
            action_idx = agent.select_action(disc_obs)   #choose next action using eps-greedy
            action = agent.action_list[action_idx]

            # Take step in environment using selected action
            next_obs, reward, terminated, truncated, _ = env.step(action)  
            disc_next_obs = discretize_obs(next_obs)

            # calculating total reward for episode 
            total_reward += reward    
            if render_viz:
                env.render(total_reward, episode=episode + 1)

            if terminated:
                print("Terminal temperature hit!")

            done = truncated or terminated          #check for episode end condition
            #update Q-value based on experience
            agent.update(disc_obs, action_idx, reward, terminated, truncated, disc_next_obs) 
            disc_obs = disc_next_obs

        #decay exploration rate
        agent.epsilon_decay()

        print(f"Episode {episode}, total reward: {total_reward:.2f}, epsilon: {agent.eps:.3f}")
    
    print("Training complete! Running Evaluation Now!")

    # testing loop (explotation only)
    #store values for visulization
    reward_history = []
    state_history = []
    fan_history = []
    workload_history = []

    agent.eps = 0.0
    obs, _ = env.reset(seed=SEED)                     #reset enviornment at the start of every episode
    done = False                                
    total_reward = 0

    while not done:
        disc_obs = discretize_obs(obs)                           #convert to hashable type

        action_idx = agent.select_action(disc_obs)   #choose next action using eps-greedy
        action = agent.action_list[action_idx]

        # Variables for plotting
        state_history.append(env._agent_temp.copy())
        fan_history.append(env._fan_speed.copy())
        step_workload = np.array([
                        env.workload_arr[i][env._current_step]
                        for i in range(num_clusters)
                        ])
        workload_history.append(step_workload)

        # Take step in environment using selected action
        next_obs, reward, terminated, truncated, _ = env.step(action) 

        # Logging reward
        reward_history.append(reward)

        # calculating total reward for episode 
        total_reward+=reward 
        if render_viz:
            env.render(total_reward)     

        done = truncated or terminated          #check for episode end condition
        obs = next_obs

    print(f"Total reward for evaluation: {total_reward:.2f}")
    # Converting to numpy arrays 
    reward_history = np.array(reward_history)
    state_history = np.array(state_history)
    fan_history = np.array(fan_history)
    workload_history = np.array(workload_history)
    
    # charting the results from the final episode
    chart_reuslts(num_clusters, env, reward_history, state_history, fan_history, workload_history)

def chart_reuslts(num_clusters, env, reward_history, state_history, fan_history, workload_history):

    for cluster_id in range(num_clusters):
        # going through each cluster and plotting temp, action, and workload
        fig, axs = plt.subplots(
            3, 1,
            figsize=(10, 8),
            sharex=True
        )

        fig.suptitle(f"Cluster {cluster_id} (Evaluation)", fontsize=14)

        # Temperature
        axs[0].plot(state_history[:, cluster_id], linewidth=2)
        axs[0].axhline(
            env.target_temp,
            linestyle="--",
            alpha=0.7,
            label="Target Temp (24°C)",
            color="green"
        )
        axs[0].axhline(
            18,
            linestyle="--",
            alpha=0.7,
            label="Ideal Lower Bound (18°C)", 
            color="blue"
        )
        axs[0].axhline(
            30,
            linestyle="--",
            alpha=0.7,
            label="Ideal Upper Bound (30°C)",
            color="red"
        )

        axs[0].set_ylabel(f"Temp (°C) ")
        axs[0].legend()
        axs[0].grid(alpha=0.3)

        # Fan Speed
        axs[1].plot(fan_history[:, cluster_id], linewidth=2)
        axs[1].set_ylabel(f"Fan Speed")
        axs[1].set_ylim(0, 1.0)
        axs[1].grid(alpha=0.3)

        # Workload
        axs[2].plot(workload_history[:, cluster_id] / 1000, linewidth=2)
        axs[2].set_ylabel(f"Workload (kW)")
        axs[2].set_xlabel("Time Step")
        axs[2].grid(alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.96])

    # Plotting the overall reward
    plt.figure(figsize=(10, 4))
    plt.plot(reward_history, linewidth=2)
    plt.xlabel("Time Step")
    plt.ylabel("Reward")
    plt.title(f"Reward (Evaluation)")
    plt.grid(alpha=0.3)
    plt.show()


if __name__ == "__main__":
    main()



