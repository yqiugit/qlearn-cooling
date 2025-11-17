import numpy as np
import matplotlib.pyplot as plt

def temperature_reward(T, T_min=18.0, T_max=30.0):
    
    if T_min <= T <= T_max:
        # Positive reward: linear decay from mean
        reward = -(1/36) * (T-T_min) * (T-T_max)
    elif T < T_min:
        # Negative reward: increasing negativity outside bounds
        reward = np.exp(T-T_min) - 1
    else:
        reward = np.exp(-1*(T-T_max)) - 1
    
    # Cap the reward between -1 and 1
    reward = max(-1.0, min(1.0, reward))
    return reward

def return_total_reward(airflow_consumption: list, cluster_temperature_rwd: list):
    """Sums the negative of the airflow for each cluster and the temperature based reward for
        each cluster"""
    total_reward = sum(-1* airflow_consumption + cluster_temperature_rwd)
    return total_reward
    

def plot_temperature_reward():
    # Generate temperatures from 10 to 38 C
    temps = np.linspace(10, 38, 500)
    rewards = [temperature_reward(T) for T in temps]

    # Plot
    plt.figure(figsize=(8,5))
    plt.plot(temps, rewards, label='Reward', color='blue')
    plt.axvline(18, color='green', linestyle='--', label='Lower bound (18°C)')
    plt.axvline(30, color='red', linestyle='--', label='Upper bound (30°C)')
    plt.axvline(24, color='orange', linestyle='--', label='Mean (24°C)')
    plt.title('Temperature Reward Function')
    plt.xlabel('Temperature (°C)')
    plt.ylabel('Reward')
    plt.ylim(-1.1, 1.1)
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    plot_temperature_reward()