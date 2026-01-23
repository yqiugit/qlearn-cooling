import numpy as np
import random
import plotly.graph_objects as go

def update_temperature(T_current, airflow_percent, mass_flow_max, T_supply,Q_workload,dt, rho, c_p, V):

    # T_current : current cluster temperature at time t
    # airflow percent : percent of mass flow rate of cooling air at time t (kg/s)
    # mass_flow_max : maximum mass flow rate : 6 kg/s
    # T_supply : supply air temperature (°C) - 18
    # Q_workload : heat from workload (W)
    # dt : time step (seconds) - 500
    # rho : air density (kg/m^3) - 1.2
    # c_p : air specific heat capacity (J/kg·K) - 1005
    # V : zone air volume (m^3) - 100 

    mass_flow = airflow_percent * mass_flow_max

    # heat removed from cooling airflow
    cooling_term = mass_flow * c_p * (T_supply - T_current)

    # temperature update
    T_next = T_current + (dt/(rho * c_p * V)) * (cooling_term + Q_workload)

    return T_next

def generate_workload_one_cluster(rng, total_time=2000, dt=1, num_gpu = 1):
    """Custom GPU workload that returns the power consumption 
        of a cluster across a given time interval"""
    t = 0
    signal = []
    current_level = 45
    
    while t < total_time:
        # 1. Sinusoidal idle around current level
        idle_duration = rng.integers(30, 80)
        freq = 0.05 + rng.random() * 0.05  # small random variation in frequency
        amp = 5 + rng.random() * 5         # random amplitude variation
        for i in range(idle_duration):
            if t >= total_time:
                break
            value = (current_level + amp * np.sin(2 * np.pi * freq * i)) * num_gpu
            signal.append(value)
            t += dt
        
        # 2. Pick a new random target level
        target_level = rng.uniform(45, 255)
        
        # 3. Exponential rise or decay to the new level
        transition_duration = rng.integers(30, 100)
        for i in range(transition_duration):
            if t >= total_time:
                break
            # Smooth exponential interpolation
            alpha = 1 - np.exp(-5 * (i / transition_duration))
            value = (current_level + (target_level - current_level) * alpha) * num_gpu
            signal.append(value)
            t += dt
        
        # Update the current level
        current_level = target_level

    return np.array(signal)

def plot_gpu_workload():
    # Generate and plot
    rng = np.random.default_rng(42)
    signal = generate_workload_one_cluster(rng, total_time=3000)
    time = np.arange(len(signal))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=time, y=signal, mode='lines', name='Signal'))
    fig.update_layout(
        title="Individual Cluster Power Consumption Over Time",
        xaxis_title="Time Step",
        yaxis_title="Power (W)"
    )
    fig.show()

if __name__ == "__main__":
    plot_gpu_workload()



