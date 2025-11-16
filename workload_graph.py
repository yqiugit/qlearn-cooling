import numpy as np
import random
import plotly.graph_objects as go

def generate_signal(total_time=2000, dt=1):
    t = 0
    signal = []
    current_level = 45
    
    while t < total_time:
        # 1. Sinusoidal idle around current level
        idle_duration = random.randint(30, 80)
        freq = 0.05 + random.random() * 0.05  # small random variation in frequency
        amp = 5 + random.random() * 5         # random amplitude variation
        for i in range(idle_duration):
            if t >= total_time:
                break
            value = current_level + amp * np.sin(2 * np.pi * freq * i)
            signal.append(value)
            t += dt
        
        # 2. Pick a new random target level
        target_level = random.uniform(45, 255)
        
        # 3. Exponential rise or decay to the new level
        transition_duration = random.randint(30, 100)
        for i in range(transition_duration):
            if t >= total_time:
                break
            # Smooth exponential interpolation
            alpha = 1 - np.exp(-5 * (i / transition_duration))
            value = current_level + (target_level - current_level) * alpha
            signal.append(value)
            t += dt
        
        # Update the current level
        current_level = target_level

    return np.array(signal)

if __name__ == "__main__":
    # Generate and plot
    signal = generate_signal(total_time=3000)
    time = np.arange(len(signal))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=time, y=signal, mode='lines', name='Signal'))
    fig.update_layout(
        title="Individual GPU Power Consumption Over Time",
        xaxis_title="Time Step",
        yaxis_title="Power (W)"
    )
    fig.show()
