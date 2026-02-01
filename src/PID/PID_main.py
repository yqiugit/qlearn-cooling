import time
import numpy as np
import matplotlib.pyplot as plt

import data_center as dc

env = dc.DataCentreEnv()
from .PID_controller import BandPIDController



def compute_metrics(t_min, temp, fan, T_low=18.0, T_high=30.0):
    temp = np.asarray(temp, dtype=float)
    fan = np.asarray(fan, dtype=float)
    t_min = np.asarray(t_min, dtype=float)

    in_band = (temp >= T_low) & (temp <= T_high)

    dt = np.diff(t_min)  
    frac_in_band = float(np.sum(dt * in_band[:-1]) / np.sum(dt))
    violation = np.maximum(temp - T_high, 0.0) + np.maximum(T_low - temp, 0.0)
    iabv = float(np.sum(dt * violation[:-1]))  

    above = np.maximum(temp - T_high, 0.0)
    below = np.maximum(T_low - temp, 0.0)

    return {
        "fraction_time_in_band": frac_in_band,
        "temp_min": float(np.min(temp)),
        "temp_max": float(np.max(temp)),
        "max_above_30": float(np.max(above)),
        "max_below_18": float(np.max(below)),
        "IABV_band_violation": iabv,
        "avg_fan_speed": float(np.mean(fan)),
        "peak_fan_speed": float(np.max(fan)),
        "fan_total_variation": float(np.sum(np.abs(np.diff(fan)))) if len(fan) > 1 else 0.0,
    }


def main():
    # ---------------------- Band requirements --------------------------------
    T_LOW = 18.0
    T_HIGH = 30.0
    T_TARGET = 24.0

    DT = 5.0

    # ---------------------- Controller config --------------------------------
    pid = BandPIDController(
        T_low=T_LOW,
        T_high=T_HIGH,
        T_target=T_TARGET,
        dt=DT,

        kp_out=0.40, ki_out=0.02, kd_out=0.5,
        kp_in=0.12,  ki_in=0.006, kd_in=0.4,
        deadband_u=0.000,          
        u_limits=(-0.25, 0.25),
        integral_limits=(-250.0, 250.0),
        deriv_lpf_alpha=0.5,
    )
    # ---------------------- Environment --------------------------------------
    obs, _ = env.reset()
    pid.reset()

    # ---------------------- Logging ------------------------------------------
    t_log = []
    temp_log = []
    fan_log = []
    reward_log = []
    mode_log = []
    u_log = []
    action_log = []
    tref_log = []
    err_log = []
    power_log = []

    done = False
    step = 0
    t0 = time.time()

    while not done:
        T = float(obs[0])
        fan = float(env._fan_speed)

        u, mode, err, T_ref = pid.update(T, fan)
        action = pid.action_from_u(u)

        obs, reward, terminated, truncated, _ = env.step(action)

        t_min = (step * DT) / 60.0

        t_log.append(t_min)
        temp_log.append(float(env._agent_temp))
        fan_log.append(float(env._fan_speed))
        reward_log.append(float(reward))
        mode_log.append(mode)
        u_log.append(float(u))
        action_log.append(int(action))
        tref_log.append(float(T_ref))
        err_log.append(float(err))
        power_log.append(float(env.workload_arr[env._current_step - 1]) if env._current_step > 0 else float(env.workload_arr[0]))

        done = bool(terminated or truncated)
        step += 1

    runtime = time.time() - t0

    # ---------------------- Metrics ------------------------------------------
    metrics = compute_metrics(t_log, temp_log, fan_log, T_low=T_LOW, T_high=T_HIGH)

    print("\n=== PID Rollout Summary ===")
    print(f"Steps: {len(t_log)}")
    print(f"Simulated time: {t_log[-1]:.2f} minutes")
    print(f"Wall-clock runtime: {runtime:.3f} s")
    print(f"Fraction time in band [{T_LOW},{T_HIGH}]C: {metrics['fraction_time_in_band']*100:.2f}%")
    print(f"Temp min / max: {metrics['temp_min']:.2f}C / {metrics['temp_max']:.2f}C")
    print(f"Max above 30C: {metrics['max_above_30']:.2f}C")
    print(f"Max below 18C: {metrics['max_below_18']:.2f}C")
    print(f"IABV (integral band violation): {metrics['IABV_band_violation']:.2f} C·min")
    print(f"Avg fan speed: {metrics['avg_fan_speed']:.3f}")
    print(f"Peak fan speed: {metrics['peak_fan_speed']:.3f}")
    print(f"Fan total variation: {metrics['fan_total_variation']:.3f}")
    print(f"Total reward (sum): {np.sum(reward_log):.3f}")
    print(f"Avg reward: {np.mean(reward_log):.4f}")

    # ---------------------- Plots --------------------------------------------
    t = np.asarray(t_log)
    temp = np.asarray(temp_log)
    fan = np.asarray(fan_log)
    rew = np.asarray(reward_log)
    u = np.asarray(u_log)
    tref = np.asarray(tref_log)
    err = np.asarray(err_log)
    power = np.asarray(power_log)

    # 1) Temperature trace + band + reference
    plt.figure()
    plt.plot(t, temp, label="Temperature (C)")
    plt.plot(t, tref, label="Controller reference (C)")
    plt.axhline(T_LOW, linestyle="--", label="Lower bound (18C)")
    plt.axhline(T_HIGH, linestyle="--", label="Upper bound (30C)")
    plt.axhline(T_TARGET, linestyle=":", label=f"Target ({T_TARGET}C)")
    plt.fill_between(t, T_LOW, T_HIGH, alpha=0.15)
    plt.xlabel("Time (minutes)")
    plt.ylabel("Temperature (C)")
    plt.title("Temperature vs Time (PID Control)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("PID/results/pid_temperature.png", dpi=200)

    # 2) Fan speed trace
    plt.figure()
    plt.plot(t, fan, label="Fan speed")
    plt.xlabel("Time (minutes)")
    plt.ylabel("Fan speed (0 to 1)")
    plt.title("Fan Speed vs Time")
    plt.ylim(-0.05, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig("PID/results/pid_fanspeed.png", dpi=200)

    # 3) Reward trace
    plt.figure()
    plt.plot(t, rew, label="Reward")
    plt.xlabel("Time (minutes)")
    plt.ylabel("Reward")
    plt.title("Reward vs Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig("PID/results/pid_reward.png", dpi=200)

    # 4) PID signal u + actions
    plt.figure()
    plt.plot(t, u, label="PID signal u (fan delta request)")
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("Time (minutes)")
    plt.ylabel("u")
    plt.title("PID Control Signal (Continuous)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("PID/results/pid_control_signal.png", dpi=200)

    # 5) Error trace
    plt.figure()
    plt.plot(t, err, label="Error (T - T_ref)")
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("Time (minutes)")
    plt.ylabel("Error (C)")
    plt.title("Control Error vs Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig("PID/results/pid_error.png", dpi=200)

    # 6) Workload trace (optional but useful diagnostic)
    plt.figure()
    plt.plot(t, power, label="Workload power (Q_workload)")
    plt.xlabel("Time (minutes)")
    plt.ylabel("Power (units)")
    plt.title("Workload vs Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig("PID/results/pid_workload.png", dpi=200)

    plt.show()

    print("\nSaved plots:")
    print("  pid_temperature.png")
    print("  pid_fanspeed.png")
    print("  pid_reward.png")
    print("  pid_control_signal.png")
    print("  pid_error.png")
    print("  pid_workload.png")


if __name__ == "__main__":
    main()