import numpy as np

class BandPIDController:
    """
    PID for a cooling-only actuator:
      - If T > T_high: track T_high (strong action)
      - If T_low <= T <= T_high: track T_target (gentle action)
      - If T < T_low: track T_low (reduce cooling)
    Sign convention:
      error = T - T_ref
      u > 0  => increase fan (more cooling)
      u < 0  => decrease fan (less cooling)
    """

    def __init__(
        self,
        T_low=22.0,
        T_high=26.0,
        T_target=24.0,
        dt=5.0,
        # outside Gains
        kp_out=1, ki_out=0.02, kd_out=0.03,
        # Inside Gains
        kp_in=3,  ki_in=0.005, kd_in=0.02,
        deadband_u=0.00,
        u_limits=(-0.25, 0.25),
        integral_limits=(-200.0, 200.0),
        deriv_lpf_alpha=0.5,
    ):
        self.T_low = float(T_low)
        self.T_high = float(T_high)
        self.T_target = float(T_target)
        self.dt = float(dt)

        self.kp_out, self.ki_out, self.kd_out = float(kp_out), float(ki_out), float(kd_out)
        self.kp_in,  self.ki_in,  self.kd_in  = float(kp_in),  float(ki_in),  float(kd_in)

        self.deadband_u = float(deadband_u)
        self.u_min, self.u_max = float(u_limits[0]), float(u_limits[1])
        self.int_min, self.int_max = float(integral_limits[0]), float(integral_limits[1])
        self.alpha = float(deriv_lpf_alpha)

        self.integral = 0.0
        self.prev_error = None
        self.prev_deriv_filt = 0.0

    def reset(self):
        self.integral = 0.0
        self.prev_error = None
        self.prev_deriv_filt = 0.0

    def _reference_and_gains(self, T):
        if T > self.T_high:
            return self.T_high, (self.kp_out, self.ki_out, self.kd_out), "outside_high"
        elif T < self.T_low:
            return self.T_low, (self.kp_out, self.ki_out, self.kd_out), "outside_low"
        else:
            return self.T_target, (self.kp_in, self.ki_in, self.kd_in), "inside"

    def update(self, T, fan_speed):
        T_ref, (kp, ki, kd), mode = self._reference_and_gains(T)

        error = T - T_ref

        if self.prev_error is None:
            deriv = 0.0
        else:
            deriv = (error - self.prev_error) / self.dt
        deriv_filt = self.alpha * self.prev_deriv_filt + (1.0 - self.alpha) * deriv

        u_no_i = kp * error + kd * deriv_filt

        at_max = fan_speed >= 1.0 - 1e-9
        at_min = fan_speed <= 0.0 + 1e-9

        if (at_max and error > 0.0) or (at_min and error < 0.0):
            can_integrate = False
        else:
            can_integrate = True

        if can_integrate:
            self.integral += error * self.dt
            self.integral = float(np.clip(self.integral, self.int_min, self.int_max))

        u = u_no_i + ki * self.integral
        u = float(np.clip(u, self.u_min, self.u_max))

        self.prev_error = error
        self.prev_deriv_filt = deriv_filt
        return u, mode, error, T_ref

    def action_from_u(self, u):
        if u > self.deadband_u:
            return 1
        elif u < -self.deadband_u:
            return 2
        return 0
