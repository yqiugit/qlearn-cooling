import numpy as np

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


