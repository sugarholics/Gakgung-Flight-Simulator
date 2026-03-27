import numpy as np
from scipy.integrate import solve_ivp
import math

G = 9.80665

def calculate_air_density(temp_c, pressure_hpa, relative_humidity_percent):
    T_k = temp_c + 273.15
    P_pa = pressure_hpa * 100.0
    P_sat = 6.1078 * 10 ** ((7.5 * temp_c) / (temp_c + 237.3))
    P_v = P_sat * (relative_humidity_percent / 100.0) * 100.0
    P_d = P_pa - P_v
    return (P_d / (287.058 * T_k)) + (P_v / (461.495 * T_k))

def simulate_6dof_flight(v0, angle_deg, mass, length, foc_percent, 
                         fletching_area, temp_c=15.0, pressure_hpa=1013.25, 
                         humidity=0.0, wind_speed=0.0, wind_angle_deg=90.0, 
                         spin_rate=0.0,
                         v0_penalty_percent=0.0,
                         pitch_offset_deg=0.0,
                         yaw_offset_deg=0.0,
                         pitch_rate_kick=0.0,
                         yaw_rate_kick=0.0):
    
    rho = calculate_air_density(temp_c, pressure_hpa, humidity)
    
    # Structural properties
    r_shaft = 0.004 # 4mm radius
    Area_cs = math.pi * r_shaft**2
    
    # MOI
    Ixx = 0.5 * mass * r_shaft**2
    Iyy = (1.0 / 12.0) * mass * length**2
    Izz = Iyy
    
    # Centers
    cg_dist = length * (0.5 - (foc_percent / 100.0)) # Distance from geometric center. 
    # Usually FOC is measured from center. E.g. 10% FOC means CG is 10% of length forward of center.
    # CG distance from nose = L/2 - FOC% * L
    l_cg = length * 0.5 - length * (foc_percent / 100.0)
    
    # Fletchings are at the very back (L from nose)
    l_cp = length * 0.95
    
    # Distance from CG to CP
    d_cp = l_cp - l_cg
    
    # Aerodynamic Constants
    Cd_forward = 1.0 # Forward drag
    C_L_alpha = 2.0 * math.pi # Lift slope for fins
    k_fletch = 0.5 * rho * fletching_area * C_L_alpha
    
    # Apply Velocity Penalty due to tail slap impact
    v0_actual = v0 * (1.0 - (v0_penalty_percent / 100.0))
    angle_rad = math.radians(angle_deg)
    vx0 = v0_actual * math.cos(angle_rad)
    vy0 = 0.0
    vz0 = v0_actual * math.sin(angle_rad)
    
    # Apply Pitch and Yaw initial misalignment offsets
    cy = math.cos(math.radians(yaw_offset_deg) / 2.0)
    sy = math.sin(math.radians(yaw_offset_deg) / 2.0)
    cp = math.cos((angle_rad + math.radians(pitch_offset_deg)) / 2.0)
    sp = math.sin((angle_rad + math.radians(pitch_offset_deg)) / 2.0)
    
    # Quaternion multiplication (q_yaw * q_pitch)
    q0_0 = cy * cp
    q1_0 = -sy * sp
    q2_0 = cy * sp
    q3_0 = sy * cp
    
    p0 = spin_rate  # Initial roll rate
    q0_rate = pitch_rate_kick   # Initial pitch rate (Tail Slap Kick)
    r0 = yaw_rate_kick          # Initial yaw rate (Tail Slap Kick)
    
    # Wind Earth Frame
    wind_rad = math.radians(wind_angle_deg)
    wx = wind_speed * math.cos(wind_rad)
    wy = wind_speed * math.sin(wind_rad)
    wz = 0.0
    
    def derivatives(t, state):
        x, y, z, vx, vy, vz, q0, q1, q2, q3, p, q, r = state
        
        # Normalize quaternion to prevent drift
        q_norm = math.sqrt(q0**2 + q1**2 + q2**2 + q3**2)
        q0, q1, q2, q3 = q0/q_norm, q1/q_norm, q2/q_norm, q3/q_norm
        
        # Rotation Matrix (Body -> Earth)
        R11 = q0**2 + q1**2 - q2**2 - q3**2
        R12 = 2*(q1*q2 - q0*q3)
        R13 = 2*(q1*q3 + q0*q2)
        
        R21 = 2*(q1*q2 + q0*q3)
        R22 = q0**2 - q1**2 + q2**2 - q3**2
        R23 = 2*(q2*q3 - q0*q1)
        
        R31 = 2*(q1*q3 - q0*q2)
        R32 = 2*(q2*q3 + q0*q1)
        R33 = q0**2 - q1**2 - q2**2 + q3**2
        
        # Relative Velocity in Earth Frame
        V_earth_rel = np.array([vx - wx, vy - wy, vz - wz])
        
        # Relative Velocity in Body Frame (V_body = R^T * V_earth)
        u_rel = R11*V_earth_rel[0] + R21*V_earth_rel[1] + R31*V_earth_rel[2]
        v_rel = R12*V_earth_rel[0] + R22*V_earth_rel[1] + R32*V_earth_rel[2]
        w_rel = R13*V_earth_rel[0] + R23*V_earth_rel[1] + R33*V_earth_rel[2]
        
        V_b_rel = math.sqrt(u_rel**2 + v_rel**2 + w_rel**2)
        
        # Aerodynamics
        if V_b_rel > 0:
            # 1. Forward Drag
            F_dx = -0.5 * rho * Area_cs * Cd_forward * V_b_rel * u_rel
            
            # 2. Lift at CP (Fletchings)
            # Velocity at CP: V_cp = V_cg + omega x r_cp
            # r_cp is at distance d_cp backward (-X axis)
            v_cp = v_rel - r * d_cp
            w_cp = w_rel + q * d_cp
            
            # Restoring forces (small angle approximation for simplicity and stability)
            F_fy = -k_fletch * abs(u_rel) * v_cp
            F_fz = -k_fletch * abs(u_rel) * w_cp
            
            F_body = np.array([F_dx, F_fy, F_fz])
            
            # 3. Torques around CG
            # tau = r_cp x F_f_body = [-d_cp, 0, 0] x [0, F_fy, F_fz]
            # tau_y = d_cp * F_fz
            # tau_z = -d_cp * F_fy
            tau_x = 0.0 # Ignore roll torque for now (assume constant spin or simple decay)
            tau_y = d_cp * F_fz
            tau_z = -d_cp * F_fy
            
            # Add aerodynamic damping to prevent infinite jitter
            tau_y -= 0.005 * q # Pitch damping
            tau_z -= 0.005 * r # Yaw damping
            
        else:
            F_body = np.array([0.0, 0.0, 0.0])
            tau_x = tau_y = tau_z = 0.0
            
        # Convert Body Force to Earth Force
        F_earth_x = R11*F_body[0] + R12*F_body[1] + R13*F_body[2]
        F_earth_y = R21*F_body[0] + R22*F_body[1] + R23*F_body[2]
        F_earth_z = R31*F_body[0] + R32*F_body[1] + R33*F_body[2]
        
        # Equations of Motion
        ax = F_earth_x / mass
        ay = F_earth_y / mass
        az = (F_earth_z / mass) - G
        
        # Euler Rotational Equations
        dp = (tau_x + (Iyy - Izz) * q * r) / Ixx
        dq = (tau_y + (Izz - Ixx) * p * r) / Iyy
        dr = (tau_z + (Ixx - Iyy) * p * q) / Izz
        
        # Quaternion Derivatives
        dq0 = -0.5 * (q1*p + q2*q + q3*r)
        dq1 =  0.5 * (q0*p - q3*q + q2*r)
        dq2 =  0.5 * (q3*p + q0*q - q1*r)
        dq3 = -0.5 * (q2*p - q1*q - q0*r)
        
        return [vx, vy, vz, ax, ay, az, dq0, dq1, dq2, dq3, dp, dq, dr]
        
    def hit_ground(t, state):
        return state[2]
    hit_ground.terminal = True
    hit_ground.direction = -1
    
    state0 = [0.0, 0.0, 0.0, vx0, vy0, vz0, q0_0, q1_0, q2_0, q3_0, p0, q0_rate, r0]
    t_span = (0, 30.0)
    
    sol = solve_ivp(derivatives, t_span, state0, method='RK45', events=hit_ground, dense_output=True, max_step=0.01)
    
    if sol.status == 0 or sol.status == 1:
        # Extract Euler Pitch and Yaw just for visualization
        q0s, q1s, q2s, q3s = sol.y[6], sol.y[7], sol.y[8], sol.y[9]
        pitch = np.arcsin(np.clip(2.0 * (q0s*q2s - q1s*q3s), -1.0, 1.0))
        yaw = np.arctan2(2.0 * (q0s*q3s + q1s*q2s), 1.0 - 2.0 * (q2s**2 + q3s**2))
        return sol.t, sol.y[0], sol.y[1], sol.y[2], np.degrees(pitch), np.degrees(yaw)
    else:
        print(f"Solver failed: Status {sol.status}, Message: {sol.message}")
        print(f"Last states: {sol.y[:, -1]}")
        return None

if __name__ == "__main__":
    print("Testing 6-DOF Simulation...")
    res = simulate_6dof_flight(v0=60, angle_deg=45, mass=0.030, length=0.8, foc_percent=15, 
                               fletching_area=0.0030, wind_speed=10, wind_angle_deg=90,
                               v0_penalty_percent=5.0, pitch_offset_deg=-2.0, pitch_rate_kick=10.0)
    if res:
        t, x, y, z, pitch, yaw = res
        print(f"Distance: {x[-1]:.2f}m")
        print(f"Drift: {y[-1]:.2f}m")
        print(f"Final Yaw Angle (Weathervane check): {yaw[-1]:.2f} degrees")
