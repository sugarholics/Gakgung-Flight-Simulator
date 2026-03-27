import numpy as np
from scipy.integrate import solve_ivp
import math

# Constants
G = 9.80665
R_D = 287.058  # Specific gas constant for dry air, J/(kg·K)
R_V = 461.495  # Specific gas constant for water vapor, J/(kg·K)

def calculate_air_density(temp_c, pressure_hpa, relative_humidity_percent):
    """
    Calculate air density using temperature, pressure, and humidity.
    Formulas based on CIPM-2007 equation of state / simplified Tetens equation.
    """
    T_kelvin = temp_c + 273.15
    P_pa = pressure_hpa * 100.0
    
    # Saturation vapor pressure (Tetens equation approx)
    # P_sat in hPa
    P_sat_hpa = 6.1078 * 10 ** ((7.5 * temp_c) / (temp_c + 237.3))
    
    # Actual vapor pressure
    P_v_hpa = P_sat_hpa * (relative_humidity_percent / 100.0)
    P_v_pa = P_v_hpa * 100.0
    
    # Partial pressure of dry air
    P_d_pa = P_pa - P_v_pa
    
    # Air density
    rho = (P_d_pa / (R_D * T_kelvin)) + (P_v_pa / (R_V * T_kelvin))
    return rho

def simulate_flight(v0, angle_deg, mass, area, cd, temp_c=15.0, pressure_hpa=1013.25, humidity=0.0,
                    wind_speed=0.0, wind_angle_deg=90.0, spin_rate=0.0, c_magnus=0.0):
    """
    Simulates the 3D flight of the arrow.
    wind_angle_deg: 0 = tailwind (+x), 90 = crosswind from right (-y) to left (+y).
    Returns:
        t, x, y, z, vx, vy, vz
    """
    rho = calculate_air_density(temp_c, pressure_hpa, humidity)
    
    # Initial conditions
    angle_rad = math.radians(angle_deg)
    vx0 = v0 * math.cos(angle_rad)
    vy0 = 0.0 # Initial lateral velocity
    vz0 = v0 * math.sin(angle_rad)
    
    # Wind vector
    wind_rad = math.radians(wind_angle_deg)
    wx = wind_speed * math.cos(wind_rad)
    wy = wind_speed * math.sin(wind_rad)
    wz = 0.0
    
    def derivatives(t, state):
        x, y, z, vx, vy, vz = state
        
        # Relative velocity
        vrx = vx - wx
        vry = vy - wy
        vrz = vz - wz
        v_rel = math.sqrt(vrx**2 + vry**2 + vrz**2)
        
        if v_rel > 0:
            # Drag force
            Fd = 0.5 * rho * v_rel**2 * cd * area
            Fdx = -Fd * (vrx / v_rel)
            Fdy = -Fd * (vry / v_rel)
            Fdz = -Fd * (vrz / v_rel)
            
            # Magnus force
            if abs(spin_rate) > 0 and c_magnus > 0:
                v_mag = math.sqrt(vx**2 + vy**2 + vz**2)
                if v_mag > 0:
                    ox = vx / v_mag
                    oy = vy / v_mag
                    oz = vz / v_mag
                    
                    # Omega x V_rel
                    cx = oy * vrz - oz * vry
                    cy = oz * vrx - ox * vrz
                    cz = ox * vry - oy * vrx
                    
                    c_norm = math.sqrt(cx**2 + cy**2 + cz**2)
                    if c_norm > 0:
                        cx /= c_norm
                        cy /= c_norm
                        cz /= c_norm
                        
                        r = math.sqrt(area / math.pi)
                        S = (spin_rate * r) / v_rel
                        Fm = 0.5 * rho * v_rel**2 * (c_magnus * S) * area
                        Fmx = Fm * cx
                        Fmy = Fm * cy
                        Fmz = Fm * cz
                    else:
                        Fmx = Fmy = Fmz = 0
                else:
                    Fmx = Fmy = Fmz = 0
            else:
                Fmx = Fmy = Fmz = 0
        else:
            Fdx = Fdy = Fdz = 0
            Fmx = Fmy = Fmz = 0
            
        ax = (Fdx + Fmx) / mass
        ay = (Fdy + Fmy) / mass
        az = -G + ((Fdz + Fmz) / mass)
        
        return [vx, vy, vz, ax, ay, az]
        
    def hit_ground(t, state):
        return state[2]  # z value
    hit_ground.terminal = True
    hit_ground.direction = -1
    
    state0 = [0.0, 0.0, 0.0, vx0, vy0, vz0]
    t_span = (0, 30.0)
    
    sol = solve_ivp(
        derivatives, t_span, state0, 
        events=hit_ground, dense_output=True, max_step=0.01
    )
    
    if sol.status == 0 or sol.status == 1:
        return sol.t, sol.y[0], sol.y[1], sol.y[2], sol.y[3], sol.y[4], sol.y[5]
    else:
        return None

if __name__ == "__main__":
    mass = 0.030 
    diameter = 0.008
    area = math.pi * (diameter / 2)**2
    cd = 1.2
    
    res = simulate_flight(
        v0=60.0, angle_deg=45.0, mass=mass, area=area, cd=cd,
        wind_speed=5.0, wind_angle_deg=90.0, spin_rate=100.0, c_magnus=2.0
    )
    if res:
        t, x, y, z, vx, vy, vz = res
        print(f"Distance: {x[-1]:.2f} m")
        print(f"Drift: {y[-1]:.2f} m")
        print(f"Max Height: {np.max(z):.2f} m")
