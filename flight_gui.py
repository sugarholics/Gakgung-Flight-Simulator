import sys
import math
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QSlider, QGroupBox, QPushButton,
                             QDoubleSpinBox)
from PyQt6.QtCore import Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from arrow_flight_sim import simulate_flight

class FlightSimulationGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MuJoCo Gakgung Phase 2: Arrow Flight Simulation (Level 1 & 2)")
        self.resize(1400, 800) # Ensure enough space for the expanded controls and double graphs
        
        # Main widget and layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)
        
        # Left Panel (Controls)
        control_panel = QWidget()
        control_panel.setFixedWidth(550) # Vastly increased width for comfortable slider interaction
        control_layout = QVBoxLayout(control_panel)
        
        # Add Title
        title = QLabel("<h2>Flight Parameters</h2>")
        control_layout.addWidget(title)
        
        # Create Sliders Group
        self.sliders = {}
        
        group1 = QGroupBox("Kinematics (Level 1)")
        layout1 = QVBoxLayout(group1)
        self.create_slider("Launch Velocity (m/s)", 20, 100, 60, layout1, "v0")
        self.create_slider("Launch Angle (deg)", 0, 30, 15, layout1, "angle") # Updated bounds
        control_layout.addWidget(group1)
        
        group2 = QGroupBox("Arrow Properties")
        layout2 = QVBoxLayout(group2)
        self.create_slider("Arrow Mass", 15, 35, 30, layout2, "mass") # Updated bounds & label
        self.create_slider("Arrow Diameter (mm)", 4, 15, 8, layout2, "diameter")
        self.create_slider("Drag Coefficient (Cd)", 0.0, 3.0, 1.2, layout2, "cd")
        control_layout.addWidget(group2)
        
        group3 = QGroupBox("Atmosphere (Level 2)")
        layout3 = QVBoxLayout(group3)
        self.create_slider("Temperature (°C)", -20, 50, 15, layout3, "temp")
        self.create_slider("Pressure (hPa)", 800, 1200, 1013, layout3, "pres")
        self.create_slider("Relative Humidity (%)", 0, 100, 50, layout3, "hum")
        control_layout.addWidget(group3)
        
        group4 = QGroupBox("Wind & Spin (Level 3)")
        layout4 = QVBoxLayout(group4)
        self.create_slider("Wind Speed (m/s)", 0, 30, 0, layout4, "wind_v")
        self.create_slider("Wind Angle (°)", 0, 360, 90, layout4, "wind_a")
        self.create_slider("Arrow Spin (rad/s)", -200, 200, 0, layout4, "spin")
        self.create_slider("Magnus Coeff (C_mag)", 0.0, 5.0, 1.0, layout4, "cmag")
        control_layout.addWidget(group4)
        
        control_layout.addStretch()
        
        # Right Panel (Plot)
        self.figure = Figure(figsize=(6, 6), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.ax_side = self.figure.add_subplot(211)
        self.ax_top = self.figure.add_subplot(212)
        
        layout.addWidget(control_panel)
        layout.addWidget(self.canvas)
        
        # Initial Plot
        self.update_simulation()
        
    def create_slider(self, label_text, min_val, max_val, default_val, parent_layout, key):
        row = QHBoxLayout()
        name_lbl = QLabel(label_text)
        name_lbl.setMinimumWidth(160) 
        
        spin_box = QDoubleSpinBox()
        spin_box.setMinimumWidth(80)
        
        val_lbl = QLabel()
        val_lbl.setMinimumWidth(70) # Accommodate custom unit strings easily
        val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        
        slider = QSlider(Qt.Orientation.Horizontal)
        
        # Determine scale and format string per key
        if key == "angle":
            scale = 20.0 # 0.05 step
            spin_box.setDecimals(2)
            spin_box.setSingleStep(0.5)
            def format_val(v): return " °"
        elif key == "cmag" or key == "cd":
            scale = 100.0 # 0.01 step
            spin_box.setDecimals(2)
            spin_box.setSingleStep(0.1)
            def format_val(v): return ""
        elif key == "mass":
            scale = 10.0 # 0.1g step
            spin_box.setDecimals(1)
            spin_box.setSingleStep(0.5)
            def format_val(v): return f"g\n({v/3.75:.1f}돈)"
        else:
            scale = 1.0 # integer step
            spin_box.setDecimals(1)
            spin_box.setSingleStep(1.0)
            def format_val(v): return ""
        
        spin_box.setMinimum(float(min_val))
        spin_box.setMaximum(float(max_val))
        spin_box.setValue(float(default_val))
        
        slider.setMinimum(int(min_val * scale))
        slider.setMaximum(int(max_val * scale))
        slider.setValue(int(default_val * scale))
        
        val_lbl.setText(format_val(default_val))
        
        def on_slider_change(val):
            real_val = val / scale
            spin_box.blockSignals(True)
            spin_box.setValue(real_val)
            spin_box.blockSignals(False)
            val_lbl.setText(format_val(real_val))
            self.update_simulation()
            
        def on_spin_change(val):
            slider.blockSignals(True)
            slider.setValue(int(val * scale))
            slider.blockSignals(False)
            val_lbl.setText(format_val(val))
            self.update_simulation()
            
        slider.valueChanged.connect(on_slider_change)
        spin_box.valueChanged.connect(on_spin_change)
        
        self.sliders[key] = (slider, scale, spin_box)
        
        row.addWidget(name_lbl)
        row.addWidget(slider)
        row.addWidget(spin_box)
        row.addWidget(val_lbl)
        parent_layout.addLayout(row)
        
    def get_val(self, key):
        _, _, spin_box = self.sliders[key]
        return spin_box.value()
        
    def update_simulation(self):
        v0 = self.get_val("v0")
        angle = self.get_val("angle")
        mass_kg = self.get_val("mass") / 1000.0
        diameter_m = self.get_val("diameter") / 1000.0
        area = math.pi * (diameter_m / 2)**2
        cd = self.get_val("cd")
        temp = self.get_val("temp")
        pres = self.get_val("pres")
        hum = self.get_val("hum")
        wind_v = self.get_val("wind_v")
        wind_a = self.get_val("wind_a")
        spin = self.get_val("spin")
        cmag = self.get_val("cmag")
        
        # Run aerodynamic simulation
        res = simulate_flight(v0, angle, mass_kg, area, cd, temp, pres, hum, wind_v, wind_a, spin, cmag)
        
        # Run vacuum reference simulation (Cd = 0, no wind, no spin)
        res_vac = simulate_flight(v0, angle, mass_kg, area, 0.0, temp, pres, hum, 0.0, 0.0, 0.0, 0.0)
        
        self.ax_side.clear()
        self.ax_top.clear()
        
        if res:
            t, x, y, z, vx, vy, vz = res
            
            # Side View (X vs Z)
            self.ax_side.plot(x, z, 'b-', linewidth=2, label="Aerodynamic + Wind (L3)")
            self.ax_side.plot(x[-1], z[-1], 'ro')
            self.ax_side.text(x[-1], z[-1]+2, f"{x[-1]:.1f}m", ha='center', color='black', fontweight='bold', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
            
            # Highlight 145m target height
            if x[-1] >= 145.0:
                idx = np.searchsorted(x, 145.0)
                if idx < len(x):
                    z_145 = np.interp(145.0, x, z)
                    self.ax_side.plot(145.0, z_145, 'rX', markersize=8)
                    self.ax_side.text(145.0, z_145+1, f"145m: {z_145:.1f}m", ha='left', color='red', fontweight='bold')
            else:
                self.ax_side.axvline(x=145.0, color='red', linestyle=':', alpha=0.5)
                self.ax_side.text(145.0, 1.0, " 145m Target", ha='left', color='red', alpha=0.5)
                
            # Top View (X vs Y for drift)
            self.ax_top.plot(x, y, 'b-', linewidth=2, label="Wind Drift & Magnus Effect")
            self.ax_top.plot(x[-1], y[-1], 'ro')
            self.ax_top.text(x[-1], y[-1]+0.5, f"Drift: {y[-1]:.2f}m", ha='center', color='black', fontweight='bold', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
            if x[-1] >= 145.0:
                y_145 = np.interp(145.0, x, y)
                self.ax_top.plot(145.0, y_145, 'rX', markersize=8)
                self.ax_top.text(145.0, y_145-0.5, f"Drift at 145m: {y_145:.2f}m", ha='left', color='red', fontweight='bold')
            else:
                self.ax_top.axvline(x=145.0, color='red', linestyle=':', alpha=0.5)
            
        if res_vac:
            t_v, x_v, y_v, z_v, vx_v, vy_v, vz_v = res_vac
            
            # Side View
            self.ax_side.plot(x_v, z_v, 'g--', alpha=0.6, label="Vacuum (L1)")
            self.ax_side.text(x_v[-1], z_v[-1]+2, f"{x_v[-1]:.1f}m", ha='center', color='green', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
            
            if x_v[-1] >= 145.0:
                z_145_v = np.interp(145.0, x_v, z_v)
                self.ax_side.plot(145.0, z_145_v, 'gX', alpha=0.6)
                self.ax_side.text(145.0, z_145_v-2, f"145m: {z_145_v:.1f}m", ha='left', color='green', alpha=0.8)
                
            # Top View
            self.ax_top.plot(x_v, y_v, 'g--', alpha=0.6, label="No Wind (Vacuum)")
            
        self.ax_side.set_title("Arrow Flight Side View (Distance vs Height)")
        self.ax_side.set_xlabel("Forward Distance X (m)")
        self.ax_side.set_ylabel("Height Z (m)")
        self.ax_side.grid(True, linestyle="--", alpha=0.7)
        self.ax_side.legend()
        self.ax_side.set_ylim(bottom=0)
        
        self.ax_top.set_title("Arrow Flight Top View (Distance vs Drift)")
        self.ax_top.set_xlabel("Forward Distance X (m)")
        self.ax_top.set_ylabel("Lateral Drift Y (m)")
        self.ax_top.grid(True, linestyle="--", alpha=0.7)
        self.ax_top.legend()
        
        self.figure.tight_layout()
        self.canvas.draw()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FlightSimulationGUI()
    window.show()
    sys.exit(app.exec())
