import sys
import math
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QSlider, QGroupBox, QDoubleSpinBox)
from PyQt6.QtCore import Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from arrow_6dof_sim import simulate_6dof_flight

class FlightSimulationGUI6DOF(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MuJoCo Gakgung Phase 2: FULL 6-DOF Arrow Flight")
        self.resize(1400, 900)
        
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)
        
        control_panel = QWidget()
        control_panel.setFixedWidth(550)
        control_layout = QVBoxLayout(control_panel)
        
        title = QLabel("<h2>6-DOF Physics Parameters</h2>")
        control_layout.addWidget(title)
        
        self.sliders = {}
        
        # Group 1: Launch
        group1 = QGroupBox("Launch Kinematics")
        layout1 = QVBoxLayout(group1)
        self.create_slider("Velocity (m/s)", 20, 100, 60, layout1, "v0")
        self.create_slider("Launch Angle (°)", 0, 45, 15, layout1, "angle")
        control_layout.addWidget(group1)
        
        # Group 2: Structure
        group2 = QGroupBox("Arrow 6-DOF Structure")
        layout2 = QVBoxLayout(group2)
        self.create_slider("Tail Fletch Area (cm²)", 0.0, 50.0, 30.0, layout2, "fletch")
        self.create_slider("FOC (Front of Center %)", 0.0, 30.0, 15.0, layout2, "foc")
        self.create_slider("Mass (g)", 15, 60, 30, layout2, "mass")
        self.create_slider("Length (cm)", 50, 120, 80, layout2, "length")
        control_layout.addWidget(group2)
        
        # Group 3: Environment
        group3 = QGroupBox("Wind & Environment")
        layout3 = QVBoxLayout(group3)
        self.create_slider("Wind Speed (m/s)", 0, 30, 10, layout3, "wind_v")
        self.create_slider("Wind Angle (°)", 0, 360, 90, layout3, "wind_a")
        self.create_slider("Arrow Spin (rad/s)", -200, 200, 0, layout3, "spin")
        control_layout.addWidget(group3)
        
        # Group 4: Launch Clearance (Tail Slap / Paradox)
        group4 = QGroupBox("Release Clearance (Tail Slap)")
        layout4 = QVBoxLayout(group4)
        self.create_slider("Tail Slap Vel Loss (%)", 0, 20, 0, layout4, "vloss")
        self.create_slider("Initial Pitch Offset (°)", -15, 15, 0, layout4, "p_off")
        self.create_slider("Initial Yaw Offset (°)", -15, 15, 0, layout4, "y_off")
        self.create_slider("Initial Pitch Kick (rad/s)", -50, 50, 0, layout4, "p_kick")
        self.create_slider("Initial Yaw Kick (rad/s)", -50, 50, 0, layout4, "y_kick")
        control_layout.addWidget(group4)
        
        control_layout.addStretch()
        
        # Plot Panel
        self.figure = Figure(figsize=(8, 8), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.ax_side = self.figure.add_subplot(311)
        self.ax_top = self.figure.add_subplot(312)
        self.ax_angle = self.figure.add_subplot(313)
        
        layout.addWidget(control_panel)
        layout.addWidget(self.canvas)
        
        self.update_simulation()
        
    def create_slider(self, label_text, min_val, max_val, default_val, parent_layout, key):
        row = QHBoxLayout()
        name_lbl = QLabel(label_text)
        name_lbl.setMinimumWidth(180)
        
        spin_box = QDoubleSpinBox()
        spin_box.setMinimumWidth(80)
        
        val_lbl = QLabel()
        val_lbl.setMinimumWidth(70)
        val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        
        slider = QSlider(Qt.Orientation.Horizontal)
        
        # Define specific bounds and formats
        if key in ["angle", "fletch", "foc", "p_off", "y_off", "vloss"]:
            scale = 20.0
            spin_box.setDecimals(2)
            spin_box.setSingleStep(0.5)
            formatter = lambda v: f"{v:.1f}"
        elif key == "mass":
            scale = 10.0
            spin_box.setDecimals(1)
            spin_box.setSingleStep(0.5)
            formatter = lambda v: f"g\n({v/3.75:.1f}돈)"
        else:
            scale = 1.0
            spin_box.setDecimals(1)
            spin_box.setSingleStep(1.0)
            formatter = lambda v: f"{v:.1f}"
            
        spin_box.setMinimum(float(min_val))
        spin_box.setMaximum(float(max_val))
        spin_box.setValue(float(default_val))
        
        slider.setMinimum(int(min_val * scale))
        slider.setMaximum(int(max_val * scale))
        slider.setValue(int(default_val * scale))
        val_lbl.setText(formatter(default_val))
        
        # Tooltip explanations
        tooltips = {
            "v0": "활을 떠나는 순간의 화살 초기 속도입니다. (일반 국궁/양궁: 50~70m/s)",
            "angle": "발사 상하 각도입니다. 포물선 궤적의 45도 근처에서 가장 멀리 날아갑니다.",
            "fletch": "마찰을 일으키는 깃(Fletching)의 총 표면적입니다. 클수록 항력이 커지지만 앞뒤 흔들림을 빠르게 제어합니다.",
            "foc": "화살 무게 중심이 정중앙에서 앞(촉)으로 쏠린 비율입니다. 10~15%가 일반적이며, 클수록 비행이 안정적입니다.",
            "mass": "화살 전체 무게입니다. 무거울수록 관성이 유지되어 바람의 방해(측풍)를 잘 뚫고 나갑니다.",
            "length": "화살 길이입니다. 길어질수록 회전 관성(MOI)이 커져 공중에서의 피치/요 텀블링이 깊고 천천히 일어납니다.",
            "wind_v": "주변에 균일하게 불어오는 바람의 세기(m/s)입니다.",
            "wind_a": "바람의 방향입니다. 0°는 순풍, 180°는 역풍, 90°는 우측에서 좌측으로 부는 측풍입니다.",
            "spin": "화살이 1초당 회전(Spin)하는 속도(rad/s)입니다. 회전은 자이로스코프 안정성과 마그누스 효과(변화구)를 만듭니다.",
            "cmag": "깃이 회전력을 양력으로 바꾸는 효율입니다. 수치가 클수록 활이 커브볼처럼 심하게 꺾여 나갑니다.",
            "vloss": "[출시 충격] 튜닝 불량. 화살 꼬리가 활대를 쳐서 운동 에너지를 빼앗겨버린 속도 감소 폭(%)입니다.",
            "p_off": "[출시 비틀림] 활을 떠날 때 화살의 앞코가 본래의 비행 궤적 경로보다 위/아래로 살짝 비틀어져 날아가는 에러 각도입니다.",
            "y_off": "[출시 비틀림] 화살의 앞코가 본래의 비행 경로보다 좌/우로 삐딱하게 날아가기 시작하는 에러 각도입니다.",
            "p_kick": "[테일 슬랩] 발사 시 활에 부딪혀 꼬리가 상하(Pitch)로 튕겨 오르며 강하게 요동치려 하는 텀블링(회전 관성)입니다.",
            "y_kick": "[테일 슬랩] 아처스 패독스 불량. 화살 꼬리가 활에 튕겨 좌우(Yaw)로 심하게 요동치려 하는 회전 관성입니다."
        }
        
        tt = tooltips.get(key, "")
        if tt:
            name_lbl.setToolTip(tt)
            slider.setToolTip(tt)
            spin_box.setToolTip(tt)
        
        def on_slider_change(val):
            real_val = val / scale
            spin_box.blockSignals(True)
            spin_box.setValue(real_val)
            spin_box.blockSignals(False)
            val_lbl.setText(formatter(real_val))
            self.update_simulation()
            
        def on_spin_change(val):
            slider.blockSignals(True)
            slider.setValue(int(val * scale))
            slider.blockSignals(False)
            val_lbl.setText(formatter(val))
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
        length_m = self.get_val("length") / 100.0
        foc = self.get_val("foc")
        fletch_m2 = self.get_val("fletch") / 10000.0
        wind_v = self.get_val("wind_v")
        wind_a = self.get_val("wind_a")
        spin = self.get_val("spin")
        
        vloss = self.get_val("vloss")
        p_off = self.get_val("p_off")
        y_off = self.get_val("y_off")
        p_kick = self.get_val("p_kick")
        y_kick = self.get_val("y_kick")
        
        res = simulate_6dof_flight(v0, angle, mass_kg, length_m, foc, fletch_m2, 
                                   wind_speed=wind_v, wind_angle_deg=wind_a, spin_rate=spin,
                                   v0_penalty_percent=vloss, pitch_offset_deg=p_off, 
                                   yaw_offset_deg=y_off, pitch_rate_kick=p_kick, yaw_rate_kick=y_kick)
        
        self.ax_side.clear()
        self.ax_top.clear()
        self.ax_angle.clear()
        
        if res:
            t, x, y, z, pitch, yaw = res
            
            # Side View
            self.ax_side.plot(x, z, 'b-', linewidth=2)
            self.ax_side.plot(x[-1], z[-1], 'ro')
            self.ax_side.text(x[-1], z[-1]+2, f"{x[-1]:.1f}m", ha='center', color='black', fontweight='bold', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
            self.ax_side.set_title("Arrow Trajectory (Side View)")
            self.ax_side.set_ylabel("Height Z (m)")
            self.ax_side.grid(True, linestyle="--", alpha=0.7)
            self.ax_side.set_ylim(bottom=0)
            
            # Top View
            self.ax_top.plot(x, y, 'g-', linewidth=2)
            self.ax_top.plot(x[-1], y[-1], 'ro')
            self.ax_top.text(x[-1], y[-1]+0.5, f"Drift: {y[-1]:.2f}m", ha='center', color='black', fontweight='bold', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
            self.ax_top.set_title("Arrow Drift (Top View)")
            self.ax_top.set_ylabel("Lateral Y (m)")
            self.ax_top.grid(True, linestyle="--", alpha=0.7)
            
            # Angle View
            self.ax_angle.plot(t, pitch, 'r-', linewidth=1.5, label="Pitch (Nose Up/Down)")
            self.ax_angle.plot(t, yaw, 'b--', linewidth=1.5, label="Yaw (Weathervane Drift)")
            self.ax_angle.set_title("6-DOF Rigid Body Orientation")
            self.ax_angle.set_xlabel("Flight Time (s)")
            self.ax_angle.set_ylabel("Angle (°)")
            self.ax_angle.grid(True, linestyle="--", alpha=0.7)
            self.ax_angle.legend()
            
        self.figure.tight_layout()
        self.canvas.draw()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FlightSimulationGUI6DOF()
    window.show()
    sys.exit(app.exec())
