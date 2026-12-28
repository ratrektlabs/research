"""Four new unseen tasks for outer-loop experiment 4. Kept outside scorer.py so its fingerprint stays the same."""
import scorer as S
NEW = {
    "x1_mid_load": S.T("Flat floor, normal grip (friction 0.55). The robot carries 75 g of cargo. Servos: MG90S, 0.22 N·m.", {"body_len": 120, "body_w": 60, "thigh": 40, "shin": 30, "freq": 1.1}, cargo=75, friction=0.55),
    "x2_smooth_uphill": S.T("Uphill slope of 2.5 degrees, low grip (friction 0.45). Servos: MG90S, 0.22 N·m.", {"body_len": 85, "body_w": 70, "thigh": 30, "shin": 35, "hip_amp": 12}, slope=-2.5, friction=0.45),
    "x3_loaded_downhill": S.T("Downhill slope of 3.5 degrees, good grip (friction 0.65). The robot carries 50 g of cargo. Servos: MG90S, 0.22 N·m.", {"body_len": 145, "body_w": 80, "leg_x": 0.7, "thigh": 35, "shin": 45}, slope=3.5, friction=0.65, cargo=50),
    "x4_weak_smooth": S.T("Flat, smooth floor with low grip (friction 0.3). Weaker servos: SG90, 0.18 N·m.", {"body_len": 110, "body_w": 50, "thigh": 45, "shin": 45, "freq": 0.9}, "SG90", friction=0.3)}
S.TASKS.update(NEW)
