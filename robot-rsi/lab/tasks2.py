"""Four new unseen tasks for outer-loop experiment 2. Kept outside scorer.py so its fingerprint stays the same."""
import scorer as S
NEW = {
    "v1_smooth_load": S.T("Flat, smooth floor with low grip (friction 0.4). The robot carries 90 g of cargo. Servos: MG90S, 0.22 N·m.", {"body_len": 140, "body_w": 65, "thigh": 30, "shin": 35}, cargo=90, friction=0.4),
    "v2_slick_downhill": S.T("Downhill slope of 3 degrees, low grip (friction 0.35). Servos: MG90S, 0.22 N·m.", {"body_len": 90, "body_w": 55, "thigh": 40, "shin": 40, "hip_amp": 12}, slope=3, friction=0.35),
    "v3_loaded_uphill": S.T("Uphill slope of 2 degrees, normal grip (friction 0.5). The robot carries 40 g of cargo. Servos: MG90S, 0.22 N·m.", {"body_len": 115, "leg_x": 0.7, "thigh": 45, "shin": 40, "freq": 1.2}, slope=-2, friction=0.5, cargo=40),
    "v4_weak_load": S.T("Flat floor, good grip (friction 0.7). The robot carries 80 g of cargo. Weaker servos: SG90, 0.18 N·m.", {"body_len": 105, "body_w": 80, "thigh": 30, "shin": 30, "leg_t": 10}, "SG90", friction=0.7, cargo=80)}
S.TASKS.update(NEW)
