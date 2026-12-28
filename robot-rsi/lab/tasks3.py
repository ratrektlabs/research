"""Four new unseen tasks for outer-loop experiment 3. Kept outside scorer.py so its fingerprint stays the same."""
import scorer as S
NEW = {
    "w1_heavy_flat": S.T("Flat floor, medium grip (friction 0.5). The robot carries 100 g of cargo. Servos: MG90S, 0.22 N·m.", {"body_len": 100, "body_w": 75, "thigh": 35, "shin": 25, "leg_t": 9}, cargo=100, friction=0.5),
    "w2_uphill": S.T("Uphill slope of 3.5 degrees, good grip (friction 0.7). Servos: MG90S, 0.22 N·m.", {"body_len": 125, "leg_x": 0.65, "thigh": 35, "shin": 45, "freq": 0.9}, slope=-3.5, friction=0.7),
    "w3_weak_downhill": S.T("Downhill slope of 4 degrees, normal grip (friction 0.55). Weaker servos: SG90, 0.18 N·m.", {"body_len": 95, "body_w": 60, "thigh": 45, "shin": 30, "hip_amp": 10}, "SG90", slope=4, friction=0.55),
    "w4_slick_load": S.T("Flat, very smooth floor (friction 0.25). The robot carries 30 g of cargo. Servos: MG90S, 0.22 N·m.", {"body_len": 135, "body_w": 55, "thigh": 25, "shin": 40, "freq": 1.3}, cargo=30, friction=0.25)}
S.TASKS.update(NEW)
