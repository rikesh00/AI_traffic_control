from control_sim.fixed_baseline import FixedBaselineController

controller = FixedBaselineController()
last = None

for second in range(140):
    decision = controller.update(1.0)
    current = (decision["active_lane"], decision["phase"])
    if current != last:
        print(f"t={second:3d}s  lane {current[0]}  {current[1]}")
        last = current