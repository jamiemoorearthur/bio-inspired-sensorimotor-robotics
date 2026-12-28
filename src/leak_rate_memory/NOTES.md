
## Automatic demo objective adjustment
The initial automatic-demo objective used DEMO_PROGRESS_WEIGHT=5.0 and had no motor-activity bonus. The first measured Ant policy produced mean_squared_action=0.0, so the policy remained stationary. For the demo only, DEMO_PROGRESS_WEIGHT was changed to 100.0 and DEMO_ACTION_BONUS=3000.0 was added. This encourages active motor output and forward displacement; the recorded Ant baseline traveled -0.811 m, so forward direction is not guaranteed. Both policies still receive robot observations only.

Visualization dependency: pillow==11.3.0 (installed version 11.3.0). It is pinned in requirements.txt and used to generate the PNG training summary.

## Ant baseline visualization optimization
The no-recording `visualize_esn.py` path compares Ant reservoir sizes in `ANT_VISUAL_RESERVOIR_SIZES`, selecting each readout by forward displacement on the even baseline at the fixed training seed. Each size gets the same candidate budgets from `ANT_VISUAL_TRAIN_STAGES`. It prints the comparison and the selected 100-unit configuration before opening the viewer. This is specific to interactive baseline inspection; it does not change the automatic video demo or paired benchmark objective, and no held-out terrain is used for selection.
