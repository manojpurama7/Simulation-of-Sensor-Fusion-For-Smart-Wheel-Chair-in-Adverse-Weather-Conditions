"""Columns of the result files written by evaluation_node (and by offline_demo.py --paired).

    summary.csv   one row per run
    maps.csv      one row per run and map (all maps scored on the same frames)

No ROS imports, so the offline tools can write the same format.
"""

SUMMARY_FIELDS = [
    "run_id", "scenario", "mode", "fog_level", "alpha", "seed", "outcome", "reached_goal",
    "collision_free_success", "time_to_goal_s", "path_length_m", "straight_line_m", "spl",
    "collisions", "collided_with", "min_clearance_m", "mean_speed_mps", "standstill_s",
    "precision", "recall", "f1", "accuracy", "tp_recall", "fn", "tp_precision", "fp", "tn",
    "fp_free", "eval_frames", "false_block_fraction", "mean_first_detection_m", "first_detection",
    "nav_retries", "wall_time",
    # map error, fog estimate and computing time
    "map_rmse_m", "map_mean_err_m", "visibility_m", "alpha_est_mean", "alpha_est_rmse",
    "visibility_est_m", "fusion_scan_ms_mean", "fusion_scan_ms_max", "n_maps", "sim_time_s",
    # speed governor (new columns go at the end, so older result files stay readable)
    "slowed_s"]

MAPS_FIELDS = [
    "run_id", "scenario", "mode", "driven_by", "fog_level", "alpha", "seed", "outcome", "reached_goal",
    "collision_free_success", "precision", "recall", "f1", "accuracy", "tp_recall", "fn",
    "tp_precision", "fp", "tn", "fp_free", "map_rmse_m", "map_mean_err_m", "eval_frames",
    "false_block_fraction", "mean_first_detection_m", "first_detection", "lidar_ms_mean",
    "radar_ms_mean", "wall_time"]
