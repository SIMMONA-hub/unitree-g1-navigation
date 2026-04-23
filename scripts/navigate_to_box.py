import time
import sys
import os
import csv
import numpy as np
import mujoco
import mujoco.viewer
import torch

# --- Paths ---
LEGGED_GYM_ROOT = os.path.expanduser("~/unitree_rl_gym")
POLICY_PATH     = os.path.join(LEGGED_GYM_ROOT, "deploy/pre_train/g1/motion.pt")
SCENE_PATH      = os.path.join(LEGGED_GYM_ROOT, "resources/robots/g1_description/navigation_scene.xml")

# --- Config ---
SIMULATION_DT      = 0.002
CONTROL_DECIMATION = 10

KPS = np.array([100,100,100,150,40,40, 100,100,100,150,40,40], dtype=np.float32)
KDS = np.array([2,  2,  2,  4,  2, 2,  2,  2,  2,  4,  2, 2],  dtype=np.float32)
DEFAULT_ANGLES = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
                           -0.1, 0.0, 0.0, 0.3, -0.2, 0.0], dtype=np.float32)

ANG_VEL_SCALE  = 0.25
DOF_POS_SCALE  = 1.0
DOF_VEL_SCALE  = 0.05
ACTION_SCALE   = 0.25
CMD_SCALE      = np.array([2.0, 2.0, 0.25], dtype=np.float32)
NUM_ACTIONS    = 12
NUM_OBS        = 47

# --- Lidar config ---
NUM_LIDAR_RAYS     = 32
LIDAR_MAX_RANGE    = 5.0
LIDAR_HEIGHT_WORLD = 0.15

# --- Navigation config ---
STOP_DISTANCE     = 0.5
MAX_FORWARD_SPEED = 0.4
MAX_TURN_SPEED    = 0.3

# --- Random box config ---
BOX_MIN = -1.5
BOX_MAX =  1.5
BOX_MIN_DIST_FROM_ROBOT = 0.8

# --- Data collection ---
CSV_FILE = os.path.expanduser("~/experiment_results.csv")


def random_box_position():
    """Generate random (x, y) for box, not too close to robot start (0,0)."""
    while True:
        x = np.random.uniform(BOX_MIN, BOX_MAX)
        y = np.random.uniform(BOX_MIN, BOX_MAX)
        if np.sqrt(x**2 + y**2) >= BOX_MIN_DIST_FROM_ROBOT:
            return x, y


def set_box_position(model, data, x, y, z=0.15):
    """Move the target box to (x, y, z)."""
    box_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_box")
    if box_body_id == -1:
        print("WARNING: 'target_box' body not found!")
        return
    mocap_id = model.body_mocapid[box_body_id]
    if mocap_id >= 0:
        data.mocap_pos[mocap_id] = [x, y, z]
    else:
        jnt_start = model.body_jntadr[box_body_id]
        jnt_num   = model.body_jntnum[box_body_id]
        if jnt_num > 0:
            qpos_id = model.jnt_qposadr[jnt_start]
            data.qpos[qpos_id:qpos_id+3] = [x, y, z]
        else:
            print("WARNING: Cannot move box - no free joint or mocap.")


def init_csv():
    file_exists = os.path.exists(CSV_FILE)
    with open(CSV_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                'trial_id', 'box_x', 'box_y', 'box_dist_from_start',
                'success', 'time_to_detect_box_s', 'time_to_reach_box_s',
                'total_time_s', 'final_distance_m', 'stopping_error_m',
                'detection_lost_count', 'dodge_count', 'failure_reason'
            ])
    with open(CSV_FILE, 'r') as f:
        return max(0, sum(1 for _ in f) - 1)


def save_trial(trial_data):
    with open(CSV_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(list(trial_data.values()))
    print(f"\n{'='*55}")
    print(f"  Trial #{trial_data['trial_id']} saved!")
    print(f"  Box position:    ({trial_data['box_x']:.2f}, {trial_data['box_y']:.2f})")
    print(f"  Success:         {trial_data['success']}")
    print(f"  Time to detect:  {trial_data['time_to_detect_box_s']} s")
    print(f"  Total time:      {trial_data['total_time_s']} s")
    print(f"  Final distance:  {trial_data['final_distance_m']} m")
    print(f"  Stopping error:  {trial_data['stopping_error_m']} m")
    print(f"  Lost count:      {trial_data['detection_lost_count']}")
    print(f"  Dodges:          {trial_data['dodge_count']}")
    if not trial_data['success']:
        print(f"  Failure:         {trial_data['failure_reason']}")
    print(f"{'='*55}\n")


def get_gravity_orientation(quaternion):
    qw, qx, qy, qz = quaternion
    return np.array([
        2*(-qz*qx + qw*qy),
        -2*(qz*qy + qw*qx),
        1 - 2*(qw*qw + qz*qz)
    ])


def pd_control(target_q, q, kp, target_dq, dq, kd):
    return (target_q - q)*kp + (target_dq - dq)*kd


def get_lidar_scan(model, data):
    pelvis_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    pelvis_pos = data.xpos[pelvis_id].copy()
    pelvis_mat = data.xmat[pelvis_id].reshape(3, 3)
    lidar_pos  = np.array([pelvis_pos[0], pelvis_pos[1], LIDAR_HEIGHT_WORLD])

    angles       = np.linspace(0, 2*np.pi, NUM_LIDAR_RAYS, endpoint=False)
    distances    = np.full(NUM_LIDAR_RAYS, LIDAR_MAX_RANGE)
    hit_points   = np.zeros((NUM_LIDAR_RAYS, 3))
    hit_geom_ids = np.full(NUM_LIDAR_RAYS, -1, dtype=np.int32)

    for i, angle in enumerate(angles):
        local_dir = np.array([np.cos(angle), np.sin(angle), 0.0])
        world_dir = pelvis_mat @ local_dir
        world_dir[2] = 0.0
        norm = np.linalg.norm(world_dir)
        if norm > 0:
            world_dir /= norm
        geom_id = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(model, data, lidar_pos, world_dir, None, 1, pelvis_id, geom_id)
        if dist >= 0:
            distances[i]    = min(dist, LIDAR_MAX_RANGE)
            hit_points[i]   = lidar_pos + world_dir * distances[i]
            hit_geom_ids[i] = geom_id[0]

    return distances, angles, hit_points, hit_geom_ids


def detect_box(model, data):
    _, _, hit_points, hit_geom_ids = get_lidar_scan(model, data)
    box_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "box")
    box_hits    = hit_points[hit_geom_ids == box_geom_id]
    if len(box_hits) == 0:
        return None
    return box_hits[:, :2].mean(axis=0)


def compute_navigation_cmd(model, data, last_known_target):
    detected_pos = detect_box(model, data)
    if detected_pos is not None:
        last_known_target = detected_pos
        status = "DETECTED"
    else:
        status = "SEARCHING" if last_known_target is None else "LOST (last known)"

    if last_known_target is None:
        return np.array([0.0, 0.0, MAX_TURN_SPEED], dtype=np.float32), False, None, status, False

    pos_x, pos_y = data.qpos[0], data.qpos[1]
    w, x, y, z   = data.qpos[3:7]
    robot_yaw     = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    dx = last_known_target[0] - pos_x
    dy = last_known_target[1] - pos_y
    dist_to_target = np.sqrt(dx**2 + dy**2)

    if dist_to_target < STOP_DISTANCE:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32), True, last_known_target, "REACHED", False

    yaw_error = (np.arctan2(dy, dx) - robot_yaw + np.pi) % (2*np.pi) - np.pi

    distances, angles, _, hit_geom_ids = get_lidar_scan(model, data)
    forward_mask     = (angles < np.radians(30)) | (angles > np.radians(330))
    min_forward_dist = distances[forward_mask].min()
    box_geom_id      = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "box")

    if min_forward_dist < 0.6:
        if box_geom_id in hit_geom_ids[forward_mask] and dist_to_target < 0.8:
            vyaw = np.clip(yaw_error * 1.5, -MAX_TURN_SPEED, MAX_TURN_SPEED)
            return np.array([0.1, 0.0, vyaw], dtype=np.float32), False, last_known_target, "APPROACHING", False
        left_clear  = distances[(angles > np.radians(30))  & (angles < np.radians(150))].min()
        right_clear = distances[(angles > np.radians(210)) & (angles < np.radians(330))].min()
        turn_sign   = 1.0 if left_clear > right_clear else -1.0
        return np.array([0.1, 0.0, turn_sign * MAX_TURN_SPEED], dtype=np.float32), False, last_known_target, "DODGING", True

    if abs(yaw_error) > 0.3:
        vx, vyaw = 0.1, np.clip(yaw_error * 1.5, -MAX_TURN_SPEED, MAX_TURN_SPEED)
    else:
        vx   = min(MAX_FORWARD_SPEED, dist_to_target * 0.5)
        vyaw = np.clip(yaw_error * 1.5, -MAX_TURN_SPEED, MAX_TURN_SPEED)

    return np.array([vx, 0.0, vyaw], dtype=np.float32), False, last_known_target, status, False


def main():
    box_x, box_y = random_box_position()
    box_dist     = round(np.sqrt(box_x**2 + box_y**2), 3)
    trial_id     = init_csv() + 1

    trial_data = {
        'trial_id': trial_id,
        'box_x': round(box_x, 3),
        'box_y': round(box_y, 3),
        'box_dist_from_start': box_dist,
        'success': False,
        'time_to_detect_box_s': None,
        'time_to_reach_box_s': None,
        'total_time_s': None,
        'final_distance_m': None,
        'stopping_error_m': None,
        'detection_lost_count': 0,
        'dodge_count': 0,
        'failure_reason': 'timeout_or_exit'
    }

    print(f"\n{'='*55}")
    print(f"  Trial #{trial_id}  |  Box at ({box_x:.2f}, {box_y:.2f})  dist={box_dist}m")
    print(f"{'='*55}\n")

    print("Loading model...")
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data  = mujoco.MjData(model)
    model.opt.timestep = SIMULATION_DT

    mujoco.mj_forward(model, data)
    set_box_position(model, data, box_x, box_y)
    mujoco.mj_forward(model, data)

    print("Loading RL policy...")
    policy = torch.jit.load(POLICY_PATH)
    policy.eval()

    action            = np.zeros(NUM_ACTIONS, dtype=np.float32)
    target_dof_pos    = DEFAULT_ANGLES.copy()
    obs               = np.zeros(NUM_OBS, dtype=np.float32)
    cmd               = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    counter           = 0
    reached_target    = False
    last_known_target = None
    nav_status        = "SEARCHING"
    start_time        = time.time()
    box_detected_time = None
    prev_status       = None
    data_saved        = False

    print("Launching viewer... (ESC to exit)\n")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        start = time.time()

        while viewer.is_running():
            step_start = time.time()

            tau = pd_control(target_dof_pos, data.qpos[7:], KPS,
                             np.zeros(NUM_ACTIONS), data.qvel[6:], KDS)
            data.ctrl[:] = tau
            mujoco.mj_step(model, data)

            counter += 1
            if counter % CONTROL_DECIMATION == 0:

                if not reached_target:
                    cmd, reached_target, last_known_target, nav_status, is_dodging = \
                        compute_navigation_cmd(model, data, last_known_target)

                    if nav_status == "DETECTED" and box_detected_time is None:
                        box_detected_time = time.time()
                        trial_data['time_to_detect_box_s'] = round(box_detected_time - start_time, 2)

                    if prev_status == "DETECTED" and nav_status == "LOST (last known)":
                        trial_data['detection_lost_count'] += 1

                    if is_dodging and prev_status != "DODGING":
                        trial_data['dodge_count'] += 1

                    prev_status = nav_status

                    # Robot fell
                    if data.qpos[2] < 0.3 and not data_saved:
                        trial_data['failure_reason'] = 'robot_fell'
                        trial_data['total_time_s']   = round(time.time() - start_time, 2)
                        if last_known_target is not None:
                            pos  = data.qpos[:2]
                            d    = np.sqrt((pos[0]-last_known_target[0])**2 + (pos[1]-last_known_target[1])**2)
                            trial_data['final_distance_m'] = round(float(d), 3)
                            trial_data['stopping_error_m'] = round(abs(float(d) - STOP_DISTANCE), 3)
                        save_trial(trial_data)
                        data_saved = True
                        break

                    # Success
                    if reached_target and not data_saved:
                        elapsed = time.time() - start_time
                        trial_data['success']      = True
                        trial_data['total_time_s'] = round(elapsed, 2)
                        if box_detected_time:
                            trial_data['time_to_reach_box_s'] = round(elapsed - (box_detected_time - start_time), 2)
                        if last_known_target is not None:
                            pos  = data.qpos[:2]
                            d    = np.sqrt((pos[0]-last_known_target[0])**2 + (pos[1]-last_known_target[1])**2)
                            trial_data['final_distance_m'] = round(float(d), 3)
                            trial_data['stopping_error_m'] = round(abs(float(d) - STOP_DISTANCE), 3)
                        trial_data['failure_reason'] = 'none'
                        save_trial(trial_data)
                        data_saved = True

                # Build observation
                qj    = data.qpos[7:]
                dqj   = data.qvel[6:]
                quat  = data.qpos[3:7]
                omega = data.qvel[3:6]

                obs[:3]                                = omega * ANG_VEL_SCALE
                obs[3:6]                               = get_gravity_orientation(quat)
                obs[6:9]                               = cmd * CMD_SCALE
                obs[9:9+NUM_ACTIONS]                   = (qj - DEFAULT_ANGLES) * DOF_POS_SCALE
                obs[9+NUM_ACTIONS:9+2*NUM_ACTIONS]     = dqj * DOF_VEL_SCALE
                obs[9+2*NUM_ACTIONS:9+3*NUM_ACTIONS]   = action
                phase = (counter * SIMULATION_DT) % 0.8 / 0.8
                obs[9+3*NUM_ACTIONS:9+3*NUM_ACTIONS+2] = [np.sin(2*np.pi*phase), np.cos(2*np.pi*phase)]

                with torch.no_grad():
                    action = policy(torch.from_numpy(obs).unsqueeze(0)).detach().numpy().squeeze()

                target_dof_pos = action * ACTION_SCALE + DEFAULT_ANGLES

                elapsed = time.time() - start
                if int(elapsed) != int(elapsed - CONTROL_DECIMATION * SIMULATION_DT):
                    pos = data.qpos[:3]
                    if last_known_target is not None:
                        d          = np.sqrt((pos[0]-last_known_target[0])**2 + (pos[1]-last_known_target[1])**2)
                        target_str = f"({last_known_target[0]:+.2f},{last_known_target[1]:+.2f})"
                    else:
                        d, target_str = -1.0, "(unknown)"
                    print(f"T:{elapsed:5.1f}s | pos:({pos[0]:+.2f},{pos[1]:+.2f},{pos[2]:+.2f}) "
                          f"| target:{target_str} | dist:{d:.2f}m | {nav_status}"
                          f"{'  *** REACHED ***' if reached_target else ''}")

            viewer.sync()
            time_until_next = model.opt.timestep - (time.time() - step_start)
            if time_until_next > 0:
                time.sleep(time_until_next)

    if not data_saved:
        trial_data['total_time_s'] = round(time.time() - start_time, 2)
        if last_known_target is not None:
            pos  = data.qpos[:2]
            d    = np.sqrt((pos[0]-last_known_target[0])**2 + (pos[1]-last_known_target[1])**2)
            trial_data['final_distance_m'] = round(float(d), 3)
            trial_data['stopping_error_m'] = round(abs(float(d) - STOP_DISTANCE), 3)
        save_trial(trial_data)

    print("\nDone.")


if __name__ == "__main__":
    main()