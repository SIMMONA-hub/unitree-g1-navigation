import time
import sys
import os
import numpy as np
import mujoco
import mujoco.viewer
import torch

# --- Paths ---
LEGGED_GYM_ROOT = os.path.expanduser("~/unitree_workspace/unitree_rl_gym")
POLICY_PATH     = os.path.join(LEGGED_GYM_ROOT, "deploy/pre_train/g1/motion.pt")
SCENE_PATH      = os.path.join(LEGGED_GYM_ROOT, "resources/robots/g1_description/navigation_scene.xml")

# --- Config (from g1.yaml) ---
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
NUM_LIDAR_RAYS  = 32
LIDAR_MAX_RANGE = 5.0
# Box is 0.3m tall, center at z=0.15. Scan at z=0.15 relative to WORLD, not pelvis.
LIDAR_HEIGHT_WORLD = 0.15

# --- Navigation config ---
STOP_DISTANCE      = 0.5
MAX_FORWARD_SPEED  = 0.4
MAX_TURN_SPEED     = 0.3


def get_gravity_orientation(quaternion):
    qw, qx, qy, qz = quaternion
    return np.array([
        2*(-qz*qx + qw*qy),
        -2*(qz*qy + qw*qx),
        1 - 2*(qw*qw + qz*qz)
    ])


def pd_control(target_q, q, kp, target_dq, dq, kd):
    return (target_q - q)*kp + (target_dq - dq)*kd


def get_lidar_scan(model, data, num_rays=NUM_LIDAR_RAYS, max_range=LIDAR_MAX_RANGE):
    """
    Virtual 2D lidar via raycasting.
    Origin: robot x,y but at fixed world z = LIDAR_HEIGHT_WORLD (box center height).
    Rays are horizontal, so they will hit the box.
    """
    pelvis_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    pelvis_pos = data.xpos[pelvis_id].copy()
    pelvis_mat = data.xmat[pelvis_id].reshape(3, 3)

    # Use robot x,y but fixed world z at box height
    lidar_pos = np.array([pelvis_pos[0], pelvis_pos[1], LIDAR_HEIGHT_WORLD])

    angles = np.linspace(0, 2*np.pi, num_rays, endpoint=False)
    distances    = np.full(num_rays, max_range)
    hit_points   = np.zeros((num_rays, 3))
    hit_geom_ids = np.full(num_rays, -1, dtype=np.int32)

    for i, angle in enumerate(angles):
        # Rays in world frame: robot yaw determines forward direction
        local_dir = np.array([np.cos(angle), np.sin(angle), 0.0])
        world_dir = pelvis_mat @ local_dir
        world_dir[2] = 0.0  # force horizontal
        norm = np.linalg.norm(world_dir)
        if norm > 0:
            world_dir /= norm

        geom_id = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(model, data, lidar_pos, world_dir, None, 1, pelvis_id, geom_id)

        if dist >= 0:
            distances[i]    = min(dist, max_range)
            hit_points[i]   = lidar_pos + world_dir * distances[i]
            hit_geom_ids[i] = geom_id[0]

    return distances, angles, hit_points, hit_geom_ids


def detect_box(model, data):
    """
    Scan with lidar and find the target box by geom ID.
    Returns box center (x, y) in world frame, or None if not seen.
    """
    distances, angles, hit_points, hit_geom_ids = get_lidar_scan(model, data)

    box_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "box")
    box_hits = hit_points[hit_geom_ids == box_geom_id]

    if len(box_hits) == 0:
        return None

    # Average hit points to get box center
    box_pos = box_hits[:, :2].mean(axis=0)
    return box_pos


def compute_navigation_cmd(model, data, last_known_target):
    """
    Returns cmd, reached, last_known_target, status_string
    """
    # --- Detect box ---
    detected_pos = detect_box(model, data)
    if detected_pos is not None:
        last_known_target = detected_pos
        status = "DETECTED"
    else:
        status = "SEARCHING" if last_known_target is None else "LOST (last known)"

    # Never seen box -> spin to find it
    if last_known_target is None:
        vyaw = MAX_TURN_SPEED
        return np.array([0.0, 0.0, vyaw], dtype=np.float32), False, None, status

    target = last_known_target

    # --- Robot state ---
    pos_x, pos_y = data.qpos[0], data.qpos[1]
    quat = data.qpos[3:7]
    w, x, y, z = quat
    robot_yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))

    # --- Distance ---
    dx = target[0] - pos_x
    dy = target[1] - pos_y
    dist_to_target = np.sqrt(dx*dx + dy*dy)

    if dist_to_target < STOP_DISTANCE:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32), True, last_known_target, "REACHED"

    # --- Heading error ---
    desired_yaw = np.arctan2(dy, dx)
    yaw_error = desired_yaw - robot_yaw
    yaw_error = (yaw_error + np.pi) % (2*np.pi) - np.pi

    # --- Obstacle check (forward cone) ---
    distances, angles, _, hit_geom_ids = get_lidar_scan(model, data)
    forward_cone_mask = (angles < np.radians(30)) | (angles > np.radians(330))
    min_forward_dist  = distances[forward_cone_mask].min()

    box_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "box")

    if min_forward_dist < 0.6:
        # Check if obstacle ahead is the box itself
        forward_geoms = hit_geom_ids[forward_cone_mask]
        if box_geom_id in forward_geoms and dist_to_target < 0.8:
            # It's the box — slow approach
            vx   = 0.1
            vyaw = np.clip(yaw_error * 1.5, -MAX_TURN_SPEED, MAX_TURN_SPEED)
            return np.array([vx, 0.0, vyaw], dtype=np.float32), False, last_known_target, "APPROACHING"

        # Real obstacle — dodge
        left_mask   = (angles > np.radians(30))  & (angles < np.radians(150))
        right_mask  = (angles > np.radians(210)) & (angles < np.radians(330))
        left_clear  = distances[left_mask].min()
        right_clear = distances[right_mask].min()
        turn_sign   = 1.0 if left_clear > right_clear else -1.0
        vyaw = turn_sign * MAX_TURN_SPEED
        return np.array([0.1, 0.0, vyaw], dtype=np.float32), False, last_known_target, "DODGING"

    # --- Normal navigation ---
    if abs(yaw_error) > 0.3:
        vyaw = np.clip(yaw_error * 1.5, -MAX_TURN_SPEED, MAX_TURN_SPEED)
        vx   = 0.1
    else:
        vx   = min(MAX_FORWARD_SPEED, dist_to_target * 0.5)
        vyaw = np.clip(yaw_error * 1.5, -MAX_TURN_SPEED, MAX_TURN_SPEED)

    return np.array([vx, 0.0, vyaw], dtype=np.float32), False, last_known_target, status


def main():
    print("Loading model...")
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data  = mujoco.MjData(model)
    model.opt.timestep = SIMULATION_DT

    print("Loading RL policy...")
    policy = torch.jit.load(POLICY_PATH)
    policy.eval()

    action         = np.zeros(NUM_ACTIONS, dtype=np.float32)
    target_dof_pos = DEFAULT_ANGLES.copy()
    obs            = np.zeros(NUM_OBS, dtype=np.float32)
    cmd            = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    counter        = 0
    reached_target = False
    last_known_target = None

    print(f"Scene:  {SCENE_PATH}")
    print(f"Policy: {POLICY_PATH}")
    print(f"Lidar scan height: {LIDAR_HEIGHT_WORLD}m (world z)")
    print("Target: will be detected via lidar")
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
                    cmd, reached_target, last_known_target, nav_status = \
                        compute_navigation_cmd(model, data, last_known_target)

                # --- Build observation ---
                qj    = data.qpos[7:]
                dqj   = data.qvel[6:]
                quat  = data.qpos[3:7]
                omega = data.qvel[3:6]

                qj_scaled  = (qj - DEFAULT_ANGLES) * DOF_POS_SCALE
                dqj_scaled = dqj * DOF_VEL_SCALE
                gravity_orientation = get_gravity_orientation(quat)
                omega_scaled = omega * ANG_VEL_SCALE

                period    = 0.8
                count     = counter * SIMULATION_DT
                phase     = count % period / period
                sin_phase = np.sin(2*np.pi*phase)
                cos_phase = np.cos(2*np.pi*phase)

                obs[:3]                                = omega_scaled
                obs[3:6]                               = gravity_orientation
                obs[6:9]                               = cmd * CMD_SCALE
                obs[9:9+NUM_ACTIONS]                   = qj_scaled
                obs[9+NUM_ACTIONS:9+2*NUM_ACTIONS]     = dqj_scaled
                obs[9+2*NUM_ACTIONS:9+3*NUM_ACTIONS]   = action
                obs[9+3*NUM_ACTIONS:9+3*NUM_ACTIONS+2] = [sin_phase, cos_phase]

                with torch.no_grad():
                    obs_tensor = torch.from_numpy(obs).unsqueeze(0)
                    action = policy(obs_tensor).detach().numpy().squeeze()

                target_dof_pos = action * ACTION_SCALE + DEFAULT_ANGLES

                # --- Status print every 1 second ---
                elapsed = time.time() - start
                if int(elapsed) != int(elapsed - CONTROL_DECIMATION * SIMULATION_DT):
                    pos = data.qpos[:3]
                    if last_known_target is not None:
                        dist = np.sqrt((pos[0]-last_known_target[0])**2 + (pos[1]-last_known_target[1])**2)
                        target_str = f"({last_known_target[0]:+.2f},{last_known_target[1]:+.2f})"
                    else:
                        dist = -1.0
                        target_str = "(unknown)"
                    print(f"T:{elapsed:5.1f}s | pos:({pos[0]:+.2f},{pos[1]:+.2f},{pos[2]:+.2f}) "
                          f"| target:{target_str} | dist:{dist:.2f}m "
                          f"| cmd:[{cmd[0]:.2f},{cmd[1]:.2f},{cmd[2]:.2f}] "
                          f"| {nav_status}"
                          f"{'  *** REACHED ***' if reached_target else ''}")

            viewer.sync()

            time_until_next = model.opt.timestep - (time.time() - step_start)
            if time_until_next > 0:
                time.sleep(time_until_next)

    print("\nDone.")


if __name__ == "__main__":
    main()
