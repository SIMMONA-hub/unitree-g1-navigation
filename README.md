# Unitree G1 — Autonomous Navigation in MuJoCo Simulation

## Overview

This project demonstrates autonomous navigation of the Unitree G1 humanoid robot in a MuJoCo physics simulation. The robot uses a pre-trained reinforcement learning policy for stable bipedal walking and virtual lidar for obstacle detection and target localization.

## Description

### Simulator
- **Physics Engine**: MuJoCo 3.4.0
- **Robot Model**: Unitree G1 (12-DOF leg model, `g1_12dof.xml`)
- **Control**: Pre-trained RL policy running at 50 Hz with PD control for joint actuation
- **Perception**: Virtual lidar implemented via MuJoCo's `mj_ray` raycasting (32 rays, 360° coverage)

### Scene
- **Environment**: 4×4 meter room with 1-meter tall walls
- **Target**: Orange cube (0.3×0.3×0.3 m) placed at arbitrary position
- **Task**: Robot must autonomously detect and navigate to the cube, stopping within 0.5m

### Navigation Algorithm
1. **Target Detection**: Lidar scans at box height (z=0.15m), identifies box by geom ID
2. **Path Planning**: Proportional heading controller adjusts velocity commands based on target direction
3. **Obstacle Avoidance**: Forward cone monitoring (±30°) triggers dodging behavior when obstacles <0.6m detected
4. **Approach**: Slows down near target, distinguishes box from other obstacles

---

## Requirements

- **Operating System**: Ubuntu 24.04 (or compatible Linux)
- **Python**: 3.10
- **Dependencies**:
  - MuJoCo 3.4.0
  - PyTorch (for policy inference)
  - NumPy
  - unitree_sdk2_python
  - unitree_rl_gym (with pre-trained G1 policy)

---

## Installation

### 1. Clone this repository
```bash
git clone https://github.com/YOUR_USERNAME/unitree-g1-navigation.git
cd unitree-g1-navigation
```

### 2. Install Unitree RL Gym
```bash
cd ~
git clone https://github.com/unitreerobotics/unitree_rl_gym.git
cd unitree_rl_gym
```

### 3. Create Python virtual environment
```bash
python3.10 -m venv venv_310
source venv_310/bin/activate
```

### 4. Install dependencies
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install mujoco==3.4.0
pip install numpy pyyaml
```

### 5. Install Unitree SDK
```bash
cd ~
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
cd unitree_sdk2_python
pip install -e .
```

### 6. Copy scene and script to unitree_rl_gym
```bash
# Copy the scene file
cp ~/unitree-g1-navigation/scenes/navigation_scene.xml \
   ~/unitree_rl_gym/resources/robots/g1_description/

# Copy the navigation script
cp ~/unitree-g1-navigation/scripts/navigate_to_box.py ~/
```

---

## Usage

### Running the Simulation
```bash
cd ~
source unitree_rl_gym/venv_310/bin/activate  # or wherever you created venv
python navigate_to_box.py
```

The MuJoCo viewer will open. You should see:
- Robot standing in the center (0, 0)
- Orange cube at position (1.5, 1.0)
- Robot detecting the cube and walking toward it
- Terminal output showing position, distance, and navigation status every second

Press **ESC** to exit.

### Changing Target Position

To test navigation with different target positions:

**1. Edit the scene file:**
```bash
nano ~/unitree_rl_gym/resources/robots/g1_description/navigation_scene.xml
```

Find the line:
```xml
<body name="target_box" pos="1.5 1.0 0.15">
```

Change `x` and `y` values (keep `z=0.15`). Values must be in range `[-1.9, 1.9]` to stay within the room.

**2. No other changes needed** — the robot will autonomously detect the new position via lidar.

---

## Project Structure
```
unitree-g1-navigation/
├── README.md                      # This file
├── docs/
│   └── approach_description.md    # Detailed approach (Russian)
├── scenes/
│   └── navigation_scene.xml       # MuJoCo scene definition
├── scripts/
│   └── navigate_to_box.py         # Main navigation script
└── .gitignore
```

---

## Key Features

✅ **Fully Autonomous**: No hardcoded target position — robot uses lidar to find the box  
✅ **Obstacle Avoidance**: Detects and navigates around obstacles  
✅ **Robust Detection**: Distinguishes target box from walls and floor  
✅ **Stable Walking**: Uses pre-trained RL policy from Unitree  

---

## Troubleshooting

**Robot spins but doesn't find box:**
- Check that `navigation_scene.xml` is in the correct location
- Verify box geom name is exactly `"box"`
- Ensure lidar height matches box height (0.15m)

**Robot falls:**
- Verify the pre-trained policy file exists: `~/unitree_rl_gym/deploy/pre_train/g1/motion.pt`
- Check that `g1_12dof.xml` is in `~/unitree_rl_gym/resources/robots/g1_description/`

**Import errors:**
- Ensure virtual environment is activated: `source venv_310/bin/activate`
- Verify all dependencies installed: `pip list | grep -E "mujoco|torch"`

---

## License

This project uses Unitree's RL Gym and pre-trained policies. Please refer to their licensing terms.

---

## Citation

If you use this code, please cite:
- Unitree RL Gym: https://github.com/unitreerobotics/unitree_rl_gym
- MuJoCo: https://mujoco.org/

---

## Contact

For questions or issues, please open a GitHub issue.
