# Simulation 2. Finding the Hidden Red Cube

[中文](README.md) · [English](README_EN.md)

## 1. Objective

Use a DQN to control a UR5e robot arm, find the red cube among 90 green cubes, and place it in the blue tray. At the start of each episode, the red cube is hidden at random beneath at least three layers of green cubes. It is completely hidden from the overhead camera. The table has 24 placement slots for green cubes, and each episode allows up to 100 grasp attempts.

First train the course baseline from scratch. Then design your own reward function, train again from scratch, and compare how well the two policies find the red cube. The course provides the full DQN source code. You must train both the baseline weights and your own policy weights yourself.

---

## 2. Environment Setup

On Windows 10 or 11, open Anaconda PowerShell Prompt, change to this directory, and run the commands below. Training and the physics simulation run on the CPU. The live viewer requires OpenGL.

```powershell
conda env create -f environment.yml
conda activate air5058_simulation2
```

Each time you open a new terminal, change to this directory and reactivate `air5058_simulation2`.

### Main files

| File | Purpose |
| --- | --- |
| [my_policy/reward.py](my_policy/reward.py) | **Write your reward function here** to score the outcome of each grasp attempt. |
| [my_policy/policy.py](my_policy/policy.py) | Entry point for your DQN. It uses the baseline network by default. If you want to change the network, implement your version here. |
| [baseline/policy.py](baseline/policy.py), [baseline/reward.py](baseline/reward.py) | The course baseline's DQN network and learning algorithm, and its reference reward function. Use them to train the baseline and compare experiments. |
| [train.py](train.py), [validate.py](validate.py) | The first script trains a policy and saves its weights. The second loads the weights and runs the policy in the MuJoCo viewer. |
| [api.py](api.py), [environment.py](environment.py) | The first provides public parameters and the grasp-planning interface. The second generates observations, executes grasps, and determines the outcome of each episode. |

---

## 3. Assignment Workflow

### Step 1. Train and watch the baseline

The baseline DQN uses candidate features extracted from a single RGB-D frame, together with the robot state, to estimate a Q-value for each candidate. During training, it explores and updates the network using experience replay. During validation, it selects the available candidate with the highest Q-value. The baseline reward encourages the arm to remove green cubes from the top of the pile first. Once red becomes visible, the arm is rewarded for clearing nearby obstacles and then grasping the red cube when there is room for the gripper.

```powershell
python train.py --policy baseline --envs 8 --steps 300 --seed 0
python validate.py --episodes 3
```

Training produces `runs/baseline.pt`. The second command loads those weights and runs three episodes in the MuJoCo viewer.

### Step 2. Design your reward function

Edit `reward` in `my_policy/reward.py`. To compare reward functions, you can use the same baseline DQN. Consider how to reward the action that first reveals the red cube, how to reward delivery, and what reward to give an empty grasp or an action that takes a long time.

### Step 3. Retrain and compare results

```powershell
python train.py --policy my_policy --envs 8 --steps 300 --seed 0 --window
python validate.py --policy my_policy --weights runs/policy.pt --episodes 3
```

The training argument `--seed` controls network initialization and exploration. The red cube's hiding place is still chosen at random for each episode. Compare the policies over the same number of validation episodes. Record the delivery rate and, for each episode, the number of grasp attempts, simulated time, collisions, and empty grasps. The upper-left corner of the viewer displays **Time, Picks, Collisions, and Empty grasps**.

**Optimization tip.** To reduce the time further, try adjusting your strategy for moving green cubes to their designated placement slots.

---

## 4. Policy Interface

- **Observations and actions.** The policy can use RGB-D images from the single overhead camera, candidates derived from those images, and state information such as joint angles, gripper opening, and the number of free placement slots. For each scene, `act(obs)` returns the index of an available candidate, or `-1` if none is available. Candidates are renumbered after each grasp attempt.
- **Grasping and placement.** Once the policy selects an index, the framework matches the candidate pixel to a cube in MuJoCo. It uses the cube's actual pose to plan and execute the pick and placement with the public planner and executor.
- **Reward feedback.** `reward(before, actions, info, after)` returns one reward value per parallel scene. `info` reports whether the gripper grasped an object, whether a green cube was removed, whether red became visible for the first time, whether the red cube was delivered, and how long the action took. `outcome` distinguishes an empty grasp (`empty_grasp`) from a stop caused by a collision (`collision_stop`). See [api.py](api.py) for outcome names and public parameters.

---

## 5. Rules

1. **Move only one cube at a time. The arm must never scatter the pile.** Move the cubes individually to uncover the red cube gradually.
2. Your policy controls each grasp by returning a candidate index from the current frame through `act()`. **Do not modify or bypass the public planner, the executor, or the joint motion limits.** Each of the six UR5e joints has a maximum angular speed of **54°/s** and a maximum angular acceleration of **40°/s²**.
3. **Do not change any scene settings**, including the number of cubes, hiding places, camera, placement slots, tray, or physics parameters. Do not modify the public framework code. Your policy may use only the information and interfaces listed in Section 4. **It must not read internal simulator state, the red cube's ID, or scene seeds.** It must not access the network or read or write files outside this directory. Violations will be treated as cheating.
4. An episode ends if the red cube reaches the tray, a cube falls off the table, the red cube is placed outside the pile but misses the tray, no cubes are visible, or the grasp-attempt limit is reached. It also ends if all 24 slots are full and the red cube is out of sight, or if the policy attempts to grasp another green cube after all slots are full.
5. During official evaluation, a single decision taking more than 60 seconds, an action with an incorrect shape, or a program error results in 0 points for that batch of scenes.
6. The teaching assistants will load your `my_policy/` and weights into the original public framework for evaluation and review your submitted code.

---

## 6. Grading (100 Points Total)

**Completing the baseline earns 60 points.** To earn these 60 points, train the course baseline yourself from random initialization, complete validation using the resulting weights, and submit those weights along with a reproducible training command.

The remaining **40 points** take the criteria below into account. **The teaching assistants determine official grades using a common set of hidden scenes.** The detailed scoring formula is not public.

- Whether the red cube is found and placed in the tray.
- **Grasp attempts.** Fewer attempts earn a higher score.
- **Total time** (simulated time). Shorter times earn a higher score.
- **Gripper collisions with other cubes.** Fewer collisions earn a higher score.
- **Empty grasps.** The fewer times the gripper closes without holding a cube, the higher the score.
- Completeness of the submission, whether `commands.txt` runs exactly as written, and the quality of the report.

---

## 7. Common Commands

Activate the course environment and run these commands from the directory containing `train.py`. Train the corresponding policy before validating it.

| Task | Command | What it does |
| --- | --- | --- |
| Check the installation | `python train.py --policy baseline --envs 2 --steps 2 --out runs/smoke.pt` | Runs 2 scenes in parallel for just 2 rounds and saves the test weights separately. |
| Train the baseline from scratch | `python train.py --policy baseline` | Trains on 8 scenes for 300 rounds by default and saves to `runs/baseline.pt`. |
| Validate the baseline | `python validate.py --episodes 3` | Loads the baseline weights and runs 3 consecutive episodes in the viewer. |
| Train your policy from scratch | `python train.py --policy my_policy --window` | Uses your reward function, opens the training viewer, and saves to `runs/policy.pt`. |
| Resume training your policy | `python train.py --policy my_policy --weights runs/policy.pt --steps 100` | Loads the existing weights, trains for 100 more rounds, and updates the same file. |
| Validate your policy | `python validate.py --policy my_policy --episodes 3` | Loads `runs/policy.pt` and runs 3 consecutive episodes in the viewer. |

During training, press `v` to show or hide the viewer, `p` to pause or resume, and `q` to stop and save. **When recording the demo for submission, your validation command must include `--speed 1`.** You can also add `--exit-when-done` to close the viewer automatically after the last episode.

---

## 8. Submission

All three items below are required.

1. **Source archive (`.zip`).** Include the entire course directory with all code, the baseline weights you trained (`runs/baseline.pt`), the weights you trained with your own reward function (`runs/policy.pt`), and `commands.txt`. In `commands.txt`, record the commands for both training runs, including the random seed and all parameters, and the commands for opening the MuJoCo viewer. Leave out unrelated files such as `__pycache__`. **The teaching assistants will run the commands in `commands.txt` exactly as written, and commands that fail to run will incur a penalty.** Before submitting, run the full workflow once from a freshly extracted copy of your archive.
2. **English report (`report.pdf`).** The main text must contain at least **500 English words**. Briefly describe your method, **how you designed your reward function**, the hyperparameters, the training process, and the experimental results. Compare your results with the baseline and analyze at least one failure case.
3. **Demo video (`demo.mp4`).** **Record the entire episode at 1× speed and submit it at its original speed. No part of the video may be sped up during recording or editing.** Run `validate.py` with `--speed 1` and record one complete episode from start to finish. All four readouts in the upper-left corner of the viewer must be clearly visible.

Adapt this `commands.txt` template to the parameters you actually used.

```powershell
conda activate air5058_simulation2
python train.py --policy baseline --envs 8 --steps 300 --seed 0 --out runs/baseline.pt
python validate.py --policy baseline --weights runs/baseline.pt --episodes 1 --speed 1 --exit-when-done
python train.py --policy my_policy --envs 8 --steps 300 --seed 0 --out runs/policy.pt --window --show 8
python validate.py --policy my_policy --weights runs/policy.pt --episodes 1 --speed 1 --exit-when-done
```

**Your report, video, source archive, and weights must all correspond to the same version.**
