# Assignment: Mobile Manipulator Teleoperation (Mecanum + 6‑DOF Arm, Gazebo, ROS2 Jazzy)

---

## Replace These Placeholders (One-Time Setup)

Use these placeholders everywhere until real names are known.

### Frames

* `<BASE_FRAME>` = `base_link`
* `<EE_FRAME>` = `ee_link`
* `<TCP_FRAME>` = `tcp_link`

### Wheel joints (order matters)

* `<WHEEL_FL_JOINT>` = front-left wheel joint
* `<WHEEL_FR_JOINT>` = front-right wheel joint
* `<WHEEL_RL_JOINT>` = rear-left wheel joint
* `<WHEEL_RR_JOINT>` = rear-right wheel joint

### Arm joints

* `<J1>` … `<J6>` = 6 arm joint names (base → wrist)

### Controllers

* `<WHEEL_CONTROLLER>` = wheel velocity controller name
* `<ARM_TRAJ_CONTROLLER>` = arm trajectory controller name

### UI topics

* `/ui/enable` → `std_msgs/Bool`
* `/ui/wheels` → `std_msgs/Float32MultiArray` (length 4, rad/s)
* `/ui/arm_joints` → `std_msgs/Float32MultiArray` (length 6, rad)

---

## Goal (Definition of Done)

* Control a **mecanum mobile base** via **4 direct wheel velocity inputs**
* Control a **6‑DOF robot arm** via **FK joint sliders**
* Use a **PyQt UI** with 10 inputs (4 wheels + 6 joints)
* Run fully in **Gazebo simulation** with ros2_control

Success criteria:

* Wheels respond instantly to UI sliders
* Arm moves smoothly to joint targets
* Deadman/enable switch stops all motion immediately

---

## System Architecture (High Level)

**PyQt UI (publisher only)**

* Publishes wheel and arm commands
* No robot logic inside UI

**UI Bridge Node (ROS2 Python)**

* Subscribes to UI topics
* Applies limits + watchdog
* Publishes commands to ros2_control controllers

**Gazebo + ros2_control**

* Wheel joints: velocity interface
* Arm joints: JointTrajectoryController

---

## PHASE 0 — Repository Setup (1–2 hours)

### Task 0.1: Create packages

Create these ROS2 packages:

1. `mobile_manipulator_bringup`
2. `mobile_manipulator_ui`
3. `mobile_manipulator_ui_bridge`

**Deliverable:** Packages exist and build.

### Task 0.2: Documentation

Create:

* `docs/ui_interface.md`
* `docs/joints_and_controllers.md`

List all placeholders and conventions.

---

## PHASE 1 — Gazebo + ros2_control Bringup (½ day)

### Task 1.1: Wheel joint interfaces

* Ensure all 4 wheel joints expose **velocity interfaces**
* Confirm joints appear in `/joint_states`

**Acceptance check**

* Publishing velocity commands moves wheels in Gazebo

### Task 1.2: Wheel controller

* Configure `<WHEEL_CONTROLLER>` controlling 4 wheel joints
* Interface type: velocity

**Deliverable:** wheel controller active

### Task 1.3: Arm controller

* Configure `<ARM_TRAJ_CONTROLLER>`
* Type: `joint_trajectory_controller/JointTrajectoryController`
* Joints: `<J1>` … `<J6>`

**Acceptance check**

* Sending a JointTrajectory moves the arm

---

## PHASE 2 — PyQt UI (10 Inputs) (½–1 day)

### Task 2.1: UI layout

Create a PyQt window with:

* Enable / Deadman checkbox
* 4 sliders: wheel velocities (rad/s)
* 6 sliders: arm joint angles (rad)
* STOP ALL button

### Task 2.2: UI publishers

Publish at ~20–50 Hz:

* `/ui/enable`
* `/ui/wheels` (length 4)
* `/ui/arm_joints` (length 6)

**Deliverable:** `mobile_manipulator_ui` runnable node

---

## PHASE 3 — UI Bridge Node (Core Logic) (1 day)

### Task 3.1: Subscriptions

Subscribe to:

* `/ui/enable`
* `/ui/wheels`
* `/ui/arm_joints`

### Task 3.2: Safety logic

Implement:

* Deadman: if enable=false → stop everything
* Watchdog: if UI silent > 0.3 s → stop wheels
* Clamp wheel speeds and joint limits

### Task 3.3: Wheel command output

Publish to:

* `/<WHEEL_CONTROLLER>/commands`
* Message: `Float64MultiArray` length 4

Order:
`[FL, FR, RL, RR]`

### Task 3.4: Arm FK command output

Publish:

* `JointTrajectory` to `/<ARM_TRAJ_CONTROLLER>/joint_trajectory`
* Single point, `time_from_start ≈ 0.3 s`

**Deliverable:** `mobile_manipulator_ui_bridge` node

---

## PHASE 4 — Integration Launch (½ day)

### Task 4.1: Master launch file

Create `mobile_manipulator_teleop.launch.py` that launches:

* Gazebo simulation
* ros2_control + controllers
* UI bridge node
* (Optional) PyQt UI

**Deliverable:** One command starts full system

---

## PHASE 5 — Testing & Validation (½ day)

### Task 5.1: Wheel tests

* Test forward/backward motion
* Test sideways motion (mecanum)
* Test rotation

### Task 5.2: Arm FK tests

* Move each joint independently
* Move multiple joints together

### Task 5.3: Safety tests

* Disable UI → robot stops immediately
* Kill UI → watchdog stops wheels

**Deliverable:** `docs/test_report.md`

---

## Final Acceptance Test

1. Launch Gazebo + teleop system
2. Enable UI
3. Drive mecanum base with wheel sliders
4. Move arm joints with FK sliders
5. Press STOP ALL → everything stops

---

## Notes & Extensions

* Later you can add a mode switch: wheel‑direct vs (vx, vy, wz)
* Same UI bridge can be reused on real hardware
* PyQt UI can later be replaced by Foxglove or web UI without changing controllers
