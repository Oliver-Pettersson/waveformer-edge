# Case Study: Closed-Loop 17-DOF ORCA Hand V2.1 Control on Raspberry Pi 5

As part of the **ETH Robotics Club HRI** project, `WaveFormer-Edge` was integrated into our production ROS 2 Jazzy robotic-hand stack (`hri_deployment`) to drive a **tendon-driven 17-DOF ORCA Hand V2.1** wirelessly from a **Thalmic Myo armband**.

This document summarizes how the model's outputs bridge into real physical hardware — kept separate from the core `waveformer_edge` package so researchers can study and reproduce the model without ROS 2, Bluetooth, or robotics dependencies.

**Live demo video:** [WaveFormer-Edge running live on the ORCA Hand V2.1 (YouTube)](https://www.youtube.com/watch?v=kL7VsRMthss)

---

## System Architecture

```text
  Thalmic Myo Armband (8-ch raw int8 @ 200 Hz, IMU disabled)
          │  BLE (tuned LE interval: 7.5–11.25 ms, latency=0)
          ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Raspberry Pi 5 (4 GB, Ubuntu 24.04 aarch64, ROS 2 Jazzy, Headless) │
  │                                                                     │
  │  emg_driver (singleton fcntl.flock) ──► /emg_raw (200 Hz)           │
  │       │                                                             │
  │       ├──► hand_waveformer/emg_decoder                              │
  │       │       WaveFormer-Edge INT8 ONNX (0.96 MB, 2 threads)        │
  │       │       Dual-window Rest Gate + 160-d User Calibration        │
  │       │       ──► /grip_prediction @ 40 Hz (3.9–4.6 ms/step)        │
  │       │                                                             │
  │       ├──► hand_ros/hand_controller                                 │
  │       │       Per-grip confidence & confirmation gating             │
  │       │       Two-phase GripSequencer (fingers before thumb)        │
  │       │       ──► /hand_joint_targets @ 50 Hz                       │
  │       │                                                             │
  │       ├──► hand_ros/orca_driver ──► USB Serial ──► ORCA Hand V2.1   │
  │       │       17 Dynamixel motors, ROM clamping, 70°C cutoff        │
  │       │       ──► /joint_states, /servo_status @ 25 Hz              │
  │       │                                                             │
  │       └──► calibration_webapp (headless :8000 HTTP + WS stream)     │
  └──────────────────────────┬──────────────────────────────────────────┘
                             │ Wi-Fi Hotspot (HTTP REST + 25 Hz WebSocket)
                             ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Operator Laptop (React 19 + FastAPI + MuJoCo/Viser 3D ORCA Hand V2) │
  │  • Guided 6-class Myo calibration with 3D target pose reference     │
  │  • Live 8-ch raw + RMS envelope plots (60 fps <canvas>)             │
  │  • Real-time pose probabilities, threshold bars & inline tuning     │
  │  • Live/Sim 17-joint Pose Tuner forwarding to Pi + YAML persistence │
  │  • 17-servo temperature pill & breakdown popover (cutoff 70°C)      │
  └─────────────────────────────────────────────────────────────────────┘
```

---

## Gesture-to-Grip Mapping & Hardware Safety Gating

Rather than feeding raw `argmax` predictions directly to 17 tendon motors, `hand_controller` enforces per-grip confidence thresholds and consecutive-frame confirmation counts tuned from live user sessions:

| WaveFormer Class | ORCA Grip | Wrist Angle | `min_confidence` | `confirm_count` (@ 40 Hz) | Hardware Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Relax` | `rest` | `0°` | `0.30` | `2` (`50 ms`) | Dual-window Rest gate short-circuits ONNX |
| `Open` | `open` | `0°` | `0.30` | `2` (`50 ms`) | Spread digits; `thumb_cmc: -40°` clears palm |
| `Close` | `power` | `0°` | `0.30` | `2` (`50 ms`) | Two-phase staging: 4 fingers lead, thumb wraps after |
| `Wave-In` | `wave_in` | `+30°` | `0.62` | `5` (`125 ms`) | Stricter gate prevents wrist jitter triggers |
| `Wave-Out` | `wave_out` | `-30°` | `0.68` | `5` (`125 ms`) | Highest gate; suppresses extensor false positives |
| `Pinch` | `pinch` | `0°` | `0.62` | `5` (`125 ms`) | Blocks transient `Open → Relax` pinch blips |

### Real-World Deployment Lessons Learned
1. **BLE throughput bottleneck:** With the Myo's 50 Hz IMU enabled alongside raw 200 Hz EMG, BLE packet scheduling dropped effective EMG rates and slowed downstream reactions. Disabling IMU notifications (`IMUMode.NONE`) and tuning BlueZ LE connection parameters (`MinConnectionInterval=6`, `MaxConnectionInterval=9`, `ConnectionLatency=0`) lifted sustained streaming to **`174–204 Hz`**, enabling `40 Hz` decoder cadence.
2. **Stale BlueZ sessions & singleton ownership:** Abrupt disconnects leave BlueZ holding `Connected: yes` (hiding the armband from new scans), and launching calibration alongside hand control risks double BLE ownership. We solved both via pre-scan disconnect cleanup and an OS-level `fcntl.flock` lock with passive-standby failover so all ROS nodes share one `/emg_raw` stream.
3. **Transition blips (`Open → Relax → Pinch`):** Even with a `500 ms` window, releasing from an extended `Open` posture briefly resembles the lower-amplitude `Pinch` spectrum before the full window empties. Combining the **32-sample (160 ms) trailing-tail rest gate** with raised per-grip confirmation gating (`pinch: 0.62 / 5f`) eliminated phantom pinch triggers.
4. **Two-phase power-grip staging:** Commanding all 17 joints simultaneously caused the thumb to close across the palm *before* the four fingers cleared it, blocking a clean fist. `GripSequencer` holds the thumb pre-opened until the four fingers are within `45°` of target (with a `0.25 s` settle timeout fallback), and reverses the order when opening.
5. **Thermal monitoring:** Tendon-driven actuators under sustained grips warm up quickly. Streaming `orca_driver`'s `/servo_status` into the laptop GUI gives continuous peak-temperature visibility with warning (`≥ 55°C`), critical (`≥ 65°C`), and automatic torque-cutoff (`70°C`) indicators.
