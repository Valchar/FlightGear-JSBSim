# FlightGear + JSBSim live demo

## 1. Download and extract

1. Click the green **`<> Code`** button above, then **Download ZIP**.
2. In your Downloads folder, right-click **`FlightGear-JSBSim-main.zip`**, then choose **Extract All...** and **Extract**.

## 2. Run the script

1. Open the extracted **`FlightGear-JSBSim-main`** folder and double-click **`START_DEMO.bat`**.
   - *"Windows protected your PC"*: click **More info**, then **Run anyway**.
   - *"Allow this app to make changes?"*: click **Yes** (this installs FlightGear if it's missing).
2. Keep the black window open. FlightGear opens and the 3 demos fly by themselves.

The first run takes a while because it downloads Python and FlightGear. After that, double-click `START_DEMO.bat` again to replay.

## How it works

The physics run in **JSBSim** (Cessna 172P model) at 120 Hz. Every 0.1 s, a controller reads the aircraft state and sends four
commands: **aileron, elevator, rudder and throttle**. **FlightGear only draws the plane**; it never touches the physics.

| Demo | Scenario | Controller |
|---|---|---|
| 1 | Upset: starts at bank −133°, pitch −25° | Pure PPO (upset-trained) |
| 2 | 209 lb payload lands in the tail at t = 24 s | PPO + PID hybrid |
| 3 | Heavy turbulence (MIL-spec severity 5 of 7) | PPO + PID hybrid |

### The PID autopilot (classical base)

A fixed-gain cascade, the classical baseline:
- **Outer loop:** bank and pitch error → desired roll and pitch rate (gain 1.8, capped at 0.6 and 0.25 rad/s).
- **Inner loop:** a PID turns the rate error into aileron and elevator, around the trimmed position.
- **Rudder** damps sideslip and yaw rate; **throttle** is a PI loop holding 100 kt.

It's reliable in normal flight, but its gains never change, so a heavier tail or strong gusts push it off target.

### The PPO + PID hybrid (demos 2 and 3)

The neural network doesn't replace the PID. It **corrects** it:

1. Every 0.1 s the PID computes its normal command.
2. The PPO network (two 64-neuron layers) sees 24 values: attitude errors, angles, rotation rates, angle of attack, sideslip,
   airspeed error, g-load, targets, the last command, stall warning, and **the PID's command itself**.
3. It outputs a small correction per control: at most ±0.3 on each surface and ±0.2 on throttle.
4. **Command sent = PID command + correction**, clipped to the actuator limits.

A zero correction gives back exactly the PID, so the hybrid starts from a working autopilot and only learns what the PID misses:
anticipating gusts and compensating for a shifted centre of gravity.

**Training:** PPO, 4 million steps, on a mix of normal flight, mass/CG changes and turbulence. The reward pays for accurate bank
and pitch and for keeping g-load and airspeed in a comfortable band. It penalises stalls, over-g and crashes, plus jerky
corrections (charged on the correction only, so the network is never paid to fight the PID's own control).

### Pure PPO upset recovery (demo 1)

No PID here: the network outputs all four commands directly, from 19 state values. It was trained for 4 million steps only on
upsets (large bank and pitch, up to inverted), with heavy penalties for exceeding about 3.2 g, stalling or hitting the ground.
It learned its own recovery: unload, roll the short way to wings level, then bring the nose up while managing speed.
Its benchmark was a hand-written **scripted recovery** (a state machine following FAA upset-recovery principles: unload, roll level, recover pitch).

### Results

Against the strongest classical controller, on held-out test scenarios with 3 training seeds each:
- **PPO + PID hybrid:** won normal flight 3/3 seeds, mass/CG 3/3 and turbulence 2/3, with better bank and pitch tracking in 99–100 of 100 test episodes.
- **Pure PPO on upsets:** 2 of 3 seeds beat the scripted recovery.
