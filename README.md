# FlightGear + JSBSim: Beyond the Disconnect live demo

Trained autopilot controllers fly a Cessna 172 in JSBSim, and FlightGear draws it live: upset recovery, a mass/CG change and heavy turbulence, back to back.

## ▶ How to run (Windows 10/11)

**You don't need to install anything first.** The script sets up Python and FlightGear by itself.

1. **Download:** on this page, click the green **`<> Code`** button, then **Download ZIP**.
2. **Extract:** open your Downloads folder, right-click **`FlightGear-JSBSim-main.zip`**, choose **Extract All...**, then **Extract**.
3. **Run:** open the extracted **`FlightGear-JSBSim-main`** folder and double-click **`START_DEMO.bat`**.
   - If Windows says *"Windows protected your PC"*, click **More info**, then **Run anyway**.
   - If Windows asks *"Do you want to allow this app to make changes?"* (the FlightGear install), click **Yes**.
4. **Watch:** a black window shows the progress, then FlightGear opens and the three demos fly by themselves. Keep the black window open; closing it stops the demo.

The first run takes a while: about 300 MB for Python plus about 1.8 GB for FlightGear if it isn't installed, then a few minutes for FlightGear's first load.
**After that, just double-click `START_DEMO.bat` again; it starts within a minute.**

<details><summary>Using git instead of the ZIP</summary>

```
git clone https://github.com/Valchar/FlightGear-JSBSim.git
cd FlightGear-JSBSim
START_DEMO.bat
```
</details>

## What happens

FlightGear only renders the plane (`--fdm=null`); all the physics and control come from this folder, the same code and frozen
controllers behind the reported results. On the first run the script installs everything it needs by itself:

- **A private Python 3.13 and the packages**, about 300 MB, inside this folder (`.venv`, `.tools`). It needs no admin rights and doesn't touch any Python already on the PC.
- **FlightGear**, if it isn't installed: about 1.8 GB through winget. Click **Yes** when Windows asks for permission.

Then FlightGear opens. Once its scenery has loaded (the first launch can take a few minutes), the three demos fly back to back,
about a minute each, with a title on screen before each one:

1. **Upset recovery** (PPO agent): starts upside down and nose down (bank −133°, pitch −25°) and rolls back to level flight.
2. **Mass/CG change** (PPO + PID): 209 lb of payload lands in the tail at t = 24 s; the controller holds the commanded attitude.
3. **Heavy turbulence** (PPO + PID): MIL-spec severity 5 of 7, holding bank and pitch commands.

FlightGear stays open afterwards. Running `START_DEMO.bat` again replays the three in the same window. Later runs skip the setup and start right away.
To loop the three demos until you close the window: `START_DEMO.bat --showcase --repeat`.

If Windows shows "Windows protected your PC", click **More info**, then **Run anyway** (the script comes from the internet zip).

**Tip:** in FlightGear, press `V` to cycle camera views. The chase view shows the recovery best.

## Other scenarios (optional)

Open a terminal in this folder and pass options. They replace the 3-demo showcase with a single scenario:

```
START_DEMO.bat --controller scripted --family upset --seed 3 --episodes 0     classical recovery, same upsets
START_DEMO.bat --controller ppo_res --family turbulence --severity 5          PPO+PID residual in heavy turbulence
START_DEMO.bat --controller october --family nominal                           the October PID baseline
```

| `--controller` | What it is | `--family` options |
|---|---|---|
| `ppo_upset` | PPO trained for upset recovery | upset |
| `scripted` | Classical scripted recovery + PID | nominal, loading, turbulence, upset |
| `ppo_res` | PPO residual on top of PID | nominal, loading, turbulence |
| `ppo_robust` | Pure PPO, robust training | nominal, loading, turbulence |
| `ppo_nominal` | Pure PPO, calm-air training only | nominal, loading, turbulence |
| `october` | The October fixed-gain PID cascade | nominal, loading, turbulence, upset |

More options: `--seed N`, `--episodes N` (0 = forever), `--speed 2` (2x playback), `--hold 3` (seconds to show the first and last frame),
`--severity 0-7` (turbulence). If FlightGear is already open, the script reuses it instead of starting a second one.

**Browser version (no FlightGear):** double-click `run_web_demo.bat`. It opens http://localhost:8765, where two controllers fly the same scenario side by side.

## Troubleshooting

- **Windows Firewall prompt for FlightGear:** allow it. The data only goes over local ports (127.0.0.1).
- **FlightGear installed in an unusual place:** run `set FGFS=D:\path\to\fgfs.exe` in a terminal, then `START_DEMO.bat` from that same terminal.
- **Setup broke halfway (no internet, etc.):** delete the `.venv` folder and run `START_DEMO.bat` again.
