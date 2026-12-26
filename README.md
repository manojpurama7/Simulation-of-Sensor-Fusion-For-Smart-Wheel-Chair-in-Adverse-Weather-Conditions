# Simulation of Sensor Fusion for Smart Wheelchair in Adverse Weather Conditions

[![tests](https://github.com/manojpurama7/Simulation-of-Sensor-Fusion-For-Smart-Wheel-Chair-in-Adverse-Weather-Conditions/actions/workflows/tests.yml/badge.svg)](https://github.com/manojpurama7/Simulation-of-Sensor-Fusion-For-Smart-Wheel-Chair-in-Adverse-Weather-Conditions/actions/workflows/tests.yml)
![ROS 2 Jazzy](https://img.shields.io/badge/ROS_2-Jazzy-22314E)
![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-F58113)
![Ubuntu 24.04](https://img.shields.io/badge/Ubuntu-24.04-E95420)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A powered wheelchair that sees only with a LiDAR gets stuck in fog. The fog itself sends echoes back, and the wheelchair
takes them for obstacles. In this project we simulate such a wheelchair on a campus footpath and combine the LiDAR with
a radar. Our fusion takes the density of the fog into account and trusts the LiDAR only as far as it can be trusted.

![Animation: two maps of the same drive. When fog comes in, the LiDAR map fills with false obstacles and the fusion map does not](Simulation/images/demo.gif)

*One drive, recorded for this page: the same sensor data, two maps. Top: the map from the LiDAR alone fills with false
obstacles as soon as the fog comes in. Bottom: the map of our fusion stays almost clean, and the wheelchair drives on it.
Green: the real obstacles.*

> Master's case study in the course MRO-AR2 *Assistive Robotics for Improvement of Life Quality*, Technische Hochschule
> Deggendorf, Campus Cham, winter semester 2026/27.
> **Group 4:** Purama Manoj Kumar, Naveen Naidu. **Supervisor:** Prof. Dr.-Ing. Hamidreza Heidari.

## Results in short

50 drives on a 40 m route, without any human input: 2 driving maps × 5 fog levels × 5 repetitions.

| | LiDAR only | Our fusion |
|---|:-:|:-:|
| Map quality (F1 score) in clear air | **0.98** | 0.96 |
| Map quality (F1 score) at 15 m visibility | 0.60 | **0.94** |
| False obstacle right in front of the wheelchair, 50 to 15 m visibility | 91 to 97 % of the time | **0 to 1 %** |
| Goal reached, clear air and 100 m visibility | 10 of 10 | 10 of 10 |
| Goal reached, 50 m visibility or less | 0 of 15 | **15 of 15** |
| Collisions | 0 | 0 |

<p>
  <img src="Simulation/results/report/fig_f1.png" width="49%" alt="F1 score of five maps over five fog levels: LiDAR only falls from 0.98 to 0.60, our fusion stays between 0.96 and 0.94">
  <img src="Simulation/results/report/fig_success.png" width="49%" alt="Share of drives that reached the goal: LiDAR only 100 percent at the first two fog levels and 0 percent at the others, our fusion always 100 percent">
</p>

The LiDAR alone fails safely, but the wheelchair does not arrive. The fusion costs a little map quality in clear air and
keeps the wheelchair moving in fog. We also tested the parts of the method one by one: in fog, the radar alone, the
weather weights alone and a fusion without weather weights all give a worse map. All tables, tests and raw data:
[`Simulation/results`](Simulation/results/).

## How it works

```mermaid
flowchart LR
    A["Clean scans<br/>from Gazebo"] --> B["Fog model<br/>weak and false echoes"]
    A --> C["Radar model<br/>coarse, sees through fog"]
    B -- LiDAR --> D["Fusion<br/>LiDAR weight depends<br/>on the fog"]
    C -- radar --> D
    D -- one map --> E["Nav2<br/>drives the wheelchair"]
    D -- all maps --> F["Evaluation<br/>against the true scene"]
```

Both sensors add their evidence to the same grid map. In clear air both count fully. In fog, the LiDAR counts less:

- An echo as weak as the echo of the fog itself is not believed.
- Far readings count less than near ones: `weight = exp(−2 · fog density · distance)`.

The radar fills the gap, because fog hardly affects it. The wheelchair can estimate the density of the fog from its own
LiDAR scan. In our runs the estimate was within 5 % of the true value.

More detail: [`Simulation/README.md`](Simulation/README.md#7-how-it-works). The fusion code:
[`core/grid.py`](Simulation/smart_wheelchair_fusion/smart_wheelchair_fusion/core/grid.py).

## What is in this repository

| Date | Phase | Folder | Content |
|---|---|---|---|
| 21 Oct 2026 | Proposal | [`Proposal`](Proposal/) | One-page proposal and concept presentation |
| 4 Nov 2026 | Literature review | [`Literature Review`](Literature%20Review/) | Bibliography report and presentation |
| 18 Nov 2026 | Methodology 1 | [`Methodology-1`](Methodology-1/) | Theoretical framework, methodology and model design |
| 2 Dec 2026 | Methodology 2 | [`Methodology-2`](Methodology-2/) | Detailed modelling, algorithms and implementation |
| 16 Dec 2026 | Results | [`Demo`](Demo/) | Results, evaluation and discussion, demo video |
| 13 Jan 2027 | Final report | *follows* | |
| | **Code and data** | [`Simulation`](Simulation/) | ROS 2 package, raw data of the 50 runs, figures, instructions |

The methodology documents describe the first version of the software, for Ubuntu 22.04, ROS 2 Humble and Gazebo
Classic 11. Before the experiment we moved it to Ubuntu 24.04, ROS 2 Jazzy and Gazebo Harmonic, so all 50 runs come
from the new version. Where a document and the code differ, the code is the current state.

## Run it yourself

**Check our numbers (1 minute, no ROS needed).** Python with numpy and matplotlib rebuilds all tables and figures from
the raw data:

```bash
git clone --depth 1 https://github.com/manojpurama7/Simulation-of-Sensor-Fusion-For-Smart-Wheel-Chair-in-Adverse-Weather-Conditions.git case_study
cd case_study/Simulation
python3 smart_wheelchair_fusion/scripts/analyze_results.py results/summary.csv --out my_report
```

**Run the simulation.** With ROS 2 Jazzy, Gazebo Harmonic and Nav2 on Ubuntu 24.04:

```bash
mkdir -p ~/smart_wheelchair_ws/src && cd ~/smart_wheelchair_ws/src
git clone --depth 1 https://github.com/manojpurama7/Simulation-of-Sensor-Fusion-For-Smart-Wheel-Chair-in-Adverse-Weather-Conditions.git case_study
cd ~/smart_wheelchair_ws && colcon build && source install/setup.bash
ros2 launch smart_wheelchair_fusion bringup.launch.py fog_level:=3 seed:=1 auto_goal:=true
```

Installation, the full experiment and troubleshooting: [`Simulation/README.md`](Simulation/README.md).

## Limits

- **Simulation only.** The fog and the radar are models. Nothing was tested with a real sensor or a real wheelchair.
- **Fog only.** The proposal also named rain and snow. They are not simulated and remain future work.
- **Exact position.** The wheelchair knows its position exactly. Localisation in fog is a separate problem.
- **One scene.** The method was tuned on the same footpath on which it was tested.
- **Three of our four hypotheses are supported.** H1 ("LiDAR alone gets worse with every fog level") failed its strict
  criterion because of one disturbed run in clear air. Details:
  [the four hypotheses](Simulation/results/README.md#the-four-hypotheses).

## References

The full reference lists are in the reports. The simulation builds mainly on:

1. M. Hahner et al., "Fog simulation on real LiDAR point clouds for 3D object detection in adverse weather," ICCV 2021.
   [doi:10.1109/ICCV48922.2021.01500](https://doi.org/10.1109/ICCV48922.2021.01500) (fog model)
2. X. Huang et al., "L4DR: LiDAR-4DRadar fusion for weather-robust 3D object detection," AAAI 2025.
   [doi:10.1609/aaai.v39i4.32397](https://doi.org/10.1609/aaai.v39i4.32397) (fog levels)
3. M. Sheeny et al., "RADIATE: A radar dataset for automotive perception in bad weather," ICRA 2021.
   [doi:10.1109/ICRA48506.2021.9562089](https://doi.org/10.1109/ICRA48506.2021.9562089) (radar resolution)
4. A. Elfes, "Using occupancy grids for mobile robot perception and navigation," Computer 22(6), 1989.
   [doi:10.1109/2.30720](https://doi.org/10.1109/2.30720) (grid map)
5. A. Hornung et al., "OctoMap: An efficient probabilistic 3D mapping framework based on octrees," Autonomous
   Robots 34, 2013. [doi:10.1007/s10514-012-9321-0](https://doi.org/10.1007/s10514-012-9321-0) (values of the LiDAR model)
6. S. Macenski et al., "The Marathon 2: A navigation system," IROS 2020.
   [doi:10.1109/IROS45743.2020.9341207](https://doi.org/10.1109/IROS45743.2020.9341207) (Nav2)

## License

The code in [`Simulation`](Simulation/) is free to use under the [MIT License](LICENSE). The reports and presentations
are course work of the authors. Please ask before you reuse them.
