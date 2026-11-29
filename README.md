# Jet Engine Remaining-Life Prediction (NASA C-MAPSS)

Predicting how many flights a turbofan engine has left before it fails, using NASA's public C-MAPSS dataset.
This is **predictive maintenance**: fixing engines just before they would fail, instead of too early (wasted money) or too late (dangerous).

> 🚧 Work in progress. I'm building this in public, one step at a time.

## Progress
- [x] Project setup and data download
- [x] Data exploration (`notebooks/01_explore_data.ipynb`)
- [x] Baseline and first models (`notebooks/02_modelling.ipynb`)
- [ ] Streamlit dashboard (pick an engine, see its predicted remaining life)
- [ ] Live demo link

## Results so far (FD001)
| Model | Validation RMSE (engines 81–100) |
|---|---|
| Baseline: always guess the average | 41.5 |
| Linear Regression | 21.2 |
| **Random Forest** | **19.0** |
| Random Forest + 10-flight rolling features | 19.8 (didn't help, so dropped) |

**On NASA's 100 unseen test engines, the Random Forest is off by 17.4 flights on average (RMSE).**
It's most accurate for engines close to failure, which is where maintenance decisions matter most.

RUL is capped at 125 flights: a healthy engine with 300 flights left looks the same to the sensors as one with 200 left.

## The data
NASA simulated 100 jet engines, each run until failure, while recording 21 sensors every flight cycle.
For a separate set of test engines, the recording stops before failure, and the task is to predict how many cycles each one had left.

Source: [NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/), *Turbofan Engine Degradation Simulation* (Saxena et al., 2008).

## Run it yourself
```bash
git clone https://github.com/ahmedrezaDe/turbofan-rul.git
cd turbofan-rul
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
jupyter notebook
```

## Project structure
```
turbofan-rul/
├── data/            # downloaded data (not stored in git)
├── notebooks/       # step-by-step analysis
├── scripts/         # one-off helper scripts
├── src/             # reusable code (data loading, later the model)
└── requirements.txt # Python libraries this project needs
```

## Author
Ahmed Reza, Engineering Science student at TU Hamburg
