# RAPTOR

RAPTOR is a robust adversarial scenario generation and evaluation framework for CARLA-based autonomous driving systems. It builds traffic scenarios from structured scenario descriptions, uses adaptive search methods such as piBO to explore safety-critical operating conditions, and evaluates driving agents through the CARLA Leaderboard and ScenarioRunner stack.

The current workflow targets reproducible adversarial testing rather than open-ended data collection. For each round, RAPTOR first generates a route and scenario artifact from the SDL configuration, then runs the selected autonomous-driving agent in CARLA, records simulator evidence, and saves driving-score and infraction metrics.

## Current Evaluation Setup

- Simulator: CARLA 0.9.10.
- Python environment: Python 3.7 conda environment.
- Default town/route: Town03, `leaderboard/data/town03_DIY.xml`.
- Default scene loop: scene 3.
- Default sampler: piBO, selected in `scene_generator/sampler_description.yml`.
- Supported default agents: TransFuser and TCP.

## CARLA Version

Use CARLA 0.9.10. The scripts load the CARLA Python API from the CARLA 0.9.10 egg through `PYTHONPATH`, so do not install a different `carla` package from PyPI.

- Official CARLA 0.9.10 release assets: [GitHub releases](https://github.com/carla-simulator/carla/releases/tag/0.9.10)
- CARLA 0.9.10 installation guide: [Quick start package installation](https://carla.readthedocs.io/en/0.9.10/start_quickstart/)
- Windows package: `CARLA_0.9.10.zip`
- Linux package: `CARLA_0.9.10.tar.gz`

Expected CARLA Python API eggs:

- Windows: `<CARLA_ROOT>\PythonAPI\carla\dist\carla-0.9.10-py3.7-win-amd64.egg`
- Linux: `<CARLA_ROOT>/PythonAPI/carla/dist/carla-0.9.10-py3.7-linux-x86_64.egg`

## Project Layout

- `scene_generator/`: scenario-description parsing, scenario generation, sampler configuration, and agent sensor/controller descriptions.
- `scene_generator/samplers/`: search methods including piBO, random search, grid search, genetic search, and neighborhood search.
- `leaderboard/`: CARLA Leaderboard evaluator and agent entry points.
- `scenario_runner/`: ScenarioRunner components used by the evaluator.
- `trained_models/`: checkpoints for the evaluated driving agents.
- `run_evaluation.ps1`: Windows reproduction wrapper.
- `run_evaluation.sh`: Linux reproduction wrapper.

## Agent Configurations

The third script argument selects `scene_generator/agent_description_<model_name>.yml`.

Available default configurations:

- `transfuser`: uses `scene_generator/agent_description_transfuser.yml` and `trained_models/transfuser`.
- `tcp`: uses `scene_generator/agent_description_tcp.yml` and `trained_models/tcp/best_model.ckpt`.

Linux file systems are case-sensitive, so use `tcp` rather than `TCP`.

## Model Weights

Large model checkpoints are not tracked in git. Before running evaluation, place the required weights under `trained_models/`:

```text
trained_models/
  transfuser/
    best_model.pth
  tcp/
    best_model.ckpt
```

The TransFuser agent loads `trained_models/transfuser/best_model.pth`. If that file is missing, it falls back to `trained_models/transfuser/model.pth`.

The TCP agent loads `trained_models/tcp/best_model.ckpt`.

Reference sources for preparing weights:

- TransFuser official repository: [autonomousvision/transfuser](https://github.com/autonomousvision/transfuser). Its 2022 README provides pretrained agent archives from AWS: [models_2022.zip](https://s3.eu-central-1.amazonaws.com/avg-projects/transfuser/models_2022.zip).
- TCP official repository: [OpenDriveLab/TCP](https://github.com/OpenDriveLab/TCP).
- A public TCP reproduction checkpoint is available on Hugging Face: [maxim-igenbergs/tcp-carla-repro](https://huggingface.co/maxim-igenbergs/tcp-carla-repro).

After downloading or training a checkpoint, rename or copy the selected file to the path expected by RAPTOR. For example:

```powershell
New-Item -ItemType Directory -Force trained_models\transfuser, trained_models\tcp
Copy-Item C:\path\to\transfuser_checkpoint.pth trained_models\transfuser\best_model.pth
Copy-Item C:\path\to\tcp_checkpoint.ckpt trained_models\tcp\best_model.ckpt
```

Linux example:

```bash
mkdir -p trained_models/transfuser trained_models/tcp
cp /path/to/transfuser_checkpoint.pth trained_models/transfuser/best_model.pth
cp /path/to/tcp_checkpoint.ckpt trained_models/tcp/best_model.ckpt
```

## Windows Reproduction

1. Clone the repository.

```powershell
git clone https://github.com/ZiMaple/RAPTOR-SYSTEM.git RAPTOR
cd RAPTOR
```

2. Download and extract CARLA 0.9.10.

Example path:

```text
C:\study\CARLA_0.9.10\WindowsNoEditor
```

The folder should contain `CarlaUE4.exe` and `PythonAPI\carla\dist\carla-0.9.10-py3.7-win-amd64.egg`.

3. Create the conda environment.

```powershell
conda create -n raptor-env python=3.7 -y
conda activate raptor-env
python -m pip install --upgrade "pip<24" "setuptools<58" wheel
pip install -r requirements.txt
```

If PyTorch wheels are difficult to resolve with pip, install PyTorch first with conda and then rerun `pip install -r requirements.txt`:

```powershell
conda install pytorch==1.4.0 torchvision==0.5.0 cudatoolkit=10.1 -c pytorch -y
```

4. Configure `run_evaluation.ps1`.

Check these values near the top of the script:

```powershell
$CARLA_ROOT = "C:\study\CARLA_0.9.10\WindowsNoEditor"
$PROJECT_PATH = "C:\study\RAPTOR"
$PORT = 2000
$TM_PORT = 8000
$ROUTES = "$PROJECT_PATH\leaderboard\data\town03_DIY.xml"
$SCENARIOS = "$PROJECT_PATH\leaderboard\data\scenarios\no_scenarios.json"
```

Usually only `$CARLA_ROOT` and `$PROJECT_PATH` need to be changed. The script builds `PYTHONPATH`, output folders, route paths, and the selected agent config automatically.

5. Start the CARLA server in a separate terminal.

```powershell
& "C:\study\CARLA_0.9.10\WindowsNoEditor\CarlaUE4.exe" -quality-level=Epic -world-port=2000 -resx=800 -resy=600
```

6. Run the evaluation from a second terminal.

```powershell
conda activate raptor-env
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\run_evaluation.ps1 10 piBO transfuser
```

TCP example:

```powershell
.\run_evaluation.ps1 10 piBO tcp
```

## Linux Reproduction

1. Clone the repository.

```bash
git clone https://github.com/ZiMaple/RAPTOR-SYSTEM.git RAPTOR
cd RAPTOR
```

2. Download and extract CARLA 0.9.10.

Example path:

```bash
/home/$USER/CARLA_0.9.10
```

The folder should contain `CarlaUE4.sh` and `PythonAPI/carla/dist/carla-0.9.10-py3.7-linux-x86_64.egg`.

3. Create the conda environment.

```bash
conda create -n raptor-env python=3.7 -y
conda activate raptor-env
python -m pip install --upgrade "pip<24" "setuptools<58" wheel
pip install -r requirements.txt
```

For GPU inference, install a CUDA-compatible PyTorch build first if needed:

```bash
conda install pytorch==1.4.0 torchvision==0.5.0 cudatoolkit=10.1 -c pytorch -y
```

4. Export the project paths.

```bash
export CARLA_ROOT=/home/$USER/CARLA_0.9.10
export PROJECT_PATH=$(pwd)
chmod +x run_evaluation.sh
```

5. Start the CARLA server in a separate terminal.

```bash
${CARLA_ROOT}/CarlaUE4.sh -quality-level=Epic -world-port=2000 -resx=800 -resy=600 -opengl
```

6. Run the evaluation from a second terminal.

```bash
conda activate raptor-env
export CARLA_ROOT=/home/$USER/CARLA_0.9.10
export PROJECT_PATH=$(pwd)
./run_evaluation.sh 10 piBO transfuser
```

TCP example:

```bash
./run_evaluation.sh 10 piBO tcp
```

## Script Arguments

Both wrappers use the same interface:

```text
run_evaluation [rounds] [algorithm_suffix] [model_name]
```

- `rounds`: number of simulation rounds. Default: `10`.
- `algorithm_suffix`: suffix used in output folders. Example: `piBO` creates `data/routes-piBO`, `data/simulation-data-piBO`, and `data/recorded-piBO`.
- `model_name`: agent config suffix. Default: `transfuser`.

The current wrappers evaluate scene 3 only:

```text
simulation 0..rounds-1, scene 3
```

To evaluate additional scenes, adjust the `x=3` loop in the wrapper and ensure the corresponding scene entries exist in `scene_generator/sampler_description.yml` and `scene_generator/scene_description.yml`.

## Commands Run by the Wrapper

For each round, the script first generates scenario artifacts:

```bash
python scene_generator/interpreter.py \
  --project_path=${PROJECT_PATH} \
  --simulation_num=<round_id> \
  --scene_num=3 \
  --total_scenes=<rounds> \
  --routes_folder=data/routes-<suffix> \
  --data_folder=data/simulation-data-<suffix> \
  --sdl=${PROJECT_PATH}/scene_generator \
  --agent_config_name=agent_description_<model_name>.yml
```

Then it runs the CARLA Leaderboard evaluator:

```bash
python leaderboard/leaderboard/leaderboard_evaluator.py \
  --scenarios=${PROJECT_PATH}/leaderboard/data/scenarios/no_scenarios.json \
  --routes=${PROJECT_PATH}/leaderboard/data/town03_DIY.xml \
  --repetitions=1 \
  --track=SENSORS \
  --checkpoint=${PROJECT_PATH}/results/sample_result.json \
  --agent=${PROJECT_PATH}/leaderboard/team_code/image_agent.py \
  --agent-config=${PROJECT_PATH}/trained_models/transfuser \
  --debug=0 \
  --record=data/recorded-<suffix> \
  --port=2000 \
  --trafficManagerPort=8000 \
  --simulation_number=<round_id> \
  --scene_number=3 \
  --project_path=${PROJECT_PATH} \
  --routes_folder=data/routes-<suffix> \
  --data_folder=data/simulation-data-<suffix> \
  --record_folder=data/recorded-<suffix> \
  --sdl=${PROJECT_PATH}/scene_generator \
  --agent_config_name=agent_description_<model_name>.yml
```

The evaluator reads the selected agent YAML and overrides the final agent/checkpoint path when the controller is `Transfuser`, `TCP`, or `Learning_by_cheating`.

## Outputs

For a suffix such as `piBO`, generated files are written under:

- `data/routes-piBO/`
- `data/simulation-data-piBO/`
- `data/recorded-piBO/`
- `results/sample_result.json`

Typical score CSV files are stored inside the per-run simulation folders under `data/simulation-data-<suffix>/`.

## Troubleshooting

- If `import carla` fails, verify `CARLA_ROOT` and the CARLA egg path in the wrapper.
- If CARLA connects to the wrong simulator, make sure the server was started on port `2000`.
- If Linux cannot find `agent_description_TCP.yml`, rerun with `tcp` because Linux paths are case-sensitive.
- If model loading fails, check that the expected checkpoint exists under `trained_models/transfuser` or `trained_models/tcp`.
- If PyTorch installation fails on Python 3.7, install `pytorch==1.4.0` and `torchvision==0.5.0` with conda before installing the rest of `requirements.txt`.
