# Usage:
#   .\run_evaluation.ps1 [rounds] [algorithm_suffix] [model_name]
if ($args.Count -ge 1) { $end = [int]$args[0] } else { $end = 10 }
if ($args.Count -ge 2) { $suffix = $args[1] } else { $suffix = "" }
if ($args.Count -ge 3) { $model_name = $args[2] } else { $model_name = "transfuser" }

$CONFIG_FILE_NAME = "agent_description_${model_name}.yml"
$total_scenes = $end

$script:shouldExit = $false
[console]::TreatControlCAsInput = $false
Register-EngineEvent -SourceIdentifier PowerShell.Exiting -Action {
    $script:shouldExit = $true
    Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq $PID } | ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }
}

$CARLA_ROOT = "C:\study\CARLA_0.9.10\WindowsNoEditor"
$PROJECT_PATH = "C:\study\ANTI-CARLA"
$utils_route = "$PROJECT_PATH\utils"
$ROUTES_FOLDER = "data\routes-$suffix"
$DATA_FOLDER = "data\simulation-data-$suffix"
$RECORD_FOLDER = "data\recorded-$suffix"
$SAVE_PATH = "data\expert"
$Scenarion_Description_Files = "$PROJECT_PATH\scene_generator"

$CARLA_SERVER = "$CARLA_ROOT\CarlaUE4.exe"
$PYTHONPATH_LIST = @(
    $env:PYTHONPATH,
    "$CARLA_ROOT\PythonAPI",
    "$CARLA_ROOT\PythonAPI\carla",
    "$CARLA_ROOT\PythonAPI\carla\dist\carla-0.9.10-py3.7-win-amd64.egg",
    "$PROJECT_PATH\leaderboard",
    "$PROJECT_PATH\leaderboard\team_code",
    "$PROJECT_PATH\scenario_runner",
    "$utils_route"
)
$env:PYTHONPATH = $PYTHONPATH_LIST -join ";"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$LEADERBOARD_ROOT = "$PROJECT_PATH\leaderboard"
$CHALLENGE_TRACK_CODENAME = "SENSORS"
$PORT = 2000
$TM_PORT = 8000
$DEBUG_CHALLENGE = 0
$REPETITIONS = 1
$ROUTES = "$PROJECT_PATH\leaderboard\data\town03_DIY.xml"
$env:ROUTES = $ROUTES
$CHECKPOINT_ENDPOINT = "$PROJECT_PATH\results\sample_result.json"
$SCENARIOS = "$PROJECT_PATH\leaderboard\data\scenarios\no_scenarios.json"
$TEAM_AGENT = "$PROJECT_PATH\leaderboard\team_code\image_agent.py"
$TEAM_CONFIG = "$PROJECT_PATH\trained_models\transfuser"
$RESUME = $false

for ($j = 0; $j -le $end - 1; $j++) {
    $i = $j
    $x = 3
    while ($x -le 3) {
        $l = $x
        $k = $x

        $interpreterArgs = @(
            "$PROJECT_PATH\scene_generator\interpreter.py",
            "--project_path=$PROJECT_PATH",
            "--simulation_num=$i",
            "--scene_num=$l",
            "--total_scenes=$total_scenes",
            "--routes_folder=$ROUTES_FOLDER",
            "--data_folder=$DATA_FOLDER",
            "--sdl=$Scenarion_Description_Files",
            "--agent_config_name=$CONFIG_FILE_NAME"
        )
        Write-Host "`nRunning scenario generator: simulation=$i scene=$l model=$model_name" -ForegroundColor Cyan
        python $interpreterArgs

        $evaluatorArgs = @(
            "$LEADERBOARD_ROOT\leaderboard\leaderboard_evaluator.py",
            "--scenarios=$SCENARIOS",
            "--routes=$ROUTES",
            "--repetitions=$REPETITIONS",
            "--track=$CHALLENGE_TRACK_CODENAME",
            "--checkpoint=$CHECKPOINT_ENDPOINT",
            "--agent=$TEAM_AGENT",
            "--agent-config=$TEAM_CONFIG",
            "--debug=$DEBUG_CHALLENGE",
            "--record=$RECORD_FOLDER",
            "--port=$PORT",
            "--trafficManagerPort=$TM_PORT",
            "--simulation_number=$j",
            "--scene_number=$k",
            "--project_path=$PROJECT_PATH",
            "--routes_folder=$ROUTES_FOLDER",
            "--data_folder=$DATA_FOLDER",
            "--record_folder=$RECORD_FOLDER",
            "--sdl=$Scenarion_Description_Files",
            "--agent_config_name=$CONFIG_FILE_NAME"
        )
        if ($RESUME) {
            $evaluatorArgs += "--resume=$RESUME"
        }

        Write-Host "Running evaluator: simulation=$j scene=$k model=$model_name" -ForegroundColor Cyan
        python $evaluatorArgs

        $x++
    }
}

Write-Host "`nCARLA simulations completed." -ForegroundColor Green
