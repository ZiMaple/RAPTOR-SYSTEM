#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./run_evaluation.sh [rounds] [algorithm_suffix] [model_name]

end="${1:-10}"
suffix="${2:-}"
model_name="${3:-transfuser}"

CONFIG_FILE_NAME="agent_description_${model_name}.yml"
total_scenes="${end}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CARLA_ROOT="${CARLA_ROOT:-/path/to/CARLA_0.9.10}"
export PROJECT_PATH="${PROJECT_PATH:-${SCRIPT_DIR}}"
export utils_route="${PROJECT_PATH}/utils"
export ROUTES_FOLDER="data/routes-${suffix}"
export DATA_FOLDER="data/simulation-data-${suffix}"
export RECORD_FOLDER="data/recorded-${suffix}"
export SAVE_PATH="data/expert"
export Scenarion_Description_Files="${PROJECT_PATH}/scene_generator"

export CARLA_SERVER="${CARLA_ROOT}/CarlaUE4.sh"
export PYTHONPATH="${PYTHONPATH:-}:${CARLA_ROOT}/PythonAPI"
export PYTHONPATH="${PYTHONPATH}:${CARLA_ROOT}/PythonAPI/carla"
export PYTHONPATH="${PYTHONPATH}:${CARLA_ROOT}/PythonAPI/carla/dist/carla-0.9.10-py3.7-linux-x86_64.egg"
export PYTHONPATH="${PYTHONPATH}:${PROJECT_PATH}/leaderboard"
export PYTHONPATH="${PYTHONPATH}:${PROJECT_PATH}/leaderboard/team_code"
export PYTHONPATH="${PYTHONPATH}:${PROJECT_PATH}/scenario_runner"
export PYTHONPATH="${PYTHONPATH}:${utils_route}"
export LEADERBOARD_ROOT="${PROJECT_PATH}/leaderboard"
export CHALLENGE_TRACK_CODENAME="SENSORS"
export PORT="${PORT:-2000}"
export TM_PORT="${TM_PORT:-8000}"
export DEBUG_CHALLENGE="${DEBUG_CHALLENGE:-0}"
export REPETITIONS="${REPETITIONS:-1}"
export ROUTES="${PROJECT_PATH}/leaderboard/data/town03_DIY.xml"
export CHECKPOINT_ENDPOINT="${PROJECT_PATH}/results/sample_result.json"
export SCENARIOS="${PROJECT_PATH}/leaderboard/data/scenarios/no_scenarios.json"
export TEAM_AGENT="${PROJECT_PATH}/leaderboard/team_code/image_agent.py"
export TEAM_CONFIG="${PROJECT_PATH}/trained_models/transfuser"
export RESUME="${RESUME:-false}"

cleanup() {
    jobs -pr | xargs -r kill 2>/dev/null || true
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

for ((j = 0; j < end; j++)); do
    i="${j}"
    x=3
    while [[ "${x}" -le 3 ]]; do
        l="${x}"
        k="${x}"

        echo
        echo "Running scenario generator: simulation=${i} scene=${l} model=${model_name}"
        python "${PROJECT_PATH}/scene_generator/interpreter.py" \
            --project_path="${PROJECT_PATH}" \
            --simulation_num="${i}" \
            --scene_num="${l}" \
            --total_scenes="${total_scenes}" \
            --routes_folder="${ROUTES_FOLDER}" \
            --data_folder="${DATA_FOLDER}" \
            --sdl="${Scenarion_Description_Files}" \
            --agent_config_name="${CONFIG_FILE_NAME}"

        evaluator_args=(
            "${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator.py"
            "--scenarios=${SCENARIOS}"
            "--routes=${ROUTES}"
            "--repetitions=${REPETITIONS}"
            "--track=${CHALLENGE_TRACK_CODENAME}"
            "--checkpoint=${CHECKPOINT_ENDPOINT}"
            "--agent=${TEAM_AGENT}"
            "--agent-config=${TEAM_CONFIG}"
            "--debug=${DEBUG_CHALLENGE}"
            "--record=${RECORD_FOLDER}"
            "--port=${PORT}"
            "--trafficManagerPort=${TM_PORT}"
            "--simulation_number=${j}"
            "--scene_number=${k}"
            "--project_path=${PROJECT_PATH}"
            "--routes_folder=${ROUTES_FOLDER}"
            "--data_folder=${DATA_FOLDER}"
            "--record_folder=${RECORD_FOLDER}"
            "--sdl=${Scenarion_Description_Files}"
            "--agent_config_name=${CONFIG_FILE_NAME}"
        )

        if [[ "${RESUME}" == "true" ]]; then
            evaluator_args+=("--resume=true")
        fi

        echo "Running evaluator: simulation=${j} scene=${k} model=${model_name}"
        python "${evaluator_args[@]}"

        x=$((x + 1))
    done
done

echo
echo "CARLA simulations completed."
