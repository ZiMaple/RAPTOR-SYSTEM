import numpy as np
import pandas as pd
import random
import csv
import os


def aggregate_all_history(route_root, data_root, current_y, simulation_run):
    """
    """
    all_X = []
    all_Y = []

    try:
        max_run = int(current_y)
        sim_run = int(simulation_run)
    except ValueError:
        return np.array([]), np.array([])

    start_run = max_run - sim_run

    for i in range(start_run, max_run):
        prev_route_root = route_root.replace(f"run{current_y}", f"run{i}")
        prev_data_root = data_root.replace(f"run{current_y}", f"run{i}")

        param_file = os.path.join(prev_route_root, "sampled_parameters.csv")
        score_file = os.path.join(prev_data_root, "test_score.csv")

        if os.path.exists(param_file) and os.path.exists(score_file):
            try:
                X = pd.read_csv(param_file, header=None).values
                Y = pd.read_csv(score_file, header=None).values
                all_X.append(X)
                all_Y.append(Y)
            except Exception:
                pass

    if len(all_X) > 0:
        final_X = np.vstack(all_X)
        final_Y = np.vstack(all_Y)
        return final_X, final_Y
    else:
        return np.array([]), np.array([])


def Genetic_Algorithm_Search(current_hyperparameters, folder, simulation_run, route_path, y, initial_condition,
                             weather_step, traffic_step, pedestrian_step, route_root, data_root):
    """
    """
    bounds = [(p[1], p[2]) for p in current_hyperparameters]
    dim = len(bounds)

    X_train, Y_train = aggregate_all_history(route_root, data_root, y, simulation_run)
    min_len = min(len(X_train), len(Y_train))

    if len(X_train) != len(Y_train):
        X_train = X_train[:min_len]
        Y_train = Y_train[:min_len]

    INITIAL_POPULATION = 16
    ELITE_RATIO = 0.5
    MUTATION_RATE = 0.3
    MUTATION_SCALE = 0.1
    # ==================================================

    new_individual = np.zeros(dim)

    if min_len < INITIAL_POPULATION:
        print(f"GA INFO: Initializing Population ({min_len}/{INITIAL_POPULATION}). Random sampling.")
        for i in range(dim):
            new_individual[i] = np.random.uniform(bounds[i][0], bounds[i][1])

    else:
        print(
            f"GA INFO: Evolution Phase! Generating based on top {int(ELITE_RATIO * 100)}% elites from {min_len} historical runs.")

        sorted_indices = np.argsort(-Y_train.ravel())
        elite_count = max(2, int(min_len * ELITE_RATIO))
        elite_indices = sorted_indices[:elite_count]

        p1_idx = np.random.choice(elite_indices)
        p2_idx = np.random.choice(elite_indices)
        parent1 = X_train[p1_idx]
        parent2 = X_train[p2_idx]

        alpha = np.random.uniform(0, 1, size=dim)
        child = alpha * parent1 + (1 - alpha) * parent2

        for i in range(dim):
            if np.random.rand() < MUTATION_RATE:
                range_width = bounds[i][1] - bounds[i][0]
                noise = np.random.normal(0, range_width * MUTATION_SCALE)
                child[i] += noise

            new_individual[i] = np.clip(child[i], bounds[i][0], bounds[i][1])

    selected_parameters = new_individual.tolist()
    new_hyperparameters_list = []

    for i in range(len(current_hyperparameters)):
        new_hyperparameters_list.append((current_hyperparameters[i][0], selected_parameters[i]))

    print(f"GA Generated Parameters: {new_hyperparameters_list}")
    return selected_parameters, new_hyperparameters_list
