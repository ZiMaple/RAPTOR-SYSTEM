import numpy as np
import pandas as pd
import csv
import os
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from scipy.stats import norm
from scipy.optimize import minimize



def _legacy_project_to_manifold(candidates, bounds):
    projected_candidates = []
    scipy_bounds = bounds

    for x_orig in candidates:

        valid_weather_1 = x_orig[0] >= x_orig[1]
        valid_weather_2 = x_orig[4] <= x_orig[1] + 30.0

        max_physical_decel = 1.0 - (x_orig[4] / 100.0) * 0.4
        valid_kinematic_1 = x_orig[9] <= max_physical_decel

        max_safe_speed = 5.0 - (x_orig[6] / 100.0) * 2.0
        valid_kinematic_2 = x_orig[8] <= max_safe_speed

        if valid_weather_1 and valid_weather_2 and valid_kinematic_1 and valid_kinematic_2:
            projected_candidates.append(x_orig)
            continue


        def objective(x):
            return np.sum((x - x_orig) ** 2)

        def constr_cloud_precip(x):
            return x[0] - x[1]

        def constr_precip_wetness(x):
            return x[1] + 30.0 - x[4]

        def constr_friction_decel(x):
            max_decel = 1.0 - (x[4] / 100.0) * 0.4
            # max_decel - x[9] >= 0
            return max_decel - x[9]

        def constr_visibility_speed(x):
            max_speed = 5.0 - (x[6] / 100.0) * 2.0
            # max_speed - x[8] >= 0
            return max_speed - x[8]

        cons = [
            {'type': 'ineq', 'fun': constr_cloud_precip},
            {'type': 'ineq', 'fun': constr_precip_wetness},
            {'type': 'ineq', 'fun': constr_friction_decel},
            {'type': 'ineq', 'fun': constr_visibility_speed}
        ]

        res = minimize(objective, x0=x_orig, method='SLSQP', bounds=scipy_bounds, constraints=cons)

        if res.success:
            projected_candidates.append(res.x)
        else:
            projected_candidates.append(x_orig)

    return np.array(projected_candidates)


DEFAULT_PARAM_ORDER = [
    'cloudiness',
    'precipitation',
    'sun_altitude_angle',
    'sun_azimuth_angle',
    'wetness',
    'fog_distance',
    'fog_density',
    'traffic_density',
    'leading_vehicle_speed',
    'deceleration_rate',
]


def _param_index(param_names=None):
    if param_names is None:
        param_names = DEFAULT_PARAM_ORDER
    return {name: i for i, name in enumerate(param_names)}


def _build_feasibility_constraints(param_names=None):
    """Build polynomial feasibility constraints in scipy >= 0 form."""
    idx = _param_index(param_names)
    constraints = []

    def has(*names):
        return all(name in idx for name in names)

    if has('cloudiness', 'precipitation'):
        c_i = idx['cloudiness']
        p_i = idx['precipitation']
        constraints.append({
            'name': 'cloudiness_ge_precipitation',
            'type': 'ineq',
            'fun': lambda x, c_i=c_i, p_i=p_i: x[c_i] - x[p_i]
        })

    if has('precipitation', 'wetness'):
        p_i = idx['precipitation']
        w_i = idx['wetness']
        constraints.append({
            'name': 'wetness_le_precipitation_plus_tolerance',
            'type': 'ineq',
            'fun': lambda x, p_i=p_i, w_i=w_i: x[p_i] + 30.0 - x[w_i]
        })
        constraints.append({
            'name': 'heavy_rain_requires_wet_road',
            'type': 'ineq',
            'fun': lambda x, p_i=p_i, w_i=w_i: x[w_i] - x[p_i] + 20.0
        })

    if has('fog_distance', 'fog_density'):
        fd_i = idx['fog_distance']
        fr_i = idx['fog_density']
        constraints.append({
            'name': 'fog_density_distance_consistency',
            'type': 'ineq',
            'fun': lambda x, fd_i=fd_i, fr_i=fr_i: 120.0 - x[fd_i] - 0.5 * x[fr_i]
        })

    if has('wetness', 'deceleration_rate'):
        w_i = idx['wetness']
        b_i = idx['deceleration_rate']
        constraints.append({
            'name': 'friction_limited_braking',
            'type': 'ineq',
            'fun': lambda x, w_i=w_i, b_i=b_i: 1.0 - (x[w_i] / 100.0) * 0.4 - x[b_i]
        })

    if has('fog_density', 'leading_vehicle_speed'):
        fr_i = idx['fog_density']
        v_i = idx['leading_vehicle_speed']
        constraints.append({
            'name': 'visibility_limited_speed',
            'type': 'ineq',
            'fun': lambda x, fr_i=fr_i, v_i=v_i: 5.0 - (x[fr_i] / 100.0) * 2.0 - x[v_i]
        })

    if has('traffic_density', 'leading_vehicle_speed'):
        t_i = idx['traffic_density']
        v_i = idx['leading_vehicle_speed']
        constraints.append({
            'name': 'traffic_density_limited_speed',
            'type': 'ineq',
            'fun': lambda x, t_i=t_i, v_i=v_i: 5.0 - (x[t_i] / 50.0) * 1.0 - x[v_i]
        })

    return constraints


def _is_feasible(x, constraints, tol=1e-8):
    return all(con['fun'](x) >= -tol for con in constraints)


def project_to_manifold(candidates, bounds, param_names=None):
    constraints = _build_feasibility_constraints(param_names)
    if len(constraints) == 0:
        return np.asarray(candidates)

    projected_candidates = []
    widths = np.array([max(float(hi) - float(lo), 1.0) for lo, hi in bounds], dtype=float)

    for x_orig in candidates:
        if _is_feasible(x_orig, constraints):
            projected_candidates.append(x_orig)
            continue

        def objective(x):
            return np.sum(((x - x_orig) / widths) ** 2)

        res = minimize(objective, x0=x_orig, method='SLSQP', bounds=bounds, constraints=constraints)

        if res.success:
            projected_candidates.append(res.x)
        else:
            projected_candidates.append(x_orig)

    return np.array(projected_candidates)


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


def _legacy_user_prior(x):
    """
    """
    prob = 1.0
    dim = len(x)

    if dim == 10:
        # x[0]: Cloudiness
        prob *= norm.pdf(x[0], loc=90, scale=20)
        # x[1]: Precipitation
        prob *= norm.pdf(x[1], loc=90, scale=20)
        prob *= norm.pdf(x[2], loc=-10, scale=10)
        # x[3]: Sun Azimuth
        prob *= norm.pdf(x[3], loc=0, scale=90)
        prob *= norm.pdf(x[4], loc=90, scale=20)
        prob *= norm.pdf(x[5], loc=90, scale=20)
        prob *= norm.pdf(x[6], loc=90, scale=20)
        prob *= norm.pdf(x[7], loc=45, scale=10)

        prob *= norm.pdf(x[8], loc=2.0, scale=2.0)

        prob *= norm.pdf(x[9], loc=1.0, scale=0.5)

    else:
        prob = 1.0

    return prob


def user_prior(x, param_names=None):
    """Expert prior over scenario parameters, keyed by parameter name."""
    if param_names is None and len(x) == len(DEFAULT_PARAM_ORDER):
        param_names = DEFAULT_PARAM_ORDER
    if param_names is None:
        return 1.0

    idx = _param_index(param_names)
    prob = 1.0

    if 'cloudiness' in idx:
        prob *= norm.pdf(x[idx['cloudiness']], loc=90, scale=20)
    if 'precipitation' in idx:
        prob *= norm.pdf(x[idx['precipitation']], loc=90, scale=20)
    if 'sun_altitude_angle' in idx:
        prob *= norm.pdf(x[idx['sun_altitude_angle']], loc=-10, scale=10)
    if 'sun_azimuth_angle' in idx:
        prob *= norm.pdf(x[idx['sun_azimuth_angle']], loc=0, scale=90)
    if 'wetness' in idx:
        prob *= norm.pdf(x[idx['wetness']], loc=90, scale=20)
    if 'fog_distance' in idx:
        prob *= norm.pdf(x[idx['fog_distance']], loc=90, scale=20)
    if 'fog_density' in idx:
        prob *= norm.pdf(x[idx['fog_density']], loc=90, scale=20)
    if 'traffic_density' in idx:
        prob *= norm.pdf(x[idx['traffic_density']], loc=45, scale=10)
    if 'leading_vehicle_speed' in idx:
        prob *= norm.pdf(x[idx['leading_vehicle_speed']], loc=2.0, scale=2.0)
    if 'deceleration_rate' in idx:
        prob *= norm.pdf(x[idx['deceleration_rate']], loc=1.0, scale=0.5)

    return prob


def acquisition_function_piBO(model, candidates, iteration_n, beta=10.0, param_names=None):
    """
    Score = EI(x) * Prior(x)^(beta/n)
    """
    mu, sigma = model.predict(candidates, return_std=True)
    mu = mu.ravel()
    ucb = mu + 1.96 * sigma

    decay = 1
    prior_scores = np.array([user_prior(x, param_names=param_names) for x in candidates])
    weighted_prior = np.power(prior_scores, decay)

    final_score = ucb * weighted_prior
    return final_score



def PiBO_Search(current_hyperparameters, folder, simulation_run, route_path, y, initial_condition, weather_step,
                traffic_step, pedestrian_step, route_root, data_root):
    bounds = [(p[1], p[2]) for p in current_hyperparameters]
    param_names = [p[0] for p in current_hyperparameters]
    candidates = np.random.uniform(
        low=[b[0] for b in bounds],
        high=[b[1] for b in bounds],
        size=(10000, len(bounds))
    )

    print(f"Applying feasibility projection to {len(candidates)} candidates.")
    candidates = project_to_manifold(candidates, bounds, param_names=param_names)

    X_train, Y_train = aggregate_all_history(route_root, data_root, y, simulation_run)

    min_len = min(len(X_train), len(Y_train))
    if len(X_train) != len(Y_train):
        print(f"WARNING: Data mismatch detected! Truncating to {min_len} samples.")
        X_train = X_train[:min_len]
        Y_train = Y_train[:min_len]

    best_candidate = None

    if min_len < 5:
        print(f"piBO cold start ({min_len}/5): using expert prior.")
        prior_scores = np.array([user_prior(x, param_names=param_names) for x in candidates])
        best_index = np.argmax(prior_scores)
        best_candidate = candidates[best_index]
    else:
        print(f"piBO model update: training GP with {min_len} samples.")
        gpr = GaussianProcessRegressor(kernel=Matern(nu=2.5), alpha=1e-6)
        gpr.fit(X_train, Y_train.ravel())

        scores = acquisition_function_piBO(gpr, candidates, iteration_n=min_len, param_names=param_names)

        best_index = np.argmax(scores)
        best_candidate = candidates[best_index]

    selected_parameters = best_candidate.tolist()

    new_hyperparameters_list = []
    for i in range(len(current_hyperparameters)):
        new_hyperparameters_list.append((current_hyperparameters[i][0], selected_parameters[i]))

    print("piBO Generated Parameters:")
    print(new_hyperparameters_list)

    return selected_parameters, new_hyperparameters_list
