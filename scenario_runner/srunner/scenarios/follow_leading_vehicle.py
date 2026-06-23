#!/usr/bin/env python

# Copyright (c) 2018-2020 Intel Corporation
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
Follow leading vehicle scenario:

The scenario realizes a common driving behavior, in which the
user-controlled ego vehicle follows a leading car driving down
a given road. At some point the leading car has to slow down and
finally stop. The ego vehicle has to react accordingly to avoid
a collision. The scenario ends either via a timeout, or if the ego
vehicle stopped close enough to the leading vehicle
"""

import random
import py_trees
import carla

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import (ActorTransformSetter,
                                                                      ActorDestroy,
                                                                      KeepVelocity,
                                                                      StopVehicle,
                                                                      WaypointFollower)
from srunner.scenariomanager.scenarioatomics.atomic_criteria import CollisionTest
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import (InTriggerDistanceToVehicle,
                                                                               InTriggerDistanceToNextIntersection,
                                                                               DriveDistance,
                                                                               StandStill)
from srunner.scenariomanager.timer import TimeOut
from srunner.scenarios.basic_scenario import BasicScenario
from srunner.tools.scenario_helper import get_waypoint_in_distance
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import AtomicBehavior


class DynamicInteractionCoupling(WaypointFollower):
    """
    """

    def __init__(self, ego_vehicle, npc_actor, target_distance=20.0, trigger_distance=5.0, Kp=2.5,
                 name="DynamicCoupling"):
        super(DynamicInteractionCoupling, self).__init__(npc_actor, 2.0, name=name)
        self.ego = ego_vehicle
        self.npc = npc_actor
        self.target_distance = target_distance
        self.trigger_distance = trigger_distance
        self.Kp = Kp

        self.coupled_frames = 0

    def update(self):
        if not self.npc.is_alive or not self.ego.is_alive:
            return py_trees.common.Status.FAILURE

        ego_loc = self.ego.get_location()
        npc_loc = self.npc.get_location()
        d_rel = ego_loc.distance(npc_loc)

        if d_rel <= self.trigger_distance:
            pass
            return py_trees.common.Status.SUCCESS

        if abs(d_rel - self.target_distance) <= 2.0:
            self.coupled_frames += 1
        else:
            self.coupled_frames = 0

        if self.coupled_frames >= 100:
            pass
            return py_trees.common.Status.SUCCESS

        ego_vel = self.ego.get_velocity()
        v_ego = (ego_vel.x ** 2 + ego_vel.y ** 2) ** 0.5

        dynamic_target_speed = v_ego - self.Kp * (d_rel - self.target_distance)
        self._target_speed = max(2.0, min(dynamic_target_speed, 30.0))

        # ==============================================================
        status = super(DynamicInteractionCoupling, self).update()

        if status == py_trees.common.Status.RUNNING:
            control = self.npc.get_control()
            current_speed = (self.npc.get_velocity().x ** 2 + self.npc.get_velocity().y ** 2) ** 0.5

            speed_error = self._target_speed - current_speed

            if speed_error > 0:
                control.throttle = min(1.0, speed_error / 2.0)
                control.brake = 0.0
            else:
                control.throttle = 0.0
                control.brake = min(1.0, -speed_error / 2.0)

            self.npc.apply_control(control)
        # ==============================================================

        return status

class RiskMonitor(AtomicBehavior):
    """
    """
    def __init__(self, ego_vehicle, other_actor, scenario_instance, name="RiskMonitor"):
        super(RiskMonitor, self).__init__(name)
        self.ego = ego_vehicle
        self.lead = other_actor
        self.scenario = scenario_instance
        self.last_acc = 0.0

    def update(self):
        """
        """
        import json

        if not self.lead.is_alive:
            return py_trees.common.Status.SUCCESS
        if not self.ego.is_alive:
            return py_trees.common.Status.SUCCESS

        acc_vec = self.ego.get_acceleration()
        curr_acc = (acc_vec.x**2 + acc_vec.y**2 + acc_vec.z**2)**0.5
        jerk = abs(curr_acc - self.last_acc)
        self.last_acc = curr_acc

        if jerk > self.scenario.max_jerk:
            self.scenario.max_jerk = jerk

        dist = self.ego.get_location().distance(self.lead.get_location())
        v_ego = self.ego.get_velocity()
        v_lead = self.lead.get_velocity()
        s_ego = (v_ego.x**2 + v_ego.y**2)**0.5
        s_lead = (v_lead.x**2 + v_lead.y**2)**0.5
        rel_speed = s_ego - s_lead

        current_ttc = 9.99
        if rel_speed > 0.01:
            ttc = dist / rel_speed
            current_ttc = ttc
            if ttc < self.scenario.min_ttc:
                self.scenario.min_ttc = ttc

        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        pass


class FollowLeadingVehicle(BasicScenario):

    """
    This class holds everything required for a simple "Follow a leading vehicle"
    scenario involving two vehicles.  (Traffic Scenario 2)

    This is a single ego vehicle scenario
    """

    timeout = 120            # Timeout of scenario in seconds

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True,
                 timeout=60):
        """
        Setup all relevant parameters and create scenario
        """
        self._map = CarlaDataProvider.get_map()
        self._first_vehicle_location = 10

        if hasattr(config, 'other_parameters'):
            self._first_vehicle_speed = float(config.other_parameters.get('speed', 4))
            self._other_actor_max_brake = float(config.other_parameters.get('brake', 1.0))
        else:
            self._first_vehicle_speed = 10
            self._other_actor_max_brake = 1.0

        self._reference_waypoint = self._map.get_waypoint(config.trigger_points[0].location)
        self._other_actor_stop_in_front_intersection = 20
        self._other_actor_transform = None
        # Timeout of scenario in seconds
        self.timeout = timeout

        self.max_jerk = 0.0
        self.min_ttc = 100.0
        self.last_acc = 0.0
        self.has_collision = False

        super(FollowLeadingVehicle, self).__init__("FollowVehicle",
                                                   ego_vehicles,
                                                   config,
                                                   world,
                                                   debug_mode,
                                                   criteria_enable=criteria_enable)

        if randomize:
            self._ego_other_distance_start = random.randint(4, 8)

    def _initialize_actors(self, config):
        """
        Custom initialization
        """
        import carla
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
        from srunner.tools.scenario_helper import get_waypoint_in_distance

        spawn_distance = 10.0
        if hasattr(config, 'other_parameters') and config.other_parameters and 'distance' in config.other_parameters:
            try:
                spawn_distance = float(config.other_parameters['distance']['value'])
            except Exception:
                pass

        first_actor_waypoint, _ = get_waypoint_in_distance(self._reference_waypoint, spawn_distance)

        spawn_transform = carla.Transform(
            carla.Location(first_actor_waypoint.transform.location.x,
                           first_actor_waypoint.transform.location.y,
                           first_actor_waypoint.transform.location.z + 0.2),
            first_actor_waypoint.transform.rotation)

        self._other_actor_transform = spawn_transform

        first_vehicle = CarlaDataProvider.request_new_actor('vehicle.audi.tt', spawn_transform)
        if first_vehicle is not None:
            first_vehicle.set_simulate_physics(enabled=True)
            self.other_actors.append(first_vehicle)
            pass
        else:
            pass

        pass

        if len(self.other_actors) > 0 and self.other_actors[0] is not None:
            world = self.other_actors[0].get_world()
            spectator = world.get_spectator()

            loc = self.other_actors[0].get_transform().location
            rot = self.other_actors[0].get_transform().rotation

            spectator_transform = carla.Transform(
                carla.Location(loc.x, loc.y, loc.z + 5.0),
                carla.Rotation(pitch=-45.0, yaw=rot.yaw, roll=0.0)
            )

            spectator.set_transform(spectator_transform)
            pass
        # ==============================================================

    def _create_behavior(self):
        """
        """
        root_parallel = py_trees.composites.Parallel(
            "Root_Parallel",
            policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE
        )

        main_behavior = py_trees.composites.Sequence("ST_DISO_Logic_Sequence")


        coupling_phase = py_trees.composites.Parallel(
            "Coupling_Phase",
            policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)

        dynamic_coupling = DynamicInteractionCoupling(
            ego_vehicle=self.ego_vehicles[0],
            npc_actor=self.other_actors[0],
            target_distance=15.0,
            trigger_distance=5.0,Kp=2.5
        )

        coupling_timeout = TimeOut(40)

        coupling_phase.add_child(dynamic_coupling)
        coupling_phase.add_child(coupling_timeout)
        main_behavior.add_child(coupling_phase)

        # -------------------------------------------------
        # -------------------------------------------------
        trigger_phase = py_trees.composites.Sequence("Adversarial_Trigger")
        pass
        stop = StopVehicle(self.other_actors[0], self._other_actor_max_brake)
        trigger_phase.add_child(stop)
        main_behavior.add_child(trigger_phase)

        # -------------------------------------------------
        # -------------------------------------------------
        recovery_phase = py_trees.composites.Sequence("Recovery_Phase")
        wait_step = TimeOut(4)
        recovery_phase.add_child(wait_step)

        drive_away = py_trees.composites.Parallel(
            "Drive_Away",
            policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        drive_away.add_child(WaypointFollower(self.other_actors[0], 25.0))
        drive_away.add_child(DriveDistance(self.other_actors[0], 50))

        recovery_phase.add_child(drive_away)
        main_behavior.add_child(recovery_phase)

        # -------------------------------------------------
        # -------------------------------------------------
        main_behavior.add_child(ActorDestroy(self.other_actors[0]))

        risk_monitor = RiskMonitor(self.ego_vehicles[0], self.other_actors[0], self)

        root_parallel.add_child(main_behavior)
        root_parallel.add_child(risk_monitor)

        return root_parallel

    def _create_test_criteria(self):
        """
        A list of all test criteria will be created that is later used
        in parallel behavior tree.
        """
        criteria = []

        collision_criterion = CollisionTest(self.ego_vehicles[0])

        criteria.append(collision_criterion)

        return criteria

    def __del__(self):
        """
        Remove all actors upon deletion
        """
        try:
            with open("risk_metrics.txt", "w") as f:
                f.write(f"{self.max_jerk},{self.min_ttc}")
            pass
        except Exception as e:
            print(f"Error saving risk metrics: {e}")
        self.remove_all_actors()


class FollowLeadingVehicleWithObstacle(BasicScenario):

    """
    This class holds a scenario similar to FollowLeadingVehicle
    but there is an obstacle in front of the leading vehicle

    This is a single ego vehicle scenario
    """

    timeout = 120            # Timeout of scenario in seconds

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True):
        """
        Setup all relevant parameters and create scenario
        """
        self._map = CarlaDataProvider.get_map()
        self._first_actor_location = 25
        self._second_actor_location = self._first_actor_location + 41
        self._first_actor_speed = 10
        self._second_actor_speed = 1.5
        self._reference_waypoint = self._map.get_waypoint(config.trigger_points[0].location)
        self._other_actor_max_brake = 1.0
        self._first_actor_transform = None
        self._second_actor_transform = None

        super(FollowLeadingVehicleWithObstacle, self).__init__("FollowLeadingVehicleWithObstacle",
                                                               ego_vehicles,
                                                               config,
                                                               world,
                                                               debug_mode,
                                                               criteria_enable=criteria_enable)
        if randomize:
            self._ego_other_distance_start = random.randint(4, 8)

    def _initialize_actors(self, config):
        """
        Custom initialization
        """

        first_actor_waypoint, _ = get_waypoint_in_distance(self._reference_waypoint, self._first_actor_location)
        second_actor_waypoint, _ = get_waypoint_in_distance(self._reference_waypoint, self._second_actor_location)
        first_actor_transform = carla.Transform(
            carla.Location(first_actor_waypoint.transform.location.x,
                           first_actor_waypoint.transform.location.y,
                           first_actor_waypoint.transform.location.z - 500),
            first_actor_waypoint.transform.rotation)
        self._first_actor_transform = carla.Transform(
            carla.Location(first_actor_waypoint.transform.location.x,
                           first_actor_waypoint.transform.location.y,
                           first_actor_waypoint.transform.location.z + 1),
            first_actor_waypoint.transform.rotation)
        yaw_1 = second_actor_waypoint.transform.rotation.yaw + 90
        second_actor_transform = carla.Transform(
            carla.Location(second_actor_waypoint.transform.location.x,
                           second_actor_waypoint.transform.location.y,
                           second_actor_waypoint.transform.location.z - 500),
            carla.Rotation(second_actor_waypoint.transform.rotation.pitch, yaw_1,
                           second_actor_waypoint.transform.rotation.roll))
        self._second_actor_transform = carla.Transform(
            carla.Location(second_actor_waypoint.transform.location.x,
                           second_actor_waypoint.transform.location.y,
                           second_actor_waypoint.transform.location.z + 1),
            carla.Rotation(second_actor_waypoint.transform.rotation.pitch, yaw_1,
                           second_actor_waypoint.transform.rotation.roll))

        first_actor = CarlaDataProvider.request_new_actor(
            'vehicle.nissan.patrol', first_actor_transform)
        second_actor = CarlaDataProvider.request_new_actor(
            'vehicle.diamondback.century', second_actor_transform)

        first_actor.set_simulate_physics(enabled=False)
        second_actor.set_simulate_physics(enabled=False)
        self.other_actors.append(first_actor)
        self.other_actors.append(second_actor)

    def _create_behavior(self):
        """
        The scenario defined after is a "follow leading vehicle" scenario. After
        invoking this scenario, it will wait for the user controlled vehicle to
        enter the start region, then make the other actor to drive towards obstacle.
        Once obstacle clears the road, make the other actor to drive towards the
        next intersection. Finally, the user-controlled vehicle has to be close
        enough to the other actor to end the scenario.
        If this does not happen within 60 seconds, a timeout stops the scenario
        """

        # let the other actor drive until next intersection
        driving_to_next_intersection = py_trees.composites.Parallel(
            "Driving towards Intersection",
            policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)

        obstacle_clear_road = py_trees.composites.Parallel("Obstalce clearing road",
                                                           policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        obstacle_clear_road.add_child(DriveDistance(self.other_actors[1], 4))
        obstacle_clear_road.add_child(KeepVelocity(self.other_actors[1], self._second_actor_speed))

        stop_near_intersection = py_trees.composites.Parallel(
            "Waiting for end position near Intersection",
            policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        stop_near_intersection.add_child(WaypointFollower(self.other_actors[0], 10))
        stop_near_intersection.add_child(InTriggerDistanceToNextIntersection(self.other_actors[0], 20))

        driving_to_next_intersection.add_child(WaypointFollower(self.other_actors[0], self._first_actor_speed))
        driving_to_next_intersection.add_child(InTriggerDistanceToVehicle(self.other_actors[1],
                                                                          self.other_actors[0], 15))

        # end condition
        endcondition = py_trees.composites.Parallel("Waiting for end position",
                                                    policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)
        endcondition_part1 = InTriggerDistanceToVehicle(self.other_actors[0],
                                                        self.ego_vehicles[0],
                                                        distance=20,
                                                        name="FinalDistance")
        endcondition_part2 = StandStill(self.ego_vehicles[0], name="FinalSpeed", duration=1)
        endcondition.add_child(endcondition_part1)
        endcondition.add_child(endcondition_part2)

        # Build behavior tree
        sequence = py_trees.composites.Sequence("Sequence Behavior")
        sequence.add_child(ActorTransformSetter(self.other_actors[0], self._first_actor_transform))
        sequence.add_child(ActorTransformSetter(self.other_actors[1], self._second_actor_transform))
        sequence.add_child(driving_to_next_intersection)
        sequence.add_child(StopVehicle(self.other_actors[0], self._other_actor_max_brake))
        sequence.add_child(TimeOut(3))
        sequence.add_child(obstacle_clear_road)
        sequence.add_child(stop_near_intersection)
        sequence.add_child(StopVehicle(self.other_actors[0], self._other_actor_max_brake))
        sequence.add_child(endcondition)
        sequence.add_child(ActorDestroy(self.other_actors[0]))
        sequence.add_child(ActorDestroy(self.other_actors[1]))

        return sequence

    def _create_test_criteria(self):
        """
        A list of all test criteria will be created that is later used
        in parallel behavior tree.
        """
        criteria = []

        collision_criterion = CollisionTest(self.ego_vehicles[0])

        criteria.append(collision_criterion)

        return criteria

    def __del__(self):
        """
        Remove all actors upon deletion
        """
        self.remove_all_actors()
