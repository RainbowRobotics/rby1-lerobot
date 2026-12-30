"""Offline queue and mobile-hold checks (requires installed LeRobot)."""
import math
from pathlib import Path
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

import torch
from lerobot_client_zmq.config import RobotClientConfig
from lerobot_client_zmq.helpers import TimedAction
from lerobot_client_zmq.rollout import ZMQRollout

META = Path(__file__).resolve().parents[1] / 'examples/bobbin_info.json'


class RolloutTests(unittest.TestCase):
    def setUp(self):
        self.rollout = ZMQRollout(RobotClientConfig(robot=None, meta_path=str(META), aggregate_fn_name='latest_only'))

    def chunk(self, start, n=40, value=0):
        return [TimedAction(timestamp=i/30, timestep=i, action=torch.full((31,),float(value))) for i in range(start,start+n)]

    def test_first_chunk_preserved(self):
        self.rollout._merge_actions(self.chunk(0))
        self.assertEqual([x.timestep for x in self.rollout.action_queue], list(range(40)))

    def test_guard_protects_existing_steps(self):
        self.rollout.latest_action = 4
        self.rollout.action_queue.extend(self.chunk(5,35))
        self.rollout._merge_actions(self.chunk(4,value=1))
        self.assertEqual([x.timestep for x in self.rollout.action_queue], list(range(5,44)))
        self.assertEqual(float(self.rollout.action_queue[0].action[0]), 0)
        self.assertEqual(float(self.rollout.action_queue[5].action[0]), 1)

    def hand_turned(self, degrees):
        """A row with the right hand turned about x, written with an angle up to 180 deg as the policy does."""
        action = torch.zeros(31)
        action[self.rollout.adapter.action_names.index("right_ee.wx")] = math.remainder(math.radians(degrees), math.tau)
        return action

    def assert_turned(self, action, degrees):
        angle = float(action[self.rollout.adapter.action_names.index("right_ee.wx")])
        self.assertAlmostEqual(math.degrees(math.remainder(angle - math.radians(degrees), math.tau)), 0, places=3)

    def test_orientations_near_180_degrees_are_averaged_as_orientations(self):
        rollout = ZMQRollout(RobotClientConfig(robot=None, meta_path=str(META), aggregate_fn_name='weighted_average'))
        for old, new, expected in ((179, 181, 180.6), (181, 179, 179.4), (170, 175, 174), (-170, -175, -174)):
            with self.subTest(old=old, new=new):
                rollout.action_queue.clear()
                rollout.action_queue.append(TimedAction(0, 5, self.hand_turned(old)))
                rollout._merge_actions([TimedAction(0, 5, self.hand_turned(new))])
                self.assert_turned(rollout.action_queue[0].action, expected)

    def test_other_values_are_averaged_exactly_as_before(self):
        rollout = ZMQRollout(RobotClientConfig(robot=None, meta_path=str(META), aggregate_fn_name='weighted_average'))
        old, new = torch.rand(2, 31).unbind()
        rollout.action_queue.append(TimedAction(0, 5, old))
        rollout._merge_actions([TimedAction(0, 5, new)])
        self.assertTrue(torch.equal(rollout.action_queue[0].action, 0.2 * old + 0.8 * new))

    def test_the_command_between_two_actions_is_between_their_orientations(self):
        rollout = ZMQRollout(RobotClientConfig(robot=None, meta_path=str(META), interpolation_multiplier=2))
        rollout.robot, rollout.writer, sent = Mock(), Mock(), []
        rollout.adapter.to_robot_action = lambda action: sent.append(action) or {}
        rollout.action_queue.extend(TimedAction(0, i, self.hand_turned(d)) for i, d in enumerate((178, 182, 184)))
        for _ in range(5):
            rollout._dispatch(Mock())
        self.assertEqual(len(sent), 5)
        for action, degrees in zip(sent, (178, 180, 182, 183, 184), strict=True):
            self.assert_turned(action, degrees)

    def test_starved_queue_no_guard_skip(self):
        self.rollout.latest_action = 9
        self.rollout._merge_actions(self.chunk(9))
        self.assertEqual(self.rollout.action_queue[0].timestep, 10)

    def test_mobile_hold_only_after_action_and_once(self):
        self.rollout.robot = SimpleNamespace(hold=Mock())
        self.rollout._hold_mobile_base()
        self.rollout.robot.hold.assert_not_called()
        self.rollout._has_sent_action = True
        self.rollout._hold_mobile_base()
        self.rollout._hold_mobile_base()
        self.rollout.robot.hold.assert_called_once()

    def test_pause_clears_policy_and_resume_requires_new_generation(self):
        rollout = self.rollout
        rollout.robot = SimpleNamespace(hold=Mock(), move_to_ready_pose=Mock(return_value=None))
        rollout._has_sent_action = True
        rollout.action_queue.extend(self.chunk(0))
        rollout._active_action = rollout.action_queue[0]
        rollout.interpolator = Mock()
        rollout.request_due.set()
        rollout._pause_and_ready()
        self.assertTrue(rollout._paused)
        self.assertTrue(rollout._ready_succeeded)
        self.assertFalse(rollout._accept_generation(0))
        self.assertFalse(rollout.action_queue)
        self.assertIsNone(rollout._active_action)
        self.assertFalse(rollout.request_due.is_set())
        rollout.robot.hold.assert_called_once()
        rollout.robot.move_to_ready_pose.assert_called_once()
        rollout.interpolator.reset.assert_called_once()
        rollout._pause_and_ready()
        rollout.robot.move_to_ready_pose.assert_called_once()
        paused_generation = rollout._generation
        rollout._resume_from_pause()
        self.assertFalse(rollout._paused)
        self.assertFalse(rollout._accept_generation(paused_generation))
        self.assertTrue(rollout._accept_generation(rollout._generation))
        self.assertFalse(rollout.action_queue)
        self.assertTrue(rollout._observation_due())

    def test_ready_failure_blocks_resume_until_retry(self):
        rollout = self.rollout
        ready = Mock(side_effect=[RuntimeError("ready failed"), None])
        rollout.robot = SimpleNamespace(move_to_ready_pose=ready)
        rollout._pause_and_ready()
        rollout._resume_from_pause()
        self.assertTrue(rollout._paused)
        self.assertFalse(rollout._ready_succeeded)
        rollout._pause_and_ready()
        rollout._resume_from_pause()
        self.assertFalse(rollout._paused)
        self.assertEqual(ready.call_count, 2)

    def test_late_response_after_resume_is_discarded(self):
        rollout = self.rollout
        rollout.robot = SimpleNamespace(move_to_ready_pose=Mock(return_value=None))
        rollout.writer = Mock()
        entered = threading.Event()
        release = threading.Event()
        next_request = threading.Event()
        finish = threading.Event()

        def delayed_reply(payload, *, cancelled):
            if payload.get("fresh"):
                next_request.set()
                if not finish.wait(2):
                    raise RuntimeError("test timed out")
                return {}
            entered.set()
            if not release.wait(2):
                raise RuntimeError("test timed out")
            return {}

        transport = Mock()
        transport.get_action.side_effect = delayed_reply
        # Stands for the robot: the second observation is the one after the resume.
        payloads = iter([{}, {"fresh": True}])
        rollout._capture_observation = lambda: (
            rollout.request_due.clear() or (rollout._generation, SimpleNamespace(timestamp=0, timestep=0), next(payloads))
        )
        rollout.request_due.set()
        steps = threading.Thread(  # stands for the control loop
            target=lambda: [rollout.step_done.set() for _ in iter(lambda: rollout.shutdown_event.wait(0.01), True)], daemon=True)
        steps.start()
        with patch("lerobot_client_zmq.rollout.ZMQClient", return_value=transport):
            worker = threading.Thread(target=rollout._inference_worker, daemon=True)
            worker.start()
            try:
                self.assertTrue(entered.wait(2))
                rollout._pause_and_ready()
                rollout._resume_from_pause()
                rollout.request_due.set()
                release.set()
                # The next request proves the old reply was rejected while
                # still running, before shutdown could mask a regression.
                self.assertTrue(next_request.wait(2))
                self.assertFalse(rollout._accept_generation(0))
                rollout.writer.raw_action.assert_not_called()
            finally:
                release.set()
                rollout.shutdown_event.set()
                finish.set()
                worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertIsNone(rollout.worker_error)
        self.assertFalse(rollout.action_queue)
        rollout.writer.raw_action.assert_not_called()

    def test_no_observation_is_read_while_paused(self):
        rollout = self.rollout
        rollout.robot = SimpleNamespace(get_observation=Mock())
        rollout._invalidate_policy(paused=True)
        self.assertIsNone(rollout._capture_observation())
        rollout.robot.get_observation.assert_not_called()

    def test_ready_pose_and_disconnect_wait_for_a_running_read(self):
        rollout = self.rollout
        rollout.writer = Mock()
        reading, release, order = threading.Event(), threading.Event(), []

        def get_observation():
            reading.set()
            self.assertTrue(release.wait(2))
            order.append("read")
            return {}

        rollout.robot = SimpleNamespace(
            get_observation=get_observation, is_connected=True,
            move_to_ready_pose=lambda: order.append("ready"), disconnect=lambda: order.append("disconnect"))
        rollout.adapter.build_observation = Mock(return_value={})
        for move, name in ((rollout._pause_and_ready, "ready"), (rollout.stop, "disconnect")):
            with self.subTest(name):
                order.clear()
                reading.clear()
                release.clear()
                rollout._resume_from_pause()
                reader = threading.Thread(target=rollout._capture_observation, daemon=True)
                reader.start()
                self.assertTrue(reading.wait(2))
                mover = threading.Thread(target=move, daemon=True)
                mover.start()
                mover.join(0.05)
                self.assertEqual(order, [])
                release.set()
                reader.join(2)
                mover.join(2)
                self.assertEqual(order, ["read", name])

    def test_reject_wrong_fps_and_initial_return(self):
        with self.assertRaises(ValueError):
            ZMQRollout(RobotClientConfig(robot=None, meta_path=str(META), fps=20))
        with self.assertRaises(ValueError):
            RobotClientConfig(robot=None, meta_path=str(META), return_to_initial_position=True)


if __name__ == '__main__': unittest.main()
