"""Offline queue and mobile-hold checks (requires installed LeRobot)."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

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

    def test_reject_wrong_fps_and_initial_return(self):
        with self.assertRaises(ValueError):
            ZMQRollout(RobotClientConfig(robot=None, meta_path=str(META), fps=20))
        with self.assertRaises(ValueError):
            RobotClientConfig(robot=None, meta_path=str(META), return_to_initial_position=True)


if __name__ == '__main__': unittest.main()
