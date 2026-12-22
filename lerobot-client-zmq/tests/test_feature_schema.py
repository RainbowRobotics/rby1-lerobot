"""Offline checks: no robot connection or policy server required."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from lerobot_client_zmq.feature_schema import FeatureSchema
from lerobot_client_zmq.policy_adapter.base import ACTION_NAMES
from lerobot_client_zmq.policy_adapter.pi05_adapter import Pi05Adapter
from lerobot_client_zmq.policy_adapter.groot_n16_adapter import GrootN16Adapter

META = Path(__file__).resolve().parents[1] / 'examples/bobbin_info.json'


def robot_for(schema):
    # Reverse insertion order deliberately; metadata must govern vector order.
    state = {n: float for n in reversed(schema.state_names)}
    state.update({k: tuple(shape) for k, shape in schema.camera_shapes})
    state.update({k: (2, 3, 3) for k in ('front','left','right') if k not in state})
    return SimpleNamespace(observation_features=state,
                           action_features={n:float for n in reversed(schema.action_names)},
                           hold=lambda:None)


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.schema = FeatureSchema.from_meta(META)
        self.robot = robot_for(self.schema)
        self.adapter = Pi05Adapter(schema=self.schema)
        self.adapter.validate_robot(self.robot)

    def test_24_state_order_and_cameras(self):
        raw = {name:float(i) for i,name in enumerate(self.schema.state_names)}
        raw.update({k:np.zeros(shape, np.uint8) for k,shape in self.schema.camera_shapes})
        payload = self.adapter.build_observation(raw)
        np.testing.assert_array_equal(payload['observation/state'], np.arange(24))
        self.assertEqual(payload['observation/left_image'].shape, (640,480,3))
        raw['left'] = np.zeros((480,640,3), np.uint8)
        with self.assertRaises(ValueError): self.adapter.build_observation(raw)

    def test_31_action_order_and_chunk(self):
        chunk = np.arange(40*31,dtype=np.float32).reshape(40,31)
        for response in (chunk, chunk[None], chunk[:1]):
            actions = self.adapter.convert_actions({'actions':response}, timestamp=0, timestep=0, environment_dt=1/30)
            command = self.adapter.to_robot_action(actions[0].action)
            self.assertEqual(list(command), list(self.schema.action_names))
            np.testing.assert_array_equal(list(command.values()), np.arange(31))
            self.assertEqual(command['theta.vel'], 30)

    def test_fail_closed(self):
        for dim in (16, 30, 32):
            with self.assertRaises(ValueError): self.adapter.parse_actions({'actions':np.zeros((40,dim))})
        x = np.zeros((40,31)); x[0,0] = np.nan
        with self.assertRaises(ValueError): self.adapter.parse_actions({'actions':x})
        del self.robot.action_features['head_0.pos']
        with self.assertRaises(KeyError): self.adapter.validate_robot(self.robot)

    def test_legacy_pi05(self):
        adapter = Pi05Adapter()
        robot = robot_for(FeatureSchema(tuple(n+'.pos' for n in ACTION_NAMES),tuple(n+'.pos' for n in ACTION_NAMES)))
        adapter.validate_robot(robot)
        self.assertEqual(adapter.parse_actions({'actions':np.zeros((40,16))}).shape,(40,16))
        with self.assertRaises(ValueError): adapter.parse_actions({'actions':np.zeros((40,31))})
        parts = {k:np.zeros((1,1,d)) for k,d in [('right_arm',7),('left_arm',7),('right_gripper',1),('left_gripper',1)]}
        self.assertEqual(adapter.parse_actions(parts).shape,(1,16))
        self.assertEqual(list(adapter.to_robot_action(np.arange(16))),list(robot.action_features)[::-1])

    def test_groot_legacy(self):
        adapter = GrootN16Adapter()
        robot = robot_for(FeatureSchema(ACTION_NAMES,ACTION_NAMES))
        adapter.validate_robot(robot)
        parts = {k:np.full((1,2,d),v) for k,d,v in [('right_arm',7,1),('left_arm',7,2),('right_gripper',1,3),('left_gripper',1,4)]}
        actions = adapter.parse_actions(parts)
        np.testing.assert_array_equal(actions[0],[1]*7+[2]*7+[3,4])

    def test_invalid_metadata(self):
        data = json.loads(META.read_text())
        data['features']['action']['names'][1] = data['features']['action']['names'][0]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'info.json';p.write_text(json.dumps(data))
            with self.assertRaises(ValueError): FeatureSchema.from_meta(p)


if __name__ == '__main__': unittest.main()
