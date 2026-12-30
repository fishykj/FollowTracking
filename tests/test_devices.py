"""Management tests only use simulated devices, a loopback HTTP server and mock channels."""
import http.client
from http.server import ThreadingHTTPServer
import io
import json
import threading
from time import monotonic, sleep
from pathlib import Path
import unittest
from unittest.mock import MagicMock, Mock, patch

from motion_follow_me import follow
from motion_follow_me.mozi import motion
from debug.simulation.demo_board import POLICIES
from debug.devices.devices import Connection, DeviceManager
from motion_follow_me.controller.gaits import registry
from debug.devices.robot_link import HostChanged, NotListening, PinnedHost, PREVIEW, RobotLink, Untrusted, validate
from tests.test_follow_session import make_output, observe
from motion_follow_me.tests.test_neutral import status


class Fixture:
    simulated = False
    ip = '192.168.110.144'

    def __init__(self):
        self.online = True
        self.service = 'off'
        self.owned = False
        self.board = status(policies=POLICIES)
        self.commands = []
        self.motion = dict(controllable=True, running=False, stopping=False, state='IDLE',
                           can_start=True, selected='default', demo=False,
                           gaits=[g.describe() for g in registry(POLICIES).values()])

    def connected(self):
        return self.online

    def owns_preview(self):
        return self.owned

    def status(self):
        return self.board

    def event(self):
        if self.service == 'off':
            raise NotListening()
        if self.service == 'timeout':
            raise ValueError('timeout')
        if self.service == 'live':
            return dict(live=True, motion=self.motion)
        return dict(live=self.service == 'legacy-live', frame=42, valid=True)

    def control(self, action, value):
        self.commands.append((action, value))

    def launch(self):
        self.service, self.owned = 'preview', True

    def end_preview(self):
        self.service, self.owned = 'off', False

    def close(self):
        self.online = False


class Management(unittest.TestCase):
    def setUp(self):
        self.link = Fixture()
        self.c = Connection(self.link)
        self.addCleanup(self.c.close)
        self.c.refresh()

    def operate(self, action, value=None):
        self.c.command(action, value)
        self.c.refresh()
        return self.c.snapshot()

    def test_expired_observation_survives_preview_close_in_diagnostics_only(self):
        self.link.motion.update(state='LOST', running=True, reason='真实观测超时',
                                yaw_sign=1, status_age_ms=63)
        self.link.event = Mock(return_value=dict(live=True, motion=self.link.motion, frame=83,
                                                 state='expired', age_ms=581, gap_ms=411, processing_ms=124))
        self.c.refresh()
        view = self.c.snapshot()
        self.assertEqual(view['yaw_sign'], 1)
        self.assertEqual(view['timing']['age_ms'], 581)
        self.assertIn('观测超时', view['last_timeout']['reason'])
        self.link.event.side_effect = NotListening()
        self.c.refresh()
        closed = self.c.snapshot()
        self.assertEqual(closed['vision'], 'off')
        self.assertEqual(closed['last_timeout']['frame'], 83)
        self.assertEqual(closed['last_timeout']['status_age_ms'], 63)
        self.assertNotIn('timing', closed)
        self.assertNotIn('yaw_sign', closed)
        self.assertFalse(self.link.commands)

    def test_timeout_sources_and_reported_override(self):
        self.link.service = 'live'
        self.link.motion.update(status_stale=True, status_age_ms=332, yaw_sign=-1)
        self.c.refresh()
        view = self.c.snapshot()
        self.assertIn('板端状态', view['last_timeout']['reason'])
        self.assertEqual(view['yaw_sign'], -1)
        self.link.event = Mock(side_effect=ValueError('端口 8766 响应超时或连接中断'))
        self.c.refresh()
        self.assertIn('视觉接口', self.c.snapshot()['last_timeout']['reason'])
        self.assertFalse(self.link.commands)
        self.assertIn('--yaw-sign 1', PREVIEW)

    def test_group_timeout_by_source_and_keep_first_observed_time(self):
        self.link.board.update(fault='Safety fault: mcu_fault',
                               fault_details=dict(blockers=['mcu_fault'],
                                                  mcu_diagnostic=dict(fault_names=['host_watchdog'])))
        self.c.refresh()
        first = self.c.timeout_at
        self.assertIn('MCU 主机看门狗', self.c.snapshot()['current_timeout'])
        self.c.refresh()
        self.assertEqual(self.c.timeout_at, first)
        self.link.board.update(fault='Safety fault: policy_inference_timeout', fault_details={})
        self.c.refresh()
        self.assertIn('策略推理超时', self.c.snapshot()['current_timeout'])
        self.link.board.update(fault='', mcu_diagnostic=dict(fault_names=['host_watchdog']))
        self.c.refresh()
        self.assertFalse(self.c.snapshot()['current_timeout'])
        self.assertIn('策略推理超时', self.c.snapshot()['last_timeout']['reason'])

    def test_preview_does_not_start_motion(self):
        self.assertTrue(self.c.snapshot()['can_launch'])
        view = self.operate('launch')
        self.assertTrue(view['legacy'] and view['owned'] and view['can_close'])
        self.assertFalse(view['can_launch'] or view['can_disconnect'] or view['can_select'])
        for action in ('launch', 'start', 'select', 'stop'):
            with self.assertRaises(ValueError):
                self.operate(action, 'walk')
        self.assertTrue(self.operate('end_preview')['can_disconnect'])
        self.assertFalse(self.link.commands)
        for forbidden in ('--live','--neutral','--auto-start','sudo','pkill'):
            self.assertNotIn(forbidden, PREVIEW)

    def test_unowned_or_unknown_service_cannot_be_killed_or_replaced(self):
        for service in ('preview', 'legacy-live', 'timeout'):
            self.link.service = service
            self.c.refresh()
            view = self.c.snapshot()
            self.assertFalse(view['can_launch'] or view['can_close'] or view['can_select'])
            for action in ('launch', 'end_preview', 'stop'):
                with self.assertRaises(ValueError):
                    self.operate(action)

    def test_recheck_before_launch(self):
        self.link.service = 'live'
        with self.assertRaises(ValueError):
            self.operate('launch')
        self.assertFalse(self.link.owned)

    def test_selection_requires_service_and_runtime_and_ack(self):
        self.link.service = 'live'
        self.link.motion['gaits'] = self.link.motion['gaits'][:2]
        self.c.refresh()
        for name in ('perceptive_loco','decoupled_loco','teleop_pose_gripper','unknown'):
            with self.assertRaises(ValueError):
                self.operate('select', name)
        with self.assertRaises(ValueError):
            self.operate('start', 'walk')
        view = self.operate('select', 'walk')
        self.assertEqual(view['pending'], 'select')
        self.assertFalse(view['can_select'])
        self.link.motion['selected'] = 'walk'
        self.c.refresh()
        self.assertEqual(self.c.snapshot()['pending'], '')
        self.operate('start', 'walk')
        self.assertEqual(self.link.commands, [('select','walk'),('start','walk')])
        self.assertTrue(self.c.snapshot()['can_stop'])

    def test_command_directions_and_model_gains_use_independent_samples(self):
        self.link.service = 'live'
        desired = dict(vx=.3, vy=0., vtheta=-.4)
        effective = dict(vx=0., vy=0., vtheta=.1)
        self.link.motion.update(running=True, state='FOLLOWING', desired=desired)
        sample = dict(model_p=14, model_d=0, live_p=24, live_d=48, model_sample=True, age_s=.2)
        self.link.board.update(mode='walk', effective_velocity=effective, joints=['hip', 'arm', 'head', 'claw'],
                               servo_gains=[sample, dict(sample, model_sample=False), dict(sample, age_s=3), {}])
        self.c.refresh()
        data = self.c.snapshot()
        self.assertEqual(data['signals']['desired'], desired)
        self.assertEqual(data['board']['effective'], effective)
        self.assertEqual(data['board']['model_gains'], [
            ['hip',14,0,24,48], ['arm',14,0,None,None], ['head',14,0,None,None]])
        self.link.board['mode'] = 'neutral'
        self.c.refresh()
        self.assertEqual(self.c.snapshot()['board']['model_gains'], [])

    def test_visual_input_preserves_control_frame_independent_of_preview(self):
        self.link.motion.update(running=True, state='FOLLOWING', frame=27, target_valid=True,
                                error=.15, rate=-.2, vx_px_s=100., raw=.44, predicted=.42, height=.44)
        self.link.event=lambda:dict(live=True, frame=28, valid=True, state='tracking', ex_left=-.11,
                                    raw_height=.49, height_ratio=.48, motion=self.link.motion)
        self.c.refresh()
        view=self.c.snapshot()
        self.assertEqual((view['vision_input']['frame'],view['vision_input']['ex_left']),(28,-.11))
        sig=view['signals']
        self.assertTrue(sig['target_valid'])
        self.assertEqual((sig['frame'],sig['error'],sig['rate'],sig['vx_px_s'],sig['height']),
                         (27,.15,-.2,100.,.44))

    def test_optional_timing_uses_existing_reads_only(self):
        self.link.service = 'live'
        self.link.motion.update(cycle=dict(last=50), gap=dict(last=51))
        self.link.board.update(control_timing=dict(tx_gap_ms=20, watchdog_events=0),
                               mcu_diagnostic=dict(fault_count=4, fault_names=['host_watchdog']))
        self.c.refresh()
        view = self.c.snapshot()
        perf = view['performance']
        self.assertEqual(perf['runtime']['tx_gap_ms'], 20)
        self.assertEqual(perf['follow_gap']['last'], 51)
        self.assertEqual(perf['fault_count'], 4)
        self.assertTrue(view['can_start'])
        del self.link.board['control_timing']
        self.c.refresh()
        self.assertIsNone(self.c.snapshot()['performance']['runtime'])
        self.assertEqual(self.link.commands, [])

    def test_start_and_model_selection_are_separate(self):
        self.link.service = 'live'
        self.link.motion.update(can_select=False, selected='default')
        self.c.refresh()
        self.assertFalse(self.c.snapshot()['can_select'])
        self.assertTrue(self.c.snapshot()['can_start'])
        with self.assertRaises(ValueError):
            self.operate('select', 'walk')
        with self.assertRaises(ValueError):
            self.operate('start', 'walk')
        self.operate('start', 'default')
        self.assertEqual(self.link.commands, [('start', 'default')])

    def test_web_standby_allows_model_choice_while_disarmed(self):
        self.link.service = 'live'
        self.link.owned = True
        self.link.motion.update(standby=True, can_select=True, can_start=False)
        self.link.board.update(mode='disarmed', enabled=False, walk_ready=False)
        self.c.refresh()
        self.assertTrue(self.c.snapshot()['can_select'])
        self.assertFalse(self.c.snapshot()['can_start'])
        with self.assertRaises(ValueError):
            self.operate('start', 'default')
        self.operate('select', 'walk')
        self.assertEqual(self.link.commands, [('select','walk')])
        self.link.motion.update(selected='walk',can_start=True)
        self.c.refresh()
        self.assertFalse(self.c.snapshot()['can_start'])
        self.link.board.update(mode='neutral', enabled=True, walk_ready=True)
        self.c.refresh()
        self.assertTrue(self.c.snapshot()['can_start'])
        self.link.motion.update(running=True)
        with self.assertRaises(ValueError):
            self.operate('end_preview')

    def test_stop_needs_standby_confirmation(self):
        self.link.service = 'live'
        self.link.motion.update(state='FOLLOWING', running=True)
        self.link.board.update(mode='walk')
        self.c.refresh()
        with self.assertRaises(ValueError):
            self.operate('select', 'walk')
        self.assertEqual(self.operate('stop')['pending'], 'stop')
        self.link.motion.update(state='IDLE', running=False)
        self.c.refresh()
        self.assertTrue(self.c.snapshot()['can_stop'])
        self.link.board.update(mode='neutral')
        self.c.refresh()
        self.assertFalse(self.c.snapshot()['can_stop'])
        self.assertIn('已停止跟随', self.c.snapshot()['note'])
        self.assertEqual(self.link.commands, [('stop',None)])

    def test_lost_connection_does_not_claim_stop(self):
        self.link.service = 'live'
        self.link.motion.update(state='FOLLOWING', running=True)
        self.c.refresh()
        self.link.online = False
        self.c.refresh()
        view = self.c.snapshot()
        self.assertTrue(view['stale'] and view['can_stop'] and view['can_forget'])
        self.assertFalse(view['can_select'] or view['can_disconnect'])
        self.assertNotIn('已停止', view['note'])

    def test_stale_runtime_blocks_start_but_stop_works(self):
        self.link.service = 'live'
        self.c.refresh()
        self.c.stamp = monotonic()-4
        with self.assertRaises(ValueError):
            self.operate('start', 'default')
        self.link.motion.update(state='FOLLOWING', running=True)
        self.link.status = Mock(side_effect=ValueError('unreachable'))
        self.c.refresh()
        self.assertIsNone(self.c.snapshot()['board'])
        self.operate('stop')
        self.assertEqual(self.link.commands, [('stop',None)])

    def test_runtime_not_required_for_preview(self):
        self.link.status = Mock(side_effect=NotListening('1024'))
        view = self.operate('launch')
        self.assertIsNone(view['board'])
        self.assertFalse(view['gaits'])
        self.assertEqual(view['vision'], 'preview')

    def test_stale_session_token_and_other_windows(self):
        manager = DeviceManager(None, factory=Mock())
        manager.active = self.c
        for body in [dict(action='disconnect'), dict(action='launch', token='old'),
                     dict(action='stop', token='other'), dict(action='connect', ip=self.link.ip)]:
            with self.assertRaises(ValueError):
                manager.change(body)
        manager.factory.assert_not_called()
        self.assertEqual(self.link.service, 'off')

    def test_rehearsal_never_creates_ssh_session(self):
        out = make_output()
        observe(out)
        factory = Mock(side_effect=AssertionError('No SSH in rehearsal'))
        manager = DeviceManager(out, factory)
        self.addCleanup(manager.close)
        manager.change(dict(action='rehearse'))
        manager.active.refresh()
        view = manager.snapshot()
        self.assertTrue(view['simulated'])
        manager.change(dict(action='launch', token=view['token']))
        manager.active.refresh()
        self.assertTrue(manager.snapshot()['can_select'])
        factory.assert_not_called()


class WebStandby(unittest.TestCase):
    def args(self):
        args = make_output().args
        args.demo = False
        args.web_standby = True
        args.runtime_transport = 'http'  # This fixture injects the legacy HTTP API.
        args.headless = False
        args.no_wave = True
        args.camera_backend = 'mozi'
        args.model = Path(__file__)
        return args

    def test_startup_and_model_selection_no_motion(self):
        board = status(mode='disarmed', enabled=False, walk_ready=False, policies=POLICIES)
        calls = []

        def api(path, body=None):
            calls.append((path,body))
            return board

        def vision(args, preview_class, measure, switch_tracking, trace=None):
            out = measure.__self__
            end = monotonic()+1
            while not out.session.snapshot()['can_select'] and monotonic()<end:
                sleep(.01)
            self.assertTrue(out.session.snapshot()['can_select'])
            out.session.change('select','walk')
            self.assertEqual(out.session.intent(), (False,'walk',False))
            self.assertFalse(out.session.snapshot()['can_start'])
            with self.assertRaises(ValueError):
                out.session.change('start','walk')
            packet = out.next_packet(0, True)
            self.assertTrue(packet['live'] and packet['motion']['standby'])
            self.assertEqual(packet['motion']['selected'], 'walk')
            sleep(.08)
            self.assertFalse(out.motion_exited)

        with patch.object(follow.vision, 'prepare_models'), \
             patch.object(follow.vision, 'run', vision), patch.object(motion, 'api', api), \
                patch.object(motion, 'ensure_neutral', side_effect=AssertionError('no arm')):
            follow.run(self.args())
        self.assertTrue(calls)
        self.assertEqual(set(calls), {('status', None)})

    def test_explicit_start_only_after_neutral_and_existing_safety_checks(self):
        out = follow.PredictionOutput(self.args())
        send = Mock()
        monitor = motion.StatusMonitor(out.session, send)
        loop = motion.MotionLoop(out, send, monitor)

        def tick(**changes):
            s = status(policies=POLICIES, **changes)
            now = monotonic()
            profiles = registry(POLICIES)
            out.session.observe(s, now, now, profiles)
            monitor.latest = now, s, profiles
            loop.tick(monotonic())

        tick(mode='disarmed',enabled=False,walk_ready=False)
        out.session.change('select','walk')
        with self.assertRaises(ValueError):
            out.session.change('start','walk')
        tick()
        self.assertTrue(out.session.snapshot()['can_start'])
        send.assert_not_called()
        out.session.change('start','walk')
        with self.assertRaises(RuntimeError):
            tick(imu_sample_fresh=False)
        send.assert_not_called()


class Transport(unittest.TestCase):
    def test_only_private_literal_addresses(self):
        for ip in ('localhost', '10.0.0.9:22', '192.168.110.144/24', '127.0.0.1',
                   '169.254.169.254', '224.0.0.1', '8.8.8.8', '::1', '192.168.1.255'):
            with self.assertRaises(ValueError):
                validate(ip, 'arduino')
        with self.assertRaises(ValueError):
            validate('192.168.110.144', 'root -o')
        validate('192.168.110.144','arduino')

    def test_unknown_host_requires_verified_pin(self):
        key = Mock()
        key.asbytes.return_value = b'fixture'
        with self.assertRaises(Untrusted) as raised:
            PinnedHost('').missing_host_key(None, 'robot', key)
        pin = raised.exception.fingerprint
        PinnedHost(pin).missing_host_key(None, 'robot', key)
        key.asbytes.return_value = b'changed'
        with self.assertRaises(HostChanged):
            PinnedHost(pin).missing_host_key(None, 'robot', key)

    def test_password_only_no_agent_or_keys(self):
        with patch('paramiko.SSHClient') as client:
            with self.assertRaisesRegex(ValueError,'SSH 密码'):
                RobotLink('192.168.110.144')
            client.assert_not_called()
            RobotLink('192.168.110.144', password='fixture')
            opts = client.return_value.connect.call_args.kwargs
            self.assertFalse(opts['allow_agent'] or opts['look_for_keys'])

    def test_no_password_in_error(self):
        with patch('paramiko.SSHClient') as client:
            client.return_value.connect.side_effect = OSError('fixture-password')
            with self.assertRaises(ValueError) as error:
                RobotLink('192.168.110.144', password='fixture-password')
            self.assertNotIn('fixture-password', str(error.exception))
            client.return_value.close.assert_called_once()

    def test_fixed_http_routes(self):
        robot = RobotLink.__new__(RobotLink)
        robot.transport = MagicMock()
        channel = robot.transport.open_channel.return_value.__enter__.return_value

        def message(body):
            channel.makefile.return_value = io.BytesIO(
                b'HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n'+body)
        message(b'{"mode":"neutral"}')
        self.assertEqual(robot.status()['mode'], 'neutral')
        self.assertEqual(robot.transport.open_channel.call_args.args[1], ('127.0.0.1',1024))
        message(b'data: {"live":true}\n\n')
        self.assertTrue(robot.event()['live'])
        message(b'{}')
        robot.control('stop', None)
        post = channel.sendall.call_args.args[0]
        self.assertIn(b'POST /follow/control HTTP/1.1', post)
        self.assertIn(b'Origin: http://127.0.0.1:8766', post)
        self.assertEqual(json.loads(post.partition(b'\r\n\r\n')[2]), {'action':'stop'})
        with self.assertRaises(ValueError):
            robot.control('command', 'walk')
        message(b'<html>test</html>')
        with self.assertRaises(ValueError):
            robot.image()


    def test_image_header_uses_only_recognition_fields(self):
        robot = RobotLink.__new__(RobotLink)
        robot.transport = MagicMock()
        channel = robot.transport.open_channel.return_value.__enter__.return_value
        channel.makefile.return_value = io.BytesIO(
            b'HTTP/1.1 200 OK\r\nX-Tracking: {"frame":9,"status":"tracking","box":[0,1,2,3],"other":10}\r\n'
            b'Connection: close\r\n\r\n\xff\xd8\xff\xd9')
        payload, info = robot.image()
        self.assertEqual(info, dict(frame=9,status='tracking',box=[0,1,2,3]))
        self.assertIn(b'GET /live.jpg?tracking=1 ',channel.sendall.call_args.args[0])


class DeviceWeb(unittest.TestCase):
    def setUp(self):
        self.out = make_output()
        observe(self.out)
        self.out.devices = DeviceManager(self.out, factory=Mock(side_effect=Untrusted('fake-fingerprint')))
        self.addCleanup(self.out.close)
        view = follow.three_view(follow.vision.Preview, self.out)()
        self.http = ThreadingHTTPServer(('127.0.0.1',0), view.handler())
        self.addCleanup(self.http.server_close)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.addCleanup(self.http.shutdown)

    def request(self, path, data=None, origin=None, trusted=True):
        host = '127.0.0.1:'+str(self.http.server_port)
        headers = {'Origin': origin or 'http://'+host, 'Content-Type': 'application/json'}
        if trusted:
            headers['X-Follow-Request'] = 'control'
        conn = http.client.HTTPConnection(host, timeout=2)
        try:
            conn.request('GET' if data is None else 'POST', path, json.dumps(data) if data else None, headers)
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    def test_origin_routes_and_secret_handling(self):
        self.assertIn(b'data-devices', self.request('/')[1])
        route = '/device/control'
        data = dict(action='connect', ip='192.168.110.144', password='secret')
        self.assertEqual(self.request('/device/status', trusted=False)[0], 403)
        self.assertEqual(self.request(route, data, 'http://bad.invalid')[0], 403)
        self.assertEqual(self.request(route, dict(data,command='no'))[0], 400)
        self.out.devices.factory.assert_not_called()
        code, body = self.request(route, data)
        self.assertEqual(code, 409)
        self.assertNotIn(b'secret', body)
        self.assertIn(b'fake-fingerprint', body)
        self.assertIsNone(json.loads(self.request('/device/status')[1])['token'])
        self.assertEqual(self.request(route, dict(action='rehearse'))[0], 200)
        view = json.loads(self.request('/device/status')[1])
        self.assertTrue(view['token'] and view['simulated'])
        self.assertEqual(self.request('/device/live.jpg')[0], 409)
        self.assertEqual(self.request('/follow/control', dict(action='start', value='default'))[0], 409)
        self.assertEqual(self.request(route, dict(action='disconnect', token=view['token']))[0], 200)

    def test_detection_and_tracking_frames_never_mix(self):
        import numpy as np
        view = follow.three_view(follow.vision.Preview, self.out)()
        def frame(number, stamp):
            return follow.vision.Frame(number, stamp, np.zeros((60,80,3),dtype=np.uint8))
        view.put('live',frame(23,2.),dict(frame=23,status='waiting'))
        view.put('yolo',frame(20,1.7),dict(frame=20,boxes=[[-1,4,5,45,50,.9]],phase='pose'))
        self.assertEqual(view.tracking_jpeg()[1]['frame'],20)
        view.put('live',frame(24,2.1),dict(frame=24,status='tracking',box=[6,5,47,50]))
        self.assertEqual(view.tracking_jpeg()[1]['frame'],24)
        self.assertNotIn('boxes',view.tracking_jpeg()[1])
        view.put('live',frame(40,3.8),dict(frame=40,status='lost'))
        self.assertEqual(view.tracking_jpeg()[1]['frame'],40)

    def test_opt_in(self):
        self.out.devices = None
        self.assertNotIn(b'data-devices', self.request('/')[1])
        self.assertEqual(self.request('/device/status')[0], 404)
        self.assertEqual(self.request('/device/control', dict(action='connect'))[0], 404)
