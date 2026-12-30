"""Offline transport tests. No camera, hardware or Docker daemon required."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from motion_follow_me import follow
from motion_follow_me.config import timing as tm
from motion_follow_me.mozi import motion, rpc_transport as tr, rpc_worker as worker
from motion_follow_me.session import FollowSession
from motion_follow_me.tests.test_neutral import status

CMD = dict(vx=.20, vy=.02, vtheta=-.25)
PORTS = '0.0.0.0:1024->1024/tcp, [::]:1024->1024/tcp'
CID = 'b' * 64


def docker_argv(rows):
    result = SimpleNamespace(stdout=rows, returncode=0)
    with patch.dict(os.environ, DOCKER_HOST='unix:///var/run/docker.sock'), \
            patch.object(tr.subprocess, 'run', return_value=result):
        return tr.docker_command()


class Adapter(unittest.TestCase):
    def connect(self, reader, writer):
        clients = SimpleNamespace(RpcClient=Mock(side_effect=[reader, writer]))
        with patch.dict(sys.modules, {'mozi.rpc': clients}), patch.object(worker, 'socket_path'):
            link = worker.RuntimeRPC(.5, .12)
        self.addCleanup(link.close)
        return link

    def test_alpha_caches_static_fragment_and_refreshes_models(self):
        def fragment(name):
            return json.dumps(dict(policies=[dict(name=name, role='velocity')],
                                   battery_low_warn_v=7.1))[1:-1]
        reader, writer = Mock(), Mock()
        dynamic = status()
        del dynamic['battery_low_warn_v']  # Static only in the original alpha API.
        reader.call.side_effect = [
            TypeError("status_payload() got an unexpected keyword argument 'follow_only'"),
            (dynamic, 1, fragment('walk')),
            (dynamic, 1, None),
            (dynamic, 2, fragment('posture_loco'))]
        link = self.connect(reader, writer)
        self.assertFalse(link.compact)
        self.assertEqual(link.status()['policies'][0]['name'], 'walk')
        new = link.status()
        self.assertEqual(new['policies'][0]['name'], 'posture_loco')
        self.assertEqual(new['battery_low_warn_v'], 7.1)
        self.assertEqual(reader.call.call_args_list, [
            call('status_payload', follow_only=True), call('status_payload', static_version=None),
            call('status_payload', static_version=1), call('status_payload', static_version=1)])
        link.command(CMD)
        writer.call.assert_called_once_with('command', **CMD)

    def test_unknown_typeerror_is_not_a_version_probe(self):
        reader = Mock()
        reader.call.side_effect = TypeError('runtime internal error')
        with self.assertRaisesRegex(TypeError, 'runtime internal error'):
            self.connect(reader, Mock())
        self.assertEqual(reader.call.call_count, 1)

    def test_compact_and_owner_capabilities_are_independent(self):
        for tagged in (False, True):
            with self.subTest(tagged=tagged):
                reader, writer = Mock(), Mock()
                extra = dict(velocity_owner='follow') if tagged else {}
                reader.call.return_value = status(policies=[], **extra), None, None
                link = self.connect(reader, writer)
                self.assertEqual(link.profile, dict(compact=True, tagged=tagged))
                tagged_cmd = dict(CMD, follow_id='operator')
                with self.assertRaises(ValueError):
                    link.command(CMD if tagged else tagged_cmd)
                body = tagged_cmd if tagged else CMD
                link.command(body)
                writer.call.assert_called_once_with('command', **body)

    def test_native_socket_must_be_private(self):
        with tempfile.TemporaryDirectory() as folder, socket.socket(socket.AF_UNIX) as sock:
            path = str(Path(folder)/'control.sock')
            sock.bind(path)
            with patch.dict(os.environ, MOZI_RPC_SOCKET=path):
                os.chmod(path, 0o600)
                self.assertEqual(worker.socket_path(), path)
                os.chmod(path, 0o666)
                with self.assertRaises(RuntimeError):
                    worker.socket_path()

    def test_published_container_is_unique_and_local(self):
        good = CID+' '+PORTS+'\n'
        other = 'c'*64+' 0.0.0.0:11024->1024/tcp\n'
        argv = docker_argv(other+good)
        self.assertIn(CID, argv)
        self.assertIn('-i', argv)
        self.assertNotIn('-t', argv)
        for rows in (other, good+good):
            with self.assertRaises(tr.RPCDisconnected):
                docker_argv(rows)
        with patch.dict(os.environ, DOCKER_HOST='tcp://remote:2375'):
            with self.assertRaises(tr.RPCDisconnected):
                tr.docker_command()

    def test_failed_write_never_replayed_or_downgraded(self):
        http, backend = Mock(), Mock()
        route = tr.RPCTransport(http)
        route.backend = backend
        route('mode', {'mode':'walk'})
        backend.command.side_effect = TimeoutError('outcome unknown')
        with self.assertRaises(tr.RPCDisconnected):
            route('command', CMD)
        for op, body in [('command', motion.ZERO), ('mode', {'mode':'neutral'}), ('status', None)]:
            with self.assertRaises(tr.RPCDisconnected):
                route(op, body)
        backend.command.assert_called_once_with(CMD)
        http.assert_called_once_with('mode', {'mode':'walk'})

    def test_default_cli_uses_rpc_before_enabling(self):
        link = Mock(side_effect=[status(mode='disarmed', enabled=False), {}, status()])
        argv = ['follow.py', '--camera-backend', 'mozi', '--neutral']
        with patch.dict(os.environ, MOZI_FOLLOW_TRANSPORT='rpc'), patch.object(sys, 'argv', argv), \
                patch.object(follow, 'FollowLog'), patch.object(follow.vision, 'prepare_models'), \
                patch.object(follow.vision, 'run'), patch.object(motion, 'sleep'), \
                patch.object(motion, 'RPCTransport', return_value=link), \
                patch.object(motion, 'api', side_effect=AssertionError('HTTP')):
            follow.main()
        link.connect.assert_called_once()
        self.assertEqual(link.call_args_list, [
            call('status'), call('mode', {'mode':'neutral'}), call('status')])
        link.close.assert_called_once()

    def test_board_launcher_defaults_to_rpc_and_only_reads_in_standby(self):
        backend = Mock()
        backend.status.return_value = status(policies=[], mode='disarmed', enabled=False)
        backend.command.side_effect = AssertionError('no command in standby')
        def connect(route):
            route.backend = backend
        def preview(args, **options):
            session = options['measure'].__self__.session
            until = monotonic() + 1.
            while not session.snapshot()['can_select'] and monotonic() < until:
                sleep(.01)
            self.assertTrue(session.snapshot()['can_select'])
            self.assertFalse(session.snapshot()['can_start'])
        argv = ['follow.py', '--camera-backend', 'mozi', '--web-standby']
        with patch.dict(os.environ), patch.object(sys, 'argv', argv), \
                patch.object(follow, 'FollowLog'), patch.object(follow.vision, 'prepare_models'), \
                patch.object(follow.vision, 'run', side_effect=preview) as vision, \
                patch.object(tr.RPCTransport, 'connect', connect), patch('signal.signal'), \
                patch.object(motion, 'api', side_effect=AssertionError('no HTTP in standby')) as http:
            os.environ.pop('MOZI_FOLLOW_TRANSPORT', None)
            follow.main()
        vision.assert_called_once()
        self.assertTrue(backend.status.called)
        backend.command.assert_not_called()
        backend.close.assert_called_once()
        http.assert_not_called()

    def test_standby_reconnect_clears_old_intent_and_does_not_rearm(self):
        out = SimpleNamespace(session=FollowSession(SimpleNamespace(web_standby=True)), closed=Event())
        out.session.requested = True
        http = Mock(side_effect=AssertionError('HTTP'))
        route = tr.RPCTransport(http)
        first, second = Mock(), Mock()
        first.status.side_effect = ConnectionError('socket disappeared')
        second.status.return_value = status(policies=[])
        route.backend = first
        def reconnect():
            route.backend, route.failed = second, False
        with patch.object(route, 'connect', side_effect=reconnect), patch.object(tm, 'RPC_RECONNECT', .01):
            thread = Thread(target=motion.run, args=(out, route))
            thread.start()
            try:
                deadline = monotonic()+2.
                while not second.status.called and monotonic() < deadline:
                    sleep(.01)
                self.assertTrue(second.status.called)
                self.assertFalse(out.session.intent()[0])
                self.assertFalse(out.session.failed)
                self.assertEqual(out.session.phase, 'IDLE')
            finally:
                out.closed.set()
                thread.join(2.)
                route.close()
        self.assertFalse(thread.is_alive())
        for obj in (first, second):
            obj.command.assert_not_called()
        http.assert_not_called()


ROOT = Path(os.environ.get('MOZI_FOLLOW_RUNTIME', Path(__file__).resolve().parents[3]/'mozi/mozi_runtime_follow'))
SDK = ROOT/'python/mozi/rpc.py'


@unittest.skipUnless(SDK.is_file(), 'Set MOZI_FOLLOW_RUNTIME to test the real Unix RPC socket')
class Worker(unittest.TestCase):
    """Run the exact docker exec payload in a local Python process with the real SDK."""
    @contextmanager
    def pipe(self, read, command):
        spec = spec_from_file_location('test_mozi_rpc', SDK)
        rpc = module_from_spec(spec)
        spec.loader.exec_module(rpc)
        server = rpc.RpcServer(rpc.socket_path(), {'status_payload':read, 'command':command}).start()
        try:
            argv = docker_argv(CID+' '+PORTS)
            local = [sys.executable, *argv[argv.index('python3')+1:]]
            with patch.dict(os.environ, MOZI_RPC_SOCKET=server.path, PYTHONPATH=str(ROOT/'python')), \
                    patch.object(tr, 'docker_command', return_value=local):
                channel = tr.DockerRPC()
            try:
                yield channel
            finally:
                channel.close()
                self.assertIsNotNone(channel.proc.poll())
        finally:
            server.close()

    def test_legacy_runtime_round_trip(self):
        versions = []
        def read(*, static_version=None):
            versions.append(static_version)
            return status(), 5, '"policies":[]' if static_version is None else None
        write = Mock(return_value={'velocity':CMD})
        with self.pipe(read, write) as pipe:
            self.assertFalse(pipe.profile['compact'])
            self.assertEqual(pipe.status()['policies'], [])
            self.assertEqual(pipe.command(CMD), {'velocity':CMD})
            self.assertEqual(versions, [None, 5])
            write.assert_called_once_with(**CMD)

    def test_status_and_velocity_are_independent(self):
        probed, waiting, release = Event(), Event(), Event()
        def read(*, follow_only):
            if not probed.is_set():
                probed.set()
            else:
                waiting.set()
                release.wait(1.)
            return status(velocity_owner='follow', policies=[]), None, None
        write = Mock(return_value={'velocity':CMD})
        with self.pipe(read, write) as pipe, ThreadPoolExecutor(1) as pool:
            snapshot = pool.submit(pipe.status)
            try:
                self.assertTrue(waiting.wait(1.))
                tagged = dict(CMD, follow_id='session-1')
                self.assertEqual(pipe.command(tagged)['velocity'], CMD)
                self.assertFalse(snapshot.done())
                write.assert_called_once_with(**tagged)
            finally:
                release.set()
            self.assertEqual(snapshot.result()['velocity_owner'], 'follow')

    def test_timeout_drops_delayed_reply_and_prohibits_next_write(self):
        release = Event()
        def hold(**_):
            release.wait(1.)
            return {'velocity':CMD}
        write = Mock(side_effect=hold)
        read = Mock(return_value=(status(policies=[]), None, None))
        with self.pipe(read, write) as pipe:
            try:
                with self.assertRaises(tr.RPCDisconnected):
                    pipe.command(CMD)
                with self.assertRaises(tr.RPCDisconnected):
                    pipe.command(motion.ZERO)
            finally:
                release.set()
        write.assert_called_once_with(**CMD)

    def test_tag_rejection_is_never_retried_untagged(self):
        write = Mock(side_effect=ValueError('owner changed'))
        read = Mock(return_value=(status(velocity_owner='follow', policies=[]), None, None))
        with self.pipe(read, write) as pipe:
            with self.assertRaisesRegex(tr.RPCDisconnected, 'owner changed'):
                pipe.command(dict(CMD, follow_id='old'))
        write.assert_called_once_with(**CMD, follow_id='old')
