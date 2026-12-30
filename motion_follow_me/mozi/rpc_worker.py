"""Local Runtime adapter, also sent as source to one long-lived 'docker exec -i'.

Keep this file self-contained. Only the installed mozi.rpc client touches the
private pickle socket. The host pipe allows two operations and carries JSON.
"""
import json
import os
from pathlib import Path
import stat
import sys
from threading import Lock
from time import monotonic


# The full alpha snapshot also contains diagnostics and joint arrays. Only pass
# the fields used by the follow controller, safety checks and session UI.
FIELDS = """
mode enabled healthy fault health_blockers runaway_needs_neutral feedback_degraded
imu_sample_fresh projected_gravity battery_min_v battery_low_warn_v servo_max_temp_c
servo_temp_warn_c servo_errors gyro_drift_warning neutral_remaining_s walk_ready
walk_blockers active_velocity_policy input_fresh velocity_owner requested_velocity
effective_velocity policy_inference_ms joint_test posture_control reach_control
upper_body_control service_pending held_joints run
""".split()


def socket_path():
    """Do not guess between runtimes or connect to another user's socket."""
    explicit = os.environ.get('MOZI_RPC_SOCKET')
    paths = [Path(explicit)] if explicit else Path('/tmp').glob('mozi-rpc-*/control.sock')
    found = []
    for path in paths:
        if not path.is_absolute():
            continue
        try:
            parent, sock = path.parent.lstat(), path.lstat()
        except FileNotFoundError:
            continue
        if (stat.S_ISDIR(parent.st_mode) and stat.S_IMODE(parent.st_mode) == 0o700
                and stat.S_ISSOCK(sock.st_mode) and stat.S_IMODE(sock.st_mode) == 0o600
                and parent.st_uid == sock.st_uid == os.geteuid()):
            found.append(str(path))
    if len(found) != 1:
        raise RuntimeError(f'无法确定唯一的 Mozi 私有 RPC 套接字（找到 {len(found)} 个）')
    return found[0]


class RuntimeRPC:
    def __init__(self, status_timeout, command_timeout):
        from mozi.rpc import RpcClient

        path = socket_path()
        self.reader = RpcClient(path, timeout=status_timeout)
        self.writer = RpcClient(path, timeout=command_timeout)
        self.version = self.static = None
        self.compact = True
        self.tagged = None
        try:
            # Negotiate with a read only. Never retry a command without its ID.
            try:
                snapshot, _, _ = self.reader.call('status_payload', follow_only=True)
            except TypeError as exc:
                if "unexpected keyword argument 'follow_only'" not in str(exc):
                    raise
                self.compact = False
                snapshot = self._full()
            self.tagged = 'velocity_owner' in snapshot
            self._project(snapshot)
        except BaseException:
            self.close()
            raise

    @property
    def profile(self):
        return dict(compact=self.compact, tagged=self.tagged)

    def _full(self):
        dynamic, version, fragment = self.reader.call('status_payload', static_version=self.version)
        # The Runtime sends a JSON object without its enclosing braces.
        if fragment is not None:
            self.static = json.loads('{' + fragment + '}')
            self.version = version
        elif self.static is None or version != self.version or version is None:
            raise RuntimeError('Runtime 静态状态版本不匹配')
        return {**self.static, **dynamic}

    def _project(self, status):
        if ('velocity_owner' in status) != self.tagged:
            raise RuntimeError('Runtime 控制权接口已改变')
        result = {k: status[k] for k in FIELDS if k in status}
        result['policies'] = [
            {k: p[k] for k in ('name', 'role', 'command_limits') if k in p}
            for p in status['policies'] if p.get('role') == 'velocity'
        ]
        return result

    def status(self):
        if self.compact:
            snapshot, _, _ = self.reader.call('status_payload', follow_only=True)
        else:
            snapshot = self._full()
        return self._project(snapshot)

    def command(self, body):
        axes = {'vx', 'vy', 'vtheta'}
        if self.tagged:
            axes.add('follow_id')
        if not isinstance(body, dict) or body.keys() != axes or (self.tagged and not body['follow_id']):
            raise ValueError('速度参数与 Runtime 控制权接口不匹配')
        return self.writer.call('command', **body)

    def close(self):
        self.reader.close()
        self.writer.close()


def serve():
    from concurrent.futures import ThreadPoolExecutor

    # Docker exec does not inherit Follow's CPU affinity. Respect the local
    # CPU set as well as any restrictions already applied by the container.
    if hasattr(os, 'sched_getaffinity') and len(sys.argv) > 3:
        cpus = os.sched_getaffinity(0).intersection(json.loads(sys.argv[3]))
        if cpus:
            os.sched_setaffinity(0, cpus)
    output = Lock()

    def reply(op, value):
        line = json.dumps([op, value], ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        with output:
            print(line, flush=True)

    def read_status():
        try:
            reply('status', runtime.status())
        except Exception as exc:
            reply('error', str(exc))

    runtime = RuntimeRPC(float(sys.argv[1]), float(sys.argv[2]))
    try:
        reply('ready', runtime.profile)
        # The host allows one outstanding call per kind. A slow status read
        # must never queue a velocity. Execute commands on the stdin thread.
        with ThreadPoolExecutor(max_workers=1) as reader:
            for line in sys.stdin:
                op, body, deadline = json.loads(line)
                if op == 'status':
                    reader.submit(read_status)
                elif op == 'command':
                    if monotonic() >= deadline:
                        raise TimeoutError('速度请求到达工作进程时已过期')
                    try:
                        reply(op, runtime.command(body))
                    except (ValueError, TypeError) as exc:
                        reply('rejected', str(exc))
                else:
                    raise ValueError('未知 RPC 操作')
    finally:
        runtime.close()


if __name__ == '__main__':
    try:
        serve()
    except Exception as error:
        print(json.dumps(['error', str(error)]), flush=True)
        sys.exit(1)
