"""Two persistent RPC lanes, sharing one local Docker exec when necessary."""
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from threading import Lock, Thread
from time import monotonic

from ..config import timing as tm
from .rpc_worker import RuntimeRPC


class RPCDisconnected(RuntimeError):
    """The write outcome may be unknown. Discard this session and all pending data."""


def docker_command():
    # Never target a remote Docker context: mode requests go to localhost:1024.
    daemon = os.environ.get('DOCKER_HOST') or 'unix:///var/run/docker.sock'
    if not daemon.startswith('unix:///'):
        raise RPCDisconnected('跟随只允许本机 Docker Unix 套接字')
    docker = ['docker', '--host', daemon]
    result = subprocess.run(
        docker + ['ps', '--no-trunc', '--format', '{{.ID}} {{.Ports}}'],
        capture_output=True, text=True, timeout=tm.RPC_START_TIMEOUT)
    if result.returncode:
        raise RPCDisconnected('无法查询本机 Docker，请确认运行用户有访问权限')
    ids = []
    for line in result.stdout.splitlines():
        cid, _, ports = line.partition(' ')
        if (re.fullmatch('[0-9a-f]{64}', cid)
                and re.search(r'(?:^|, )(?:0\.0\.0\.0|127\.0\.0\.1):1024->1024/tcp(?:,|$)', ports)):
            ids.append(cid)
    if len(ids) != 1:
        raise RPCDisconnected(f'无法确定本机 1024 端口的唯一 Runtime 容器（找到 {len(ids)} 个）')
    source = Path(__file__).with_name('rpc_worker.py').read_text(encoding='utf-8')
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else []
    # No shell interpolation, host mounts, files inside the image, or ports.
    return docker + ['exec', '-i', '--workdir', '/app/python', ids[0],
                     'python3', '-B', '-S', '-u', '-c', source,
                     str(tm.RPC_STATUS_TIMEOUT), str(tm.COMMAND_TIMEOUT), json.dumps(cpus)]


class DockerRPC:
    """One outstanding request per kind. A lost response invalidates both lanes."""
    def __init__(self):
        self._replies = {kind: Queue() for kind in ('ready', 'status', 'command')}
        self._write = Lock()
        self.error = None
        self.proc = subprocess.Popen(docker_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.reader = Thread(target=self._receive, name='mozi-rpc-pipe', daemon=True)
        self.reader.start()
        try:
            self.profile = self._wait('ready', tm.RPC_START_TIMEOUT)
        except BaseException:
            self.close()
            raise

    def _receive(self):
        reason = 'Runtime RPC 工作进程已退出'
        try:
            for line in self.proc.stdout:
                op, value = json.loads(line)
                if op not in self._replies:
                    reason = str(value) or 'Runtime 拒绝了 RPC 请求'
                    break
                self._replies[op].put(value)
        except (ValueError, TypeError, OSError) as exc:
            reason = f'无法读取 Runtime RPC 回复 · {exc}'
        finally:
            self.error = reason
            for queue in self._replies.values():
                queue.put(None)

    def _wait(self, op, seconds):
        try:
            result = self._replies[op].get(timeout=max(0., seconds))
        except Empty:
            self.error = f'Runtime RPC {op} 超时'
            raise RPCDisconnected(self.error) from None
        if self.error or not isinstance(result, dict):
            raise RPCDisconnected(self.error or 'RPC 回复格式错误')
        return result

    def _call(self, op, body, timeout):
        deadline = monotonic() + timeout
        line = json.dumps([op, body, deadline], allow_nan=False).encode() + b'\n'
        with self._write:
            if self.error:
                raise RPCDisconnected(self.error)
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
        return self._wait(op, deadline - monotonic())

    def status(self):
        return self._call('status', None, tm.RPC_STATUS_TIMEOUT)

    def command(self, body):
        return self._call('command', body, tm.COMMAND_TIMEOUT)

    def close(self):
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=tm.THREAD_WAIT)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=tm.THREAD_WAIT)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.reader.join(timeout=tm.THREAD_WAIT)
        self.proc.stdout.close()


class RPCTransport:
    """One lifetime per controller. Never send a failed RPC again via HTTP."""
    def __init__(self, http):
        self.http = http
        self.backend = None
        self._reads = Lock()
        self.failed = False

    def connect(self):
        try:
            if os.environ.get('MOZI_RPC_SOCKET') or Path('/app/python/mozi/rpc.py').is_file():
                self.backend = RuntimeRPC(tm.RPC_STATUS_TIMEOUT, tm.COMMAND_TIMEOUT)
            else:
                self.backend = DockerRPC()
        except (ImportError, OSError, RuntimeError, TypeError, ValueError, subprocess.SubprocessError) as exc:
            raise RPCDisconnected(f'连接 Runtime RPC 失败 · {exc}') from exc
        self.failed = False
        profile = self.backend.profile
        print(f"[motion] {type(self.backend).__name__} compact={profile['compact']} "
              f"follow_id={profile['tagged']}", file=sys.stderr, flush=True)

    def __call__(self, endpoint, body=None):
        if self.failed or self.backend is None:
            raise RPCDisconnected('Runtime RPC 会话已失效')
        if isinstance(self.backend, DockerRPC) and self.backend.error:
            self.failed = True
            raise RPCDisconnected(self.backend.error)
        if endpoint == 'mode':
            return self.http(endpoint, body)
        try:
            if endpoint == 'status' and body is None:
                # The final park check can overlap the periodic reader.
                with self._reads:
                    return self.backend.status()
            if endpoint == 'command':
                return self.backend.command(body)
            raise ValueError(f'不支持的运控接口 {endpoint}')
        except Exception as exc:
            self.failed = True
            raise RPCDisconnected(f'Runtime RPC {endpoint} 中断 · {exc}') from exc

    def close(self):
        backend, self.backend = self.backend, None
        if backend is not None:
            backend.close()
