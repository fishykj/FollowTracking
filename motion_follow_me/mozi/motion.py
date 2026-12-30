"""Mozi 工作台接口。启动进入 neutral，有移动需求时切 walk，按心跳下发最新指令。"""
from collections import deque
from threading import Event, Thread
from http.client import HTTPException
from secrets import token_hex
import sys
from time import monotonic, sleep

from motion_follow_me.controller.control import Decision, FollowController
from vision_follow_me.utils.cpu import pin
from motion_follow_me.controller.gaits import DEFAULT, Velocity, registry, select
from vision_follow_me import TargetState
from ..config import timing as tm

from .api import api
from .rpc_transport import RPCDisconnected, RPCTransport
from .safety import _check_start, check_robot, start_blocker

ZERO = Velocity().body()


def ensure_neutral(*, live, policy=DEFAULT, request=None):
    request = request or api
    s = request('status')
    _check_start(s, require_upright=live)
    if live:
        select(registry(s.get('policies', [])), policy)
    if s['mode'] == 'disarmed' and not s['enabled']:
        request('mode', {'mode': 'neutral'})
    elif s['mode'] != 'neutral':
        raise RuntimeError('机器人非空闲状态')
    deadline = monotonic() + tm.NEUTRAL_TIMEOUT
    while monotonic() < deadline:
        sleep(.2)
        s = request('status')
        if s['mode'] != 'neutral':
            raise RuntimeError('已退出 neutral')
        _check_start(s, require_upright=live)
        if (s['enabled'] and not s['neutral_remaining_s'] and 'neutral_ramping' not in s['walk_blockers']
                and (not live or s['walk_ready'])):
            return
    raise RuntimeError(f"等待 neutral 超时 {s['walk_blockers']}")


class StatusExpired(RuntimeError):
    """No usable fresh status. Never authorizes a mode or velocity write."""


class StatusMonitor(Thread):
    """Exactly one status request in flight. Never hold a session lock over I/O."""
    def __init__(self, session, request):
        super().__init__(name='mozi-status', daemon=True)
        self.session, self.request = session, request
        self.done = Event()
        self.latest = None

    def run(self):
        try:
            pin(self.session.cpu.get('vision'))
            while not self.done.is_set():
                started = monotonic()
                try:
                    s = self.request('status')
                except RPCDisconnected:
                    raise
                except (OSError, RuntimeError, ValueError, HTTPException) as exc:
                    if not self.session.standby and not isinstance(exc, TimeoutError):
                        raise
                    with self.session.lock:
                        if (self.session.requested or self.session.stopping) and not isinstance(exc, TimeoutError):
                            raise
                        self.session.status_error = True
                    self.latest = StatusExpired('板端状态请求超时') if isinstance(exc, TimeoutError) else exc
                    self.done.wait(tm.STATUS_PERIOD)
                    continue
                ended = monotonic()
                gaits = registry(s.get('policies', []))
                self.latest = started, s, gaits
                self.session.observe(s, started, ended, gaits, start_blocker(s))
                self.done.wait(max(.01, tm.STATUS_PERIOD-(monotonic()-started)))
        except Exception as exc:
            self.latest = exc

    def read(self, now):
        sample = self.latest
        if isinstance(sample, (StatusExpired, RPCDisconnected)):
            raise sample
        if isinstance(sample, Exception):
            raise RuntimeError(f'状态线程异常 · {sample}') from sample
        if sample and now-sample[0] >= tm.STATUS_MAX_AGE:
            raise StatusExpired(f'板端状态已过期 · {(now-sample[0])*1000:.0f} ms')
        return sample


def owns(s, gait, commands):
    return (s['enabled'] and s['mode'] == 'walk' and s['active_velocity_policy'] == gait.policy
            and s.get('velocity_owner', 'follow') == 'follow'
            and (not s['input_fresh'] or s['requested_velocity'] in commands))


class MotionLoop:
    """The only writer. Status polling is concurrent, no velocity queue or catch-up."""
    def __init__(self, output, request, monitor):
        self.output, self.session = output, output.session
        self.request, self.monitor = request, monitor
        self.controller = FollowController(self.session.yaw_sign)
        self.gait = None
        self.after = monotonic()
        self.history = deque(maxlen=16)
        self.last_tick = None
        self.lost_ownership = self.parking = False
        self.follow_id = None
        self.pending = None
        self.entering = False
        self.zero_due = 0.

    def commands_during(self, started):
        # A timed-out POST may have been applied or dropped. Keep the last
        # confirmed command as a candidate until the next acknowledged write.
        candidates = [] if self.pending is None else [self.pending]
        for at, body, confirmed in reversed(self.history):
            candidates.append(body)
            if confirmed and at < started:
                break
        return candidates

    def tag(self, body):
        # Keep the wire identity separate from the three velocity axes in history/UI.
        return dict(body, follow_id=self.follow_id) if self.follow_id else body

    def send(self, body):
        self.pending = body  # A timed-out request may still have been applied.
        try:
            self.request('command', self.tag(body))
        except TimeoutError:
            self.session.trace('send_timeout', attempted=body)
            # Match an overlapping status read even after a subsequent zero is accepted.
            self.history.append((monotonic(), body, False))
            raise
        self.pending = None
        at = monotonic()
        self.history.append((at, body, True))
        return at

    def park(self):
        if self.gait is None or self.lost_ownership or self.parking:
            return
        # Never retry an ambiguous mode switch from the finally block.
        self.parking = True
        if self.entering:
            # Stop can race a lost walk reply. Do not claim an untagged walk.
            status = self.request('status')
            if status['mode'] == 'neutral':
                self.gait = self.follow_id = None
                self.parking = self.entering = False
                return
            if not self.follow_id or not owns(status, self.gait, [ZERO]):
                self.lost_ownership = True
                raise RuntimeError('停车时无法确认步态控制权')
        # Stop on our next tick, without waiting for a potentially slow status read.
        # A newly observed different owner must never be overridden.
        sample = self.monitor.latest
        if isinstance(sample, tuple) and sample[0] >= self.after:
            if not owns(sample[1], self.gait, self.commands_during(sample[0])):
                self.lost_ownership = True
                raise RuntimeError('停车时控制权已切换')
        at = self.send(ZERO)
        self.session.record(Decision('STOPPING', '已请求零速，等待返回站立'),
                            TargetState(False), ZERO, at, at)
        # Reuse the live monitor instead of waiting the full parking interval when zero has expired.
        deadline = at + tm.PARK_WAIT
        while self.monitor.is_alive():
            left = deadline - monotonic()
            if left <= 0:
                break
            update = self.monitor.latest
            if isinstance(update, tuple) and update[0] > at and monotonic()-update[0] < tm.STATUS_MAX_AGE:
                status = update[1]
                if not owns(status, self.gait, [ZERO]):
                    self.lost_ownership = True
                    raise RuntimeError('停车时控制权已切换')
                if status['input_fresh'] is False and status['requested_velocity'] == ZERO:
                    break
            sleep(min(tm.CONTROL_PERIOD, left))
        started = monotonic()
        s = self.request('status')
        if monotonic()-started >= tm.STATUS_MAX_AGE:
            raise StatusExpired('停车确认时板端状态超时')
        if not owns(s, self.gait, [ZERO]) or s['input_fresh'] is not False or s['requested_velocity'] != ZERO:
            self.lost_ownership = True
            raise RuntimeError('停车后控制权已变化，未切换模式')
        check_robot(s)
        if not s['walk_ready'] or s['walk_blockers'] or not s['enabled']:
            raise RuntimeError('步态未就绪，请核对机器人模式')
        self.request('mode', self.tag({'mode': 'neutral'}))
        self.gait = self.follow_id = None
        self.after = monotonic()
        self.parking = self.entering = False
        self.history.clear()
        self.last_tick = None

    def cycle(self, now):
        try:
            self.tick(now)
        except (StatusExpired, TimeoutError) as exc:
            # Stop / park is an explicit operator action. Never resume or
            # repeat an ambiguous neutral request from the recovery path.
            if self.parking or self.lost_ownership:
                raise
            if self.session.intent()[0]:
                self.pause(exc)

    def pause(self, exc):
        # Discard the missed tick, its observation and its velocity. A delayed
        # POST may have reached the board. Only a new status can resolve it.
        now = monotonic()
        self.last_tick = None
        self.controller.lost()
        if isinstance(exc, TimeoutError):
            self.after = now
            reason = '步态确认超时' if self.entering else '速度请求超时'
        else:
            reason = str(exc)
        sent = None
        # The tagged zero is accepted only for this exact walk session.
        # Maintain its one-second reservation even when status reads are slow. Legacy
        # endpoints have no such identity, so wait for fresh ownership there.
        if self.follow_id and self.gait and not self.entering and now >= self.zero_due:
            self.zero_due = now + tm.CONTROL_MAX_GAP
            try:
                sent = self.send(ZERO)
            except TimeoutError:
                self.after = monotonic()
        self.session.record(Decision('WAIT_STATUS', reason), TargetState(False), ZERO, now, sent)

    def tick(self, now):
        requested, name, stopping = self.session.intent()
        if stopping:
            self.park()
            self.last_tick = None  # Also reset when we stopped before entering walk.
            self.controller.reset()
            self.session.stopped()
            return
        # In passive camera standby no motion is requested or owned. A cold
        # camera can briefly delay status reads. Session freshness still gates
        # selection/start, and the first active tick checks the full sample.
        if self.session.standby and not requested and self.gait is None:
            return
        sample = self.monitor.read(now)
        if not sample or sample[0] < self.after:
            if now-self.after >= tm.STATUS_MAX_AGE:
                raise StatusExpired('等待板端确认超时')
            return
        started, s, gaits = sample
        if self.entering:
            self.entering = False
            if s['mode'] == 'neutral':
                # Still idle. Require new observations before a new walk request.
                self.gait = self.follow_id = None
            elif s['mode'] == 'walk' and not self.follow_id:
                self.lost_ownership = True
                raise RuntimeError('无法确认旧版板端步态控制权')
        if (self.session.standby and s['mode'] == 'disarmed' and s['enabled'] is False
                and not s['fault'] and s['healthy'] and not s['health_blockers']
                and not s['input_fresh'] and s['active_velocity_policy'] is None):
            # An operator has removed torque. Drop our ownership without a
            # parking request, which could otherwise re-enable via neutral.
            self.gait = self.last_tick = self.pending = self.follow_id = None
            self.controller.reset()
            self.history.clear()
            self.session.stopped(reason='已卸力，跟随已停止')
            return
        if self.gait is not None:
            if not s['enabled']:
                self.lost_ownership = True
                raise RuntimeError('机器人已卸力')
            if not owns(s, self.gait, self.commands_during(started)):
                self.lost_ownership = True
                raise RuntimeError('行走已结束或控制权已切换')
            check_robot(s)
            if self.gait != select(gaits, name):
                raise RuntimeError('运行中模型配置发生变化')
        else:
            if s['mode'] != 'neutral' or not s['enabled']:
                raise RuntimeError('已退出 neutral')
            if self.session.standby and s.get('velocity_owner') == 'external':
                # We have not entered walk. Return to standby so the user can
                # explicitly reserve the channel without restarting the camera.
                self.last_tick = None
                self.controller.reset()
                self.session.stopped(reason='外部正在下发速度，已取消跟随启动。可接管后重新启动。')
                return
            _check_start(s)
        if not requested:
            return
        self.zero_due = 0.
        if self.last_tick is None:
            self.session.reset_sender()
        elif now-self.last_tick >= tm.CONTROL_MAX_GAP:
            raise StatusExpired('运控周期超时')
        self.last_tick = now
        gait = self.gait or select(gaits, name)
        expected = self.session.started_spec
        if expected is not None and gait != expected:
            if self.gait is None:
                self.controller.reset()
                self.last_tick = None
                self.session.stopped(reason='启动后模型配置已变化，请重新预选再启动')
                return
            raise RuntimeError('运行中模型配置发生变化')
        target = self.output.get_target()
        decision = self.controller.step(target, now, gait)
        if not s['walk_ready'] or s['walk_blockers']:
            self.controller.lost()
            decision = Decision('WAIT_GAIT', '步态未就绪 · ' + ', '.join(s['walk_blockers']), decision.desired)
        body = gait.normalize(decision.limited)
        if not self.session.intent()[0] or self.output.closed.is_set():
            return
        dispatch = monotonic()
        if dispatch-now >= tm.CONTROL_MAX_GAP:
            raise StatusExpired('下发前运控周期超时')
        if dispatch-started >= tm.STATUS_MAX_AGE:
            raise StatusExpired('下发前状态已过期')
        sent = None
        if self.gait is None:
            if body != ZERO:
                # Older boards and simulations retain the original request format.
                self.follow_id = token_hex(12) if 'velocity_owner' in s else None
                try:
                    self.request('mode', self.tag(gait.mode()))
                except TimeoutError:
                    # Do not repeat this mode POST. Resolve its outcome by readback.
                    self.gait, self.entering = gait, True
                    raise
                self.gait = gait
                self.after = monotonic()
                self.controller.brake()
                decision = Decision('WAIT_GAIT', '等待板端确认步态', decision.desired)
                body = ZERO
        else:
            sent = self.send(body)
        self.session.record(decision, target, body, now, sent)


def follow(output, request=None):
    request = request or api
    session = output.session
    monitor = StatusMonitor(session, request)
    loop = MotionLoop(output, request, monitor)
    monitor.start()
    try:
        pin(session.cpu.get('motion'))
        due = monotonic()
        while not output.closed.is_set():
            sample = monitor.latest
            if isinstance(sample, RPCDisconnected):
                raise sample
            loop.cycle(monotonic())
            due += tm.CONTROL_PERIOD
            now = monotonic()
            if due <= now:
                due += (int((now-due)/tm.CONTROL_PERIOD)+1)*tm.CONTROL_PERIOD
            output.closed.wait(due-now)
    except RPCDisconnected:
        # No replay, including a finally-block park, on a lost session.
        loop.lost_ownership = True
        raise
    finally:
        try:
            loop.park()
        finally:
            monitor.done.set()
            monitor.join(timeout=tm.THREAD_WAIT)


def run(output, request=None):
    try:
        if output.session.demo:
            request = output.virtual.request
        reconnecting = False
        while not output.closed.is_set():
            try:
                if isinstance(request, RPCTransport) and request.backend is None:
                    pin(output.session.cpu.get('vision'))
                    request.connect()
                    if reconnecting:
                        output.session.stopped(reason='Runtime RPC 已重连，等待重新启动跟随')
                follow(output, request)
                return
            except RPCDisconnected as exc:
                if not output.session.standby or not isinstance(request, RPCTransport):
                    raise
                # A new Runtime must not inherit motion intent, a cached status
                # or the previous writer ID. Only the operator can start again.
                output.session.stopped(str(exc))
                with output.session.lock:
                    output.session.board_time = None
                    output.session.status_error = True
                if not reconnecting:
                    print(f'[motion] {exc}，等待重新连接', file=sys.stderr, flush=True)
                reconnecting = True
                request.close()
                output.closed.wait(tm.RPC_RECONNECT)
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        if exc.__context__:
            message = f'{exc.__context__} · 停车检查 {message}'
        output.session.stopped(message)
        output.sent = f'运控已退出 · {message}'
        print(output.sent, file=sys.stderr, flush=True)
    finally:
        if isinstance(request, RPCTransport):
            request.close()
        output.motion_exited = True
