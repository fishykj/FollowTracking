"""Integrated visual following. Preview only unless an explicit hardware mode is selected."""
import argparse
import os
from contextlib import redirect_stdout
import signal
import sys
import threading
import time

from vision_follow_me import pipeline as vision, VisionPipeline
from vision_follow_me.dashboard.server import three_view
from vision_follow_me.main import add_output_args, validate_output
from .mozi import motion
from .session import FollowSession
from .follow_log import FollowLog, LOG_PATH
from .controller.gaits import DEFAULT
from .config.settings import YAW_SIGN
from .dashboard.routes import MotionDashboard
from .dashboard.status import attach_motion

clock = time.monotonic


class PredictionOutput(VisionPipeline):
    session_type = FollowSession

    def __init__(self, args):
        super().__init__(args)
        self.motion_exited = False
        self.sent = None
        self.dashboard = MotionDashboard()

    def now(self):
        return clock()

    def enrich_packet(self, data):
        attach_motion(self, data)

    def observe_estimate(self, result, data, t, box):
        self.session.trace('kf', frame=data['frame'], state=data['state'], source=data['measurement'],
                           size=data['size'], box=box, height=data['height_ratio'], error=data['ex_left'],
                           height_rate=data.get('height_rate'), vx_px_s=data['vx_px_s'],
                           age_ms=data['age_ms'], silence_ms=data['silence_ms'],
                           yolo_silence_ms=result.get('yolo_silence_ms'))
        if not self.session.controllable:
            self.session.preview_tick(result, t)


def run(args, log=None):
    """Vision supplies measurements. The publisher owns the follow KF."""
    paths = (args.model,) if args.no_wave else (args.model, args.pose_model)
    for path in (() if args.demo else paths):
        if not path.is_file():
            raise SystemExit(f'Missing model: {path}')
    output = PredictionOutput(args)
    output.session.log = log
    controller = None
    if args.demo:
        from debug.simulation.demo_board import DemoBoard
        from debug.simulation.demo_policy import load_grippers
        from motion_follow_me.controller.gaits import select
        try:
            output.virtual = DemoBoard(output.session, load_grippers())
            select(output.virtual.profiles, args.policy)
        except (OSError, ImportError, ValueError, RuntimeError) as exc:
            raise SystemExit(f'[demo] {exc}') from exc
    if getattr(args, 'devices', False):
        from debug.devices.devices import DeviceManager
        output.devices = DeviceManager(output)
        print('[devices] 设备管理已启用，等待手动连接', file=sys.stderr, flush=True)
    rpc = None
    transport = getattr(args, 'runtime_transport', 'rpc')
    if not args.demo and (args.neutral or output.session.controllable):
        if transport == 'rpc':
            rpc = motion.RPCTransport(motion.api)
        elif transport != 'http':
            raise ValueError('未知 Runtime 通信方式')
    request = rpc or motion.api
    if output.session.controllable:
        controller = threading.Thread(target=motion.run, args=(output, request), name='mozi-motion')
        def interrupt(*_):
            output.closed.set()
            raise KeyboardInterrupt
        for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGHUP', None)):
            if sig is None:
                continue
            signal.signal(sig, interrupt)
    try:
        if not args.demo and (args.neutral or args.live or output.session.standby):
            args._prepared_models = vision.prepare_models(args)
        if args.neutral or args.live:
            try:
                if rpc:
                    rpc.connect()
                motion.ensure_neutral(live=args.live, policy=args.policy, request=request)
            except Exception as exc:
                raise SystemExit(f'[motion] 启动中止 · {exc}。请核对实际使能状态，程序不会自动卸力。') from exc
        if log:
            log('run', tracking=output.session.tracking, gait=output.session.selected,
                live=args.live, demo=args.demo, kf_hz=args.kf_hz,
                transport='demo' if args.demo else transport if args.neutral or controller else 'preview')
        output.start()
        if controller:
            label = 'DEMO' if args.demo else 'WEB-STANDBY' if output.session.standby else 'LIVE'
            action = 'waiting for target' if output.session.requested else 'waiting for dashboard start'
            print(f'[motion] {label} | {action}', file=sys.stderr, flush=True)
            controller.start()

        preview = three_view(vision.Preview, output)
        if args.demo:
            from debug.simulation.demo_board import run as run_demo
            run_demo(output, preview)
        else:
            vision.run(args, preview_class=preview, measure=output.measure,
                       switch_tracking=output.switch_tracking, trace=output.session.trace)
    except (OSError, RuntimeError, ValueError, vision.cv2.error) as exc:
        raise SystemExit(f'Follow: {exc}') from exc
    finally:
        try:
            output.close()
            if controller and controller.ident is not None:
                controller.join()
        finally:
            if rpc:
                rpc.close()
        if (args.neutral or args.live or output.session.standby) and output.worker.ident is not None:
            print('[motion] 程序结束，不自动卸力。请支撑机身并在板载控制页核对状态。', file=sys.stderr, flush=True)


def main():
    parser = vision.argument_parser(__doc__)
    add_output_args(parser)
    parser.add_argument('--predict',action='store_true',help=argparse.SUPPRESS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--neutral',action='store_true',help='Enable neutral pose at startup, preview only, no walk')
    modes.add_argument('--live', action='store_true', help='Enable neutral, await web Start (headless starts automatically)')
    modes.add_argument('--web-standby', action='store_true',
                       help='Preview and wait for web control, never enable motors at startup')
    modes.add_argument('--demo', action='store_true', help='Dashboard with simulated targets and in-memory Mozi, no hardware')
    parser.add_argument('--runtime-transport', choices=('rpc', 'http'),
                        default=os.environ.get('MOZI_FOLLOW_TRANSPORT', 'rpc'),
                        help='On-board status and velocity transport (default: rpc; http for legacy boards)')
    parser.add_argument('--devices', action='store_true', help='Enable manual SSH device management on the --demo dashboard')
    parser.add_argument('--auto-start', action='store_true', help='With --live, start tracking without a web click')
    parser.add_argument('--policy', default=DEFAULT, help='Velocity policy name or default (omit policy in Mozi API)')
    parser.add_argument('--yaw-sign', type=int, choices=(-1, 1), default=YAW_SIGN, help='Camera-left to turn sign')
    args = vision.parse_args(parser)
    actuate = args.live or args.neutral or args.web_standby
    if actuate and args.runtime_transport not in ('rpc', 'http'):
        parser.error('MOZI_FOLLOW_TRANSPORT must be rpc or http')
    if args.web_standby and args.headless:
        parser.error('--web-standby requires the dashboard')
    if actuate and (args.camera_backend != 'mozi' or args.video is not None):
        parser.error('--neutral/--live/--web-standby require --camera-backend mozi and cannot be used with --video')
    validate_output(parser, args)
    if args.demo and (args.headless or args.video or args.camera_backend != 'local'):
        parser.error('--demo is standalone, with a web page and no video or camera')
    if args.demo:
        from importlib.util import find_spec
        if not find_spec('debug') or not find_spec('debug.simulation'):
            parser.error('--demo requires the optional debug/simulation package')
        if args.devices and not find_spec('paramiko'):
            parser.error('--devices requires Paramiko on the workstation')
    if args.devices and not args.demo:
        parser.error('--devices requires --demo on the operator workstation')
    if args.auto_start and not args.live:
        parser.error('--auto-start requires --live')
    if args.policy != DEFAULT and not (args.live or args.demo):
        parser.error('--policy requires --live or --demo')
    vision.configure_cpus(parser, args)
    with redirect_stdout(sys.stderr), FollowLog() as log:
        print(f'[log] {LOG_PATH}', file=sys.stderr, flush=True)
        run(args, log)



def cli():
    try:
        main()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    cli()
