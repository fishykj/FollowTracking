# Mozi 跟随控制

运行环境需要能导入 `vision_follow_me`。两个包可并排放置，也可分别放在项目根目录，通过 `PYTHONPATH` 指向视觉包的父目录。视觉模型和网页资源由视觉包提供。联合入口是 `motion_follow_me/follow.py`，无需个人仓库的根启动脚本。

```bash
python -m motion_follow_me.follow --video sample.mp4
```

使用视频时只预览。控制器从 `get_target()` 获取目标，`controller/` 计算速度和步态映射，`mozi/motion.py` 负责状态轮询及唯一的速度写入。`mozi/rpc_transport.py` 和 `mozi/rpc_worker.py` 对接 Runtime 的本地 RPC。`mozi/api.py` 处理模式切换和旧版 HTTP 兼容，`mozi/safety.py` 校验状态。`dashboard/` 向视觉网页添加运动面板和同源操作接口。

板端待机可使用 `python -m motion_follow_me.follow --camera-backend mozi --camera 1 --rotate 270 --half-res --web-standby`。使用前应确认 Runtime 兼容、机身稳定、活动范围安全和独立急停可用。停止跟随不会卸力，关闭页面不会停车。`--live` 或 `--neutral` 有使能动作，不能作为只读预览。

可选的 `--demo` 和 `/sim` 需要 `debug/simulation/`。`--demo --devices` 还需要 `debug/devices/` 和 Paramiko。未安装调试包仍可使用联合预览和实机控制台。

## 实机通信

实机默认使用 `--runtime-transport rpc`。原有网页启动命令即可使用。仅更新 5070ti 的演示服务不会改变板端数据通道，需在机器人部署新版 FollowTracking 后生效。

| 功能 | 通道 |
|---|---|
| 状态监测、停车确认 | 10 Hz 状态线程及必要的单次回读，RPC 调用 `status_payload` |
| 跟随速度、停车零速 | 单一控制线程，20 Hz，RPC 调用 `command` |
| 进入 neutral、切换 walk | 模式请求沿用本机 HTTP，模式回读走状态通道 |
| 设备管理、手动使能与卸力、控制权接管、预览 | 保留现有网页、SSH 和 HTTP 接口 |

- **默认的板端 Docker 部署**。Follow 使用当前用户已有的本机 Docker 权限，查找唯一将容器 1024/tcp 发布至本机 1024 的容器。每次建连只启动一个 `docker exec -i` 工作进程，使用镜像里的 `python3` 和 `/app/python/mozi/rpc.py`。不改镜像、挂载、Runtime 文件或端口。工作进程沿用 Follow 可用的 CPU 范围，状态与速度各持一条独立连接。
- **同一运行环境**。需能导入 Runtime 的 `mozi.rpc`。用 `MOZI_RPC_SOCKET` 指定当前 Runtime 的私有 Socket 绝对路径，或在标准容器内自动定位唯一的 `/tmp/mozi-rpc-*/control.sock`。Socket 和父目录须属于当前用户，权限分别为 0600 和 0700。不要对外转发此 Socket。
- **旧版 HTTP**。若设备不具备上述条件，启动前显式添加 `--runtime-transport http` 或设置 `MOZI_FOLLOW_TRANSPORT=http`。命令行优先。不会在跟随中切换协议或重发结果未知的指令。`--demo` 仍走模拟设备，纯视觉预览不启动运控。
- **版本差异**。用只读请求判断是否支持 `follow_only`。原版 alpha 按版本缓存静态状态，刷新模型列表和限速。以状态是否包含 `velocity_owner` 单独判断是否携带 `follow_id`，拒绝后不会去掉标识重试。原版 alpha 缺少独占仲裁，请勿同时使用其他速度源。
- **断线**。RPC 失败后停止当前会话并丢弃旧指令。网页待机模式每 2 秒尝试只读重连，恢复后要重新确认机器人状态并点击启动。`--live` 的运控退出后需要人工重启。断线期间无法保证零速或站立请求已送达。

启动日志中的 `RuntimeRPC` 表示同环境直连，`DockerRPC` 表示通过容器内工作进程连接。`compact` 和 `follow_id` 分别表示精简状态与控制权标识能力。

在项目根目录运行离线测试。设置 `MOZI_FOLLOW_RUNTIME` 指向含有 `python/mozi/rpc.py` 的 Runtime 仓库可验证真实 Unix Socket 及工作进程，无需连接实机。

```bash
python -B -m unittest -v motion_follow_me.tests.test_rpc
```
