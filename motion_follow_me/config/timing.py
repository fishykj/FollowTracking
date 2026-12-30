"""Control timing in seconds."""
# ==============================
# 4. 运动控制
# ==============================

CONTROL_PERIOD = 0.05  # 20 Hz，错过周期后跳过，不补发
STATUS_PERIOD = 0.10  # 独立状态线程
STATUS_MAX_AGE = 0.25  # 从状态请求开始计时
COMMAND_TIMEOUT = 0.12  # 速度请求超时（RPC 和旧版 HTTP）
CONTROL_MAX_GAP = 0.25  # 超过此间隔禁止续发非零指令

# ==============================
# 5. 硬件通信与保护
# ==============================

RPC_START_TIMEOUT = 5.0  # 容器发现和只读握手，启动期间不发速度
RPC_STATUS_TIMEOUT = 0.5  # 读取超时与 STATUS_MAX_AGE 分开
RPC_RECONNECT = 2.0  # 网页待机模式失联后，只读重连的间隔
HTTP_TIMEOUT = 0.5  # 单次 HTTP socket 超时；不是底层指令看门狗
NEUTRAL_TIMEOUT = 15.0  # 启动等待站立就绪的最长时间
PARK_WAIT = 0.7  # 退出时发零速后等待时间

THREAD_WAIT = 1.0  # 发布等待及退出 join 超时
