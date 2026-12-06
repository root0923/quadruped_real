"""go2_arm 的 Python 库。

库代码不依赖 ROS：日志走标准 logging，输出到标准输出。
ROS2 相关的代码集中在 modules.ros2，节点入口在 scripts/。
"""
import logging as _logging

_ROOT = "go2_arm"
_logger = _logging.getLogger(_ROOT)
if not _logger.handlers:
    _handler = _logging.StreamHandler()
    _handler.setFormatter(_logging.Formatter(
        "[%(asctime)s.%(msecs)03d %(levelname)s %(name)s] %(message)s", "%H:%M:%S"))
    _logger.addHandler(_handler)
    _logger.setLevel(_logging.INFO)
    _logger.propagate = False


def get_logger(name):
    """库内日志：log = get_logger(__name__)。"""
    prefix = __name__ + "."
    short = name[len(prefix):] if name.startswith(prefix) else name
    return _logging.getLogger(_ROOT + "." + short)
