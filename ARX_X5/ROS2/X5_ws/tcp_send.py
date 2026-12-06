
import argparse
import json
import socket
import sys
import time

DEFAULT_NAV_PORT = 8080
DEFAULT_ARM_PORT = 8081
DEFAULT_LISTEN_PORT = 9000
CONNECT_TIMEOUT = 3.0

def _send_once(host, port, payload, timeout=CONNECT_TIMEOUT):
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.sendall(payload)
        sock.shutdown(socket.SHUT_WR)

def send_nav(host, x, y, yaw=0.0, port=DEFAULT_NAV_PORT):
    payload = json.dumps({'x': float(x), 'y': float(y), 'yaw': float(yaw)})
    _send_once(host, port, payload.encode('utf-8'))
    return f'导航目标已发送 -> {host}:{port}  {payload}'

def send_grasp(host, port=DEFAULT_ARM_PORT):
    _send_once(host, port, 'grasp'.encode('utf-8'))
    return f'抓取指令已发送 -> {host}:{port}'

def run_cli(args):
    try:
        if args.action == 'nav':
            if len(args.values) < 2:
                print('用法: nav <x> <y> [yaw]', file=sys.stderr)
                return 2
            x, y = args.values[0], args.values[1]
            yaw = args.values[2] if len(args.values) > 2 else 0.0
            print(send_nav(args.host, x, y, yaw, args.nav_port))

        elif args.action == 'grasp':
            print(send_grasp(args.host, args.arm_port))

        elif args.action == 'serve':
            run_serve(args)
            return 0

    except (socket.timeout, TimeoutError):
        print(f'连接 {args.host} 超时：机器人上的 tcv_all.py 起了吗？'
              f'两边在同一网段吗？', file=sys.stderr)
        return 1
    except ConnectionRefusedError:
        print(f'{args.host} 拒绝连接：端口没在监听。'
              f'检查 tcv_all.py 是否在跑、防火墙是否放行。', file=sys.stderr)
        return 1
    except OSError as e:
        print(f'发送失败: {e}', file=sys.stderr)
        return 1

    return 0

HELP_TEXT = (
    'nav <x> <y> [yaw]   -> 转发导航目标\n'
    'grasp               -> 转发抓取指令\n'
    'ping                -> 探活\n'
    'quit                -> 断开\n'
    '也接受 JSON: {"cmd":"nav","x":1,"y":2,"yaw":0} / {"cmd":"grasp"}\n'
)

def dispatch(line, host, nav_port, arm_port):
    line = line.strip()
    if not line:
        return ''

    if line.startswith('{'):
        try:
            obj = json.loads(line)
        except ValueError as e:
            return f'err: JSON 解析失败: {e}'
        cmd = str(obj.get('cmd', '')).lower()
        if cmd == 'nav':
            try:
                return 'ok: ' + send_nav(host, obj['x'], obj['y'],
                                         obj.get('yaw', 0.0), nav_port)
            except (KeyError, ValueError, TypeError):
                return 'err: nav 需要 x / y（yaw 可选）'
        if cmd == 'grasp':
            return 'ok: ' + send_grasp(host, arm_port)
        return f'err: 未知 cmd: {cmd}'

    parts = line.split()
    cmd = parts[0].lower()

    if cmd == 'nav':
        if len(parts) < 3:
            return 'err: 用法 nav <x> <y> [yaw]'
        yaw = parts[3] if len(parts) > 3 else 0.0
        try:
            return 'ok: ' + send_nav(host, parts[1], parts[2], yaw, nav_port)
        except ValueError:
            return 'err: x / y / yaw 必须是数字'

    if cmd == 'grasp':
        return 'ok: ' + send_grasp(host, arm_port)

    if cmd == 'ping':
        return 'ok: pong'

    return f'err: 未知指令 {cmd!r}'

def run_serve(args):
    host, nav_port, arm_port = args.host, args.nav_port, args.arm_port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((args.listen_host, args.listen_port))
        srv.listen(5)
        print(f'[转发服务] 监听 {args.listen_host}:{args.listen_port}')
        print(f'[转发服务] 收到指令后转发给机器人 {host} '
              f'(导航:{nav_port} 抓取:{arm_port})')
        print('[转发服务] Ctrl+C 退出')

        while True:
            conn, addr = srv.accept()
            with conn:
                print(f'[转发服务] 客户端连接: {addr}')
                conn.sendall(HELP_TEXT.encode('utf-8'))
                buf = b''
                while True:
                    try:
                        chunk = conn.recv(4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    buf += chunk

                    while b'\n' in buf:
                        raw, buf = buf.split(b'\n', 1)
                        line = raw.decode('utf-8', errors='replace')
                        if line.strip().lower() == 'quit':
                            print(f'[转发服务] {addr} 主动断开')
                            conn.close()
                            buf = b''
                            break
                        try:
                            reply = dispatch(line, host, nav_port, arm_port)
                        except (socket.timeout, TimeoutError):
                            reply = f'err: 连不上机器人 {host}，超时'
                        except ConnectionRefusedError:
                            reply = f'err: 机器人 {host} 拒绝连接（tcv_all.py 没跑？）'
                        except OSError as e:
                            reply = f'err: 转发失败: {e}'

                        if reply:
                            print(f'[转发服务] {addr} {line.strip()!r} -> {reply}')
                            conn.sendall((reply + '\n').encode('utf-8'))

def run_menu(args):
    host, nav_port, arm_port = args.host, args.nav_port, args.arm_port

    while True:
        print()
        print('=' * 46)
        print('       发送端 tcp_send.py')
        print('=' * 46)
        print(f'目标机器人: {host}   导航:{nav_port}   抓取:{arm_port}')
        print('1. 发送导航目标 (x y yaw)')
        print('2. 触发抓取 (grasp)')
        print('3. 一条龙：导航 -> 等待 -> 抓取')
        print('4. 修改机器人 IP')
        print('5. 退出')
        print('=' * 46)
        try:
            choice = input('请选择 (1-5): ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        try:
            if choice == '1':
                raw = input('输入 x y [yaw]，空格分隔: ').strip().split()
                if len(raw) < 2:
                    print('至少要有 x 和 y')
                    continue
                yaw = raw[2] if len(raw) > 2 else 0.0
                print(send_nav(host, raw[0], raw[1], yaw, nav_port))

            elif choice == '2':
                print(send_grasp(host, arm_port))

            elif choice == '3':
                raw = input('输入 x y [yaw]，空格分隔: ').strip().split()
                if len(raw) < 2:
                    print('至少要有 x 和 y')
                    continue
                yaw = raw[2] if len(raw) > 2 else 0.0
                wait = input('导航预计耗时(秒，默认 15): ').strip()
                wait = float(wait) if wait else 15.0

                print(send_nav(host, raw[0], raw[1], yaw, nav_port))
                print(f'等待 {wait:.1f} 秒...')
                time.sleep(wait)
                print(send_grasp(host, arm_port))

            elif choice == '4':
                new_host = input('新的机器人 IP: ').strip()
                if new_host:
                    host = new_host
                    print(f'已切换到 {host}')

            elif choice == '5':
                return 0
            else:
                print('无效选择')

        except (socket.timeout, TimeoutError):
            print(f'连接 {host} 超时：tcv_all.py 起了吗？在同一网段吗？')
        except ConnectionRefusedError:
            print(f'{host} 拒绝连接：端口没在监听（tcv_all.py 没跑？）')
        except OSError as e:
            print(f'发送失败: {e}')
        except ValueError as e:
            print(f'输入有问题: {e}')

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description='向机器人上的 tcv_all.py 发指令（无需 ROS2）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            '示例:\n'
            '  python3 tcp_send.py --host 192.168.1.100 nav 1.0 2.0 1.57\n'
            '  python3 tcp_send.py --host 192.168.1.100 grasp\n'
            '  python3 tcp_send.py --host 192.168.1.100          # 交互菜单\n'
            '  python3 tcp_send.py --host 192.168.1.100 serve    # 本机当转发服务\n'
        ))
    p.add_argument('--host', required=True,
                   help='机器人 IP（tcv_all.py 所在机器）')
    p.add_argument('--nav-port', type=int, default=DEFAULT_NAV_PORT,
                   help=f'导航端口，默认 {DEFAULT_NAV_PORT}')
    p.add_argument('--arm-port', type=int, default=DEFAULT_ARM_PORT,
                   help=f'抓取端口，默认 {DEFAULT_ARM_PORT}')
    p.add_argument('--listen-host', default='0.0.0.0',
                   help='serve 模式的监听地址，默认 0.0.0.0')
    p.add_argument('--listen-port', type=int, default=DEFAULT_LISTEN_PORT,
                   help=f'serve 模式的监听端口，默认 {DEFAULT_LISTEN_PORT}')
    p.add_argument('action', nargs='?', default=None,
                   choices=['nav', 'grasp', 'serve'],
                   help='不填则进入交互菜单')
    p.add_argument('values', nargs='*',
                   help='nav 的参数: x y [yaw]')
    return p.parse_args(argv)

def main():
    args = parse_args()
    if args.action is None:
        return run_menu(args)
    return run_cli(args)

if __name__ == '__main__':
    sys.exit(main() or 0)
