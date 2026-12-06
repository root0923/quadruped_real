import sys
import threading

from unitree_api.msg import Request
import rclpy
import json

if sys.platform == 'win32':
    import msvcrt
else:
    import termios
    import tty

msg = """
This node takes keypresses from the keyboard and publishes them
as unitree_api/msg/Request messages. It works best with a US keyboard layout.
---------------------------
Moving around:
   q    w    e
   a    x    d
   z    s    c

For Holonomic mode (strafing), hold down the shift key:
---------------------------
   Q    W    E
   A    X    D
   Z    S    C

anything else : stop

r/t : increase/decrease max speeds by 10%
f/g : increase/decrease only linear speed by 10%
v/b : increase/decrease only angular speed by 10%

CTRL-C to quit
"""

ROBOT_SPORT_API_IDS = {
    "DAMP": 1001,
    "BALANCESTAND": 1002,
    "STOPMOVE": 1003,
    "STANDUP": 1004,
    "STANDDOWN": 1005,
    "RECOVERYSTAND": 1006,
    "EULER": 1007,
    "MOVE": 1008,
    "SIT": 1009,
    "RISESIT": 1010,
    "SWITCHGAIT": 1011,
    "TRIGGER": 1012,
    "BODYHEIGHT": 1013,
    "FOOTRAISEHEIGHT": 1014,
    "SPEEDLEVEL": 1015,
    "HELLO": 1016,
    "STRETCH": 1017,
    "TRAJECTORYFOLLOW": 1018,
    "CONTINUOUSGAIT": 1019,
    "CONTENT": 1020,
    "WALLOW": 1021,
    "DANCE1": 1022,
    "DANCE2": 1023,
    "GETBODYHEIGHT": 1024,
    "GETFOOTRAISEHEIGHT": 1025,
    "GETSPEEDLEVEL": 1026,
    "SWITCHJOYSTICK": 1027,
    "POSE": 1028,
    "SCRAPE": 1029,
    "FRONTFLIP": 1030,
    "FRONTJUMP": 1031,
    "FRONTPOUNCE": 1032
}

moveBindings = {
    'w': (1, 0, 0, 0),
    'e': (1, 0, 0, -1),
    'a': (0, 0, 0, 1),
    'd': (0, 0, 0, -1),
    'q': (1, 0, 0, 1),
    's': (-1, 0, 0, 0),
    'c': (-1, 0, 0, 1),
    'z': (-1, 0, 0, -1),
    'E': (1, -1, 0, 0),
    'W': (1, 0, 0, 0),
    'A': (0, 1, 0, 0),
    'D': (0, -1, 0, 0),
    'Q': (1, 1, 0, 0),
    'S': (-1, 0, 0, 0),
    'C': (-1, -1, 0, 0),
    'Z': (-1, 1, 0, 0),
}

speedBindings = {
    'r': (1.1, 1.1),
    't': (.9, .9),
    'f': (1.1, 1),
    'g': (.9, 1),
    'v': (1, 1.1),
    'b': (1, .9),
}

def getKey(settings):
    if sys.platform == 'win32':
        key = msvcrt.getwch()
    else:
        tty.setraw(sys.stdin.fileno())
        key = sys.stdin.read(1)
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key

def saveTerminalSettings():
    if sys.platform == 'win32':
        return None
    return termios.tcgetattr(sys.stdin)

def restoreTerminalSettings(old_settings):
    if sys.platform == 'win32':
        return
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)

def vels(speed, turn):
    return 'currently:\tspeed %s\tturn %s ' % (speed, turn)

def main():
    settings = saveTerminalSettings()

    rclpy.init()

    node = rclpy.create_node('go2_teleop_ctrl_keyboard')

    pub = node.create_publisher(Request, '/api/sport/request', 10)

    spinner = threading.Thread(target=rclpy.spin, args=(node,))
    spinner.start()

    speed = 0.2
    turn = 0.4
    x = 0.0
    y = 0.0
    api_id = ROBOT_SPORT_API_IDS["BALANCESTAND"]
    th = 0.0
    status = 0.0

    req = Request()

    try:
        print(msg)
        print(vels(speed, turn))
        while True:
            api_id = ROBOT_SPORT_API_IDS["MOVE"]
            key = getKey(settings)
            if key in moveBindings.keys():
                x = moveBindings[key][0]
                y = moveBindings[key][1]
                th = moveBindings[key][3]
            elif key in speedBindings.keys():
                speed = speed * speedBindings[key][0]
                turn = turn * speedBindings[key][1]

                print(vels(speed, turn))
                if (status == 14):
                    print(msg)
                status = (status + 1) % 15
            else:
                x = 0.0
                y = 0.0
                th = 0.0
                api_id = ROBOT_SPORT_API_IDS["BALANCESTAND"]
                if (key == '\x03'):
                    break

            js = {
                "x": x * speed,
                "y": y * speed,
                "z": th * turn
            }
            req.parameter = json.dumps(js)
            req.header.identity.api_id = api_id
            pub.publish(req)

    except Exception as e:
        print(e)

    finally:

        js = {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0
        }
        req.header.identity.api_id = ROBOT_SPORT_API_IDS["BALANCESTAND"]
        req.parameter = json.dumps(js)

        pub.publish(req)

        rclpy.shutdown()
        spinner.join()

        restoreTerminalSettings(settings)

if __name__ == '__main__':
    main()
