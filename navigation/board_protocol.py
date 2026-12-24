"""board_protocol.py - the messages between the Jetson and the three STM32 boards.

This file is docs/interface.md turned into code. No ROS and no serial port in here, so the vehicle
bridge, the fake boards and the tests all use the same functions.

  line("STR", 57, "12.5", 1)   -> "$STR,57,12.5,1*52"
  parse("$STR,57,12.5,1*52")   -> ("STR", ["57", "12.5", "1"])     (None if the line is not valid)
"""
from dataclasses import dataclass

BAUD = 115200
MAX_LINE = 64               # characters, including '$' and the line end
COMMAND_PERIOD = 0.05       # s: the Jetson sends each board a command every 50 ms
TIMEOUT = 0.30              # s: both sides give up after 300 ms of silence
PROTOCOL = "1"

ROLES = ("STEERING", "THROTTLE", "BRAKE")
SAFE, ACTIVE, FAULT = 0, 1, 2
STATE_NAMES = {SAFE: "SAFE", ACTIVE: "ACTIVE", FAULT: "FAULT"}

STEER_LIMIT = 50.0          # degrees, + = left
SPEED_LIMIT_FWD = 2.00      # m/s
SPEED_LIMIT_REV = 0.50

# fault bits (docs/interface.md section 8)
F_TIMEOUT, F_ESTOP, F_SUPPLY, F_SENSOR, F_NOT_FOLLOWING, F_LIMIT, F_RANGE_WARNING, F_WATCHDOG = (1 << b for b in range(8))
F_BOARD_8, F_BOARD_9 = 256, 512
# After these a person has to look at the vehicle before it may be armed again. After the others (timeout,
# low supply, a board that restarted) the Jetson may re-arm by itself once the vehicle stands.
F_NEEDS_A_PERSON = F_ESTOP | F_SENSOR | F_NOT_FOLLOWING | F_LIMIT | F_BOARD_8 | F_BOARD_9
FAULT_TEXT = {
    F_TIMEOUT: "no command for 0.3 s", F_ESTOP: "emergency stop open", F_SUPPLY: "supply voltage low",
    F_SENSOR: "sensor fault", F_NOT_FOLLOWING: "not following the command", F_LIMIT: "limit switch reached",
    F_RANGE_WARNING: "command out of range (limited)", F_WATCHDOG: "board restarted by its watchdog",
}
BOARD_FAULT_TEXT = {
    ("STEERING", F_BOARD_8): "motor driver fault", ("THROTTLE", F_BOARD_8): "throttle voltage does not match",
    ("THROTTLE", F_BOARD_9): "direction relays wrong", ("BRAKE", F_BOARD_8): "brake position not reached",
}
FIELDS = {"STR": 3, "STS": 7, "THR": 4, "THP": 4, "THS": 8, "BRK": 3, "BRS": 6, "ID?": 0, "ID": 3}


def checksum(body):
    """XOR of all characters between '$' and '*', as two capital hex digits."""
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"{c:02X}"


def line(name, *fields):
    """Build one message (without the line end)."""
    body = ",".join([name] + [str(f) for f in fields])
    return f"${body}*{checksum(body)}"


def parse(text):
    """One received line -> (name, [fields]) or None if it must be thrown away."""
    text = text.strip()
    if len(text) + 1 > MAX_LINE:
        return None
    start, star = text.rfind("$"), text.rfind("*")
    if start < 0 or star < start or len(text) - star != 3:
        return None
    body, cs = text[start + 1:star], text[star + 1:]
    if not body.isascii() or checksum(body) != cs:
        return None
    parts = body.split(",")
    if FIELDS.get(parts[0]) != len(parts) - 1:
        return None
    return parts[0], parts[1:]


def fault_text(role, faults):
    """Fault number -> words, for the log and /vehicle/state."""
    out = [t for bit, t in FAULT_TEXT.items() if faults & bit]
    out += [t for (r, bit), t in BOARD_FAULT_TEXT.items() if r == role and faults & bit]
    return ", ".join(out) if out else "no fault"


@dataclass
class Status:
    """What a board said in its last status line (fields that a board does not have stay at 0)."""
    role: str = ""
    seq: int = -1
    state: int = SAFE
    mode: str = "M"
    faults: int = 0
    angle: float = 0.0          # steering: degrees, + = left
    effort: int = 0             # steering: motor PWM percent
    limits: int = 0             # steering / brake limit switches
    speed: float = 0.0          # throttle: wheel speed, m/s
    volts: float = 0.0          # throttle: throttle voltage
    dir: str = "N"              # throttle: F / N / R
    ticks: int = 0              # throttle: wheel pulses
    level: int = 0              # brake: percent


def parse_status(text):
    """A status line from a board -> Status, or None. Field values are checked as well as the checksum."""
    msg = parse(text)
    if msg is None:
        return None
    name, f = msg
    try:
        if name == "STS":
            s = Status("STEERING", int(f[0]), int(f[1]), f[2], int(f[6]), angle=float(f[3]), effort=int(f[4]), limits=int(f[5]))
        elif name == "THS":
            s = Status("THROTTLE", int(f[0]), int(f[1]), f[2], int(f[7]), speed=float(f[3]), volts=float(f[4]), dir=f[5], ticks=int(f[6]))
        elif name == "BRS":
            s = Status("BRAKE", int(f[0]), int(f[1]), f[2], int(f[5]), level=int(f[3]), limits=int(f[4]))
        else:
            return None
    except ValueError:
        return None
    if s.state not in STATE_NAMES or s.mode not in ("A", "M", "O") or s.dir not in ("F", "N", "R") or s.faults < 0:
        return None
    return s


def parse_id(text):
    """'$ID,role,firmware,protocol*CS' -> (role, firmware, protocol) or None."""
    msg = parse(text)
    if msg is None or msg[0] != "ID" or msg[1][0] not in ROLES:
        return None
    return tuple(msg[1])


def steer_cmd(seq, angle_deg, enable):
    return line("STR", seq % 65536, f"{angle_deg:.1f}", int(bool(enable)))


def throttle_cmd(seq, speed, direction, enable):
    return line("THR", seq % 65536, f"{speed:.2f}", direction, int(bool(enable)))


def brake_cmd(seq, level, enable):
    return line("BRK", seq % 65536, int(round(level)), int(bool(enable)))


class LineBuffer:
    """Collects bytes from a serial port and gives back whole lines."""

    def __init__(self):
        self.buf = b""

    def feed(self, data):
        self.buf += data
        lines = []
        while b"\n" in self.buf:
            raw, self.buf = self.buf.split(b"\n", 1)
            lines.append(raw.decode("ascii", "replace").strip())
        if len(self.buf) > 4 * MAX_LINE:        # garbage without a line end: do not grow for ever
            self.buf = b""
        return [l for l in lines if l]
