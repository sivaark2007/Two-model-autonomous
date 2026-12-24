# Jetson to STM32 interface, version 1

Written 13 Dec 2026. This page is the agreement between the software on the Jetson (the vehicle bridge node) and the firmware on the three STM32 NUCLEO-F446RE boards: steering, throttle and brake. If both sides follow it, they work together without either side reading the other's code.

Status: proposal. Nothing here has run on hardware. Values marked "start value" are first guesses to tune on the vehicle. Section 11 lists what the team still has to confirm.

## 1. The link

| Item | Value |
|---|---|
| Connection | One USB cable per board, through the ST-Link virtual COM port (USART2 on the Nucleo) |
| Settings | 115200 baud, 8 data bits, no parity, 1 stop bit, no flow control |
| Content | Plain ASCII text, one message per line |
| Line end | `\n` (the Jetson also accepts `\r\n`) |
| Longest line | 64 characters including `$` and the line end |

The same messages can be carried over CAN later; only this section would change.

## 2. Message format

```
$NAME,field1,field2,...*CS
```

| Part | Rule |
|---|---|
| `$` | Start of a message. Anything before it is ignored |
| `NAME` | Message name in capital letters (section 4) |
| fields | Separated by commas, no spaces. Numbers use a dot for decimals |
| `*CS` | Checksum: two capital hex digits |

### Checksum

XOR of every character between `$` and `*` (both not included). This is the same rule as NMEA GPS messages.

```c
uint8_t checksum(const char *s)          /* s points at the '$' */
{
    uint8_t c = 0;
    if (*s == '$') s++;
    while (*s && *s != '*') c ^= (uint8_t)*s++;
    return c;
}
```

```python
def checksum(body):                      # body = text between $ and *
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"{c:02X}"
```

### Lines that are not accepted

A line is thrown away, with no reply, if any of these is true: the checksum is wrong, the name is unknown, the number of fields is wrong, a field is not a valid number or letter, or the line is longer than 64 characters. A thrown-away line does not restart the timeout in section 6.

## 3. Timing

| Item | Value |
|---|---|
| Jetson sends a command to each board | every 50 ms (20 times a second) |
| Board replies | exactly one status line for each accepted command, within 10 ms |
| Board timeout | 300 ms without an accepted command |
| Jetson timeout | 300 ms without a valid status from a board |

The board never sends status lines by itself. The only line a board sends without being asked is `$ID` once after power-up (section 5).

### Counter

Every command carries a counter `seq` from 0 to 65535 that goes up by one each time and then starts again at 0. The board copies the `seq` of the command into its reply. The board does not check the order. The Jetson uses it to see lost messages and to measure the delay.

## 4. Messages

Common fields used below:

| Field | Meaning |
|---|---|
| `seq` | Counter, 0 to 65535 |
| `en` | Enable: `1` = act on this command, `0` = go to the safe state |
| `state` | `0` = SAFE, `1` = ACTIVE, `2` = FAULT (section 6) |
| `mode` | `A` = Auto, `M` = Manual, `O` = Off, from the Manual / Off / Auto switch (section 7) |
| `faults` | Fault bits as one decimal number, 0 = no fault (section 8) |

### 4.1 Steering board

Command, Jetson to board:

```
$STR,seq,angle,en*CS
```

| Field | Unit | Range | Meaning |
|---|---|---|---|
| `angle` | degrees, 1 decimal | -50.0 to +50.0 | Target angle of the front wheel. 0 = straight ahead, positive = LEFT |

Status, board to Jetson:

```
$STS,seq,state,mode,angle,effort,limits,faults*CS
```

| Field | Unit | Range | Meaning |
|---|---|---|---|
| `angle` | degrees, 1 decimal | about -55.0 to +55.0 | Measured angle from the AS5600, same zero and sign as the command |
| `effort` | percent, whole number | -100 to +100 | Motor PWM now. Positive = pushing left |
| `limits` | number | 0 to 3 | 0 = none pressed, 1 = left switch, 2 = right switch, 3 = both |

Firmware rules:

- A target outside -50.0 to +50.0 is limited to that range and fault bit 6 (warning) is set in the reply.
- The angle changes at no more than 60 degrees per second (start value), whatever the command asks.
- A limit switch stops the motor in that direction at once, in hardware and in firmware.

Example:

```
Jetson: $STR,57,12.5,1*52
Board:  $STS,57,1,A,11.8,35,0,0*1A
```

"Go to 12.5 degrees left." "Active, Auto, at 11.8 degrees, motor pushing left at 35%, no switch pressed, no fault."

### 4.2 Throttle board

Command, Jetson to board:

```
$THR,seq,speed,dir,en*CS
```

| Field | Unit | Range | Meaning |
|---|---|---|---|
| `speed` | m/s, 2 decimals | 0.00 to 2.00 forward, 0.00 to 0.50 in reverse | Target speed. Never negative; the direction is in `dir` |
| `dir` | letter | `F`, `N`, `R` | Forward, Neutral, Reverse |

Status, board to Jetson:

```
$THS,seq,state,mode,speed,volts,dir,ticks,faults*CS
```

| Field | Unit | Range | Meaning |
|---|---|---|---|
| `speed` | m/s, 2 decimals | 0.00 and up | Measured wheel speed from the Hall sensor. Never negative |
| `volts` | volts, 2 decimals | 0.00 to 5.00 | Throttle voltage read back by the ADS1115 |
| `dir` | letter | `F`, `N`, `R` | Direction the relays are really in |
| `ticks` | count | 0 to 4294967295 | Wheel sensor pulses counted since power-up. Starts again at 0 after the maximum |

Firmware rules:

- The board runs the speed control loop: it compares `speed` with the wheel sensor and sets the DAC inside the controller's 1.2 to 4.3 V throttle window.
- Speed rises at no more than 0.5 m/s per second (start value). A lower target takes the throttle off at once; slowing down harder than coasting is the brake board's job.
- Target 0.00 or `dir` = `N` means the throttle output is at its idle value, below 1.2 V, with no delay.
- A change of `dir` is only carried out when the measured speed is below 0.05 m/s and the throttle has been at idle for 0.5 s. Until then the board stays in the old direction with the throttle at idle.
- A target above the range is limited to the range and fault bit 6 (warning) is set.
- `ticks` lets the Jetson work out distance travelled. The number of pulses per metre is measured once and written in section 10.

Example:

```
Jetson: $THR,57,0.80,F,1*2D
Board:  $THS,57,1,A,0.76,2.41,F,18342,0*71
```

"Drive forward at 0.80 m/s." "Active, Auto, wheel speed 0.76 m/s, throttle at 2.41 V, forward, 18342 pulses so far, no fault."

Bench-only command, for testing the DAC before the wheel sensor is fitted:

```
$THP,seq,percent,dir,en*CS
```

`percent` is a whole number from 0 to 100: 0 = idle, 100 = top of the throttle window (4.3 V). The board replies with the normal `$THS` line. The vehicle bridge never sends `$THP`; it is for a laptop and a serial monitor with the drive wheels off the ground.

### 4.3 Brake board

Command, Jetson to board:

```
$BRK,seq,level,en*CS
```

| Field | Unit | Range | Meaning |
|---|---|---|---|
| `level` | percent, whole number | 0 to 100 | 0 = brake fully released, 100 = full brake |

Status, board to Jetson:

```
$BRS,seq,state,mode,level,limits,faults*CS
```

| Field | Unit | Range | Meaning |
|---|---|---|---|
| `level` | percent, whole number | 0 to 100 | Measured position, worked out from the AS5600 on the brake cross-shaft |
| `limits` | number | 0 to 3 | 0 = none, 1 = released end, 2 = full-brake end, 3 = both |

Firmware rules:

- The shaft angles for 0% and 100% are measured once on the repaired linkage and stored in the firmware (section 10).
- A level above 100 is limited to 100 and fault bit 6 (warning) is set.
- The measured level shows that the linkage moved. It does not prove the vehicle is slowing; the Jetson checks that with the wheel speed.

Example:

```
Jetson: $BRK,57,0,1*74
Board:  $BRS,57,1,A,2,1,0*02
```

"Brake released." "Active, Auto, at 2%, released-end switch pressed, no fault."

## 5. Identity

All three boards are the same model, and Linux gives them the names `/dev/ttyACM0`, `ttyACM1`, `ttyACM2` in an order that can change. The Jetson asks every port who is there:

```
Jetson: $ID?*32
Board:  $ID,STEERING,1.0,1*2A
```

```
$ID,role,firmware,protocol*CS
```

| Field | Values |
|---|---|
| `role` | `STEERING`, `THROTTLE` or `BRAKE` |
| `firmware` | Firmware version, any text without commas, for example `1.0` |
| `protocol` | Version of this page: `1` |

A board answers `$ID?` in every state. It also sends its `$ID` line once by itself after power-up or reset, so the Jetson can see that a board has restarted. `$ID?` does not restart the timeout in section 6.

## 6. States, timeout and arming

Each board is in one of three states.

| State | Meaning | How the board gets there |
|---|---|---|
| 0 SAFE | Not acting on commands; outputs in the safe condition below | Power-up, reset, `en` = 0, timeout, or the switch is not on Auto |
| 1 ACTIVE | Following commands | Arming (below) |
| 2 FAULT | A fault has been found; outputs in the safe condition | A fault marked FAULT in section 8 |

### Safe condition of each board

| Board | Switch on Auto | Switch on Manual or Off |
|---|---|---|
| Steering | After a timeout: hold the last measured angle for 5 s, then switch the motor driver off. In FAULT or with `en` = 0: driver off at once | Driver off |
| Throttle | Throttle output at idle (below 1.2 V) | Throttle output at idle; the relays give the twist grip to the rider |
| Brake | Full brake (100%) | Brake released (0%) and held there, so the pedal works |

The brake is the reason every board must know the switch position: with the switch on Auto, a lost Jetson must apply the brake, but with the switch on Manual a rider is driving and the brake must stay off even when the Jetson is switched off.

### Timeout

If a board in the ACTIVE state does not receive an accepted command for 300 ms, it goes to SAFE and sets fault bit 0. This covers a crashed Jetson and a pulled USB cable.

### Arming

A board only goes from SAFE or FAULT to ACTIVE when all of these are true:

1. the switch is on Auto;
2. the cause of any fault is gone;
3. it has received at least one command with `en` = 0 and after that a command with `en` = 1.

Rule 3 means a board that restarts while the Jetson is still sending `en` = 1 does not jump back into motion: it stays SAFE until the Jetson deliberately sends 0 and then 1 again. Arming clears the latched fault bits.

```
Jetson: $BRK,10,100,0*77     en = 0
Board:  $BRS,10,0,A,100,2,0*00     state 0 = SAFE, brake full
Jetson: $BRK,11,100,1*77     en = 1
Board:  $BRS,11,1,A,100,2,0*00     state 1 = ACTIVE
```

### What the Jetson does

- If any board is not ACTIVE, reports a fault other than the bit 6 warning, or is silent for 300 ms, the Jetson stops the vehicle with the boards that still answer: speed 0, brake 100, steering held.
- If the Jetson itself receives no driving command for 0.5 s, it does the same.
- The Jetson re-arms a board by itself only when the measured wheel speed is 0, only after a timeout, a restart or a lost cable (fault bits 0, 2 and 7), and at most three times in a row.
- After any other fault (bits 1, 3, 4, 5, 8 and 9: emergency stop, sensor, actuator not following, limit switch, motor driver, relays) the Jetson does not re-arm. A person has to look at the vehicle and then either turn the switch to Manual and back to Auto, or send the re-arm command on the Jetson.
- The Jetson never sends a speed above 0 together with a brake level above 0.

## 7. The Manual / Off / Auto switch

| Board | What it reads | What it reports in `mode` |
|---|---|---|
| Throttle | All three switch positions | `A`, `M` or `O` |
| Steering, brake | One digital input that is active only in Auto | `A`, or `M` for anything else |

With the switch not on Auto, a board ignores `en` and stays SAFE, but it still answers every command, so the Jetson can show the angle, the speed and the brake position while a person drives.

## 8. Fault bits

`faults` is one decimal number: the sum of the values of all bits that are set. Example: 5 = bit 0 (value 1) + bit 2 (value 4).

Bits for all boards:

| Bit | Value | Meaning | Board state | Cleared |
|---|---|---|---|---|
| 0 | 1 | Timeout: no accepted command for 300 ms | SAFE | By arming |
| 1 | 2 | Emergency-stop chain is open (only on a board wired to it) | SAFE | When the chain closes |
| 2 | 4 | Supply voltage of the board or its actuator is too low | SAFE | When the voltage is back |
| 3 | 8 | Sensor fault: AS5600, ADS1115 or wheel sensor not answering or giving impossible values | FAULT | By arming |
| 4 | 16 | Actuator not following: see the table below | FAULT | By arming |
| 5 | 32 | A limit switch was reached that should not be reached in normal use | FAULT | By arming |
| 6 | 64 | Warning: a command was outside its range and was limited | Not changed | Set only in the reply to that command |
| 7 | 128 | The board restarted because of its own watchdog | SAFE | By arming |

Bits for one board only:

| Board | Bit | Value | Meaning | Board state | Cleared |
|---|---|---|---|---|---|
| Steering | 8 | 256 | Motor driver fault or over-current | FAULT | By arming |
| Throttle | 8 | 256 | Throttle voltage read back differs from the voltage set by more than 0.3 V for 0.5 s | FAULT | By arming |
| Throttle | 9 | 512 | Direction relays are not in the commanded position | FAULT | By arming |
| Brake | 8 | 256 | Target position not reached in time | FAULT | By arming |

"Actuator not following" (bit 4), start values:

| Board | Condition |
|---|---|
| Steering | Target and measured angle differ by more than 5 degrees for 2 s |
| Throttle | Throttle above half of its window for 3 s with no wheel pulses |
| Brake | Measured level differs from the target by more than 15 for 8 s |

A bit that is cleared "by arming" stays set until the board is armed again (section 6), even if its cause has gone. While any bit except bit 6 is set, the board cannot be ACTIVE.

Example of a fault:

```
Jetson: $STR,300,20.0,1*67
Board:  $STS,300,2,A,3.1,0,0,16*13
```

"Go to 20 degrees." "FAULT, Auto, still at 3.1 degrees, motor off, fault 16: the steering is not following." The Jetson stops the vehicle.

## 9. Units and signs

| Quantity | On the wire | In ROS | Sign |
|---|---|---|---|
| Steering angle | degrees | radians on `/vehicle/steering_angle_cmd` | Positive = left, seen from the driver's seat. 0 = straight ahead |
| Speed | m/s | m/s on `/cmd_vel_safe` | Never negative on the wire; direction is the `dir` letter |
| Brake | percent | set by the bridge | 0 = released, 100 = full |
| Motor effort | percent | | Positive = pushing left |

The navigation software at present asks for at most 33 degrees of steering and 2.0 m/s forward, with no reversing. The limits on the wire are wider (50 degrees, 0.50 m/s in reverse) so the boards can be tested by hand.

## 10. Numbers to measure and write here

| Item | Board | Value |
|---|---|---|
| AS5600 reading at straight ahead | Steering | to measure |
| Wheel sensor pulses per metre | Throttle | to measure |
| Throttle voltage at idle | Throttle | to measure |
| Shaft angle at brake released (0%) | Brake | to measure |
| Shaft angle at full brake (100%) | Brake | to measure |
| Time from 0% to 100% brake | Brake | to measure |

## 11. To confirm with the team

1. The throttle board runs the speed loop. This needs the wheel sensor working; until then only `$THP` can be tested.
2. The Auto signal from the Manual / Off / Auto switch is wired to a digital input on all three boards.
3. Which boards are wired to the emergency-stop chain, so they can report fault bit 1.
4. Full brake (100%) is the right action when the Jetson is lost in Auto.
5. Holding the steering for 5 s after a timeout is acceptable, or the driver should switch off at once.
6. The start values: 60 degrees per second steering rate, 0.5 m/s per second acceleration, 300 ms timeout.
7. The serial port on each Nucleo is the ST-Link virtual COM port (USART2, PA2 and PA3), as in the steering plan.

## 12. Test lines for firmware

Each line below has a correct checksum. Paste them into a serial monitor set to send a line feed.

| Send | Expected reply |
|---|---|
| `$ID?*32` | `$ID,` then the role, firmware version and `1` |
| `$STR,1,0.0,0*56` | `$STS,1,0,...` (state 0, SAFE) |
| `$STR,2,0.0,1*54` | `$STS,2,1,...` (state 1, ACTIVE), if the switch is on Auto |
| `$STR,3,10.0,1*64` | `$STS,3,1,...` and the angle moves towards 10.0 |
| `$STR,4,-10.0,1*4E` | The angle moves towards -10.0 (right) |
| `$STR,5,80.0,1*6B` | Angle limited to 50.0, faults = 64 in this reply |
| `$STR,6,10.0,1*00` | No reply (wrong checksum) |
| `$THR,1,0.00,N,0*1F` then `$THR,2,0.00,N,1*1D` | Throttle board armed |
| `$THR,3,0.50,F,1*11` | Throttle rises, `speed` in the reply follows towards 0.50 |
| `$THP,3,20,F,1*0A` | Bench only: throttle output at 20% of its window |
| `$BRK,1,100,0*47` then `$BRK,2,100,1*45` | Brake board armed, brake stays full |
| `$BRK,3,0,1*45` | Brake releases, `level` in the reply falls towards 0 |
| `$BRK,4,60,1*74` | `level` rises towards 60 |

Timeout test: arm a board, send commands every 50 ms, then stop. Within 0.3 s the board must go to its safe condition, and the next reply must show state 0 and faults = 1.

Restart test: while commands with `en` = 1 are arriving, reset the board. It must send its `$ID` line, stay in state 0, and not move until it has received `en` = 0 and then `en` = 1.
