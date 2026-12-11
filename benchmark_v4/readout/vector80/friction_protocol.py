"""Shared time and scene labels for the signed-force review renderer."""

from dataclasses import dataclass

RAW_HZ = 200
UNLOAD = 3.15
DURATION = 3.65
SLIP_SPEED = .0002
SLIP_CONFIRM = 4


@dataclass(frozen=True)
class Demo:
    title: str
    normal_N: float
    drive_axis: tuple
    peak_N: float = .115
    peak_Nm: float = 0.
    reverse: bool = False
    expect_slip: bool = True


DEMOS = {
    'ramp_low': Demo('Low preload: breakaway', .15, (1., 0.)),
    'ramp_high': Demo('High preload: stick', .30, (1., 0.), expect_slip=False),
    'diagonal': Demo('Diagonal slide and reversal', .15, (2**-.5, 2**-.5), reverse=True),
    'yaw': Demo('Torsion and reversal', .15, (0., 0.), peak_N=0., peak_Nm=.00095, reverse=True),
}
