import numpy as np


def sky_score(cloud_low, cloud_mid, cloud_high, moon_lit, moon_up, bortle, humidity,
              sun_min_alt=-90):
    """Stargazing score from 0 (hopeless) to 10 (perfect).

    Works on single numbers or on whole pandas columns at once.
    Cloud cover and humidity are percentages. moon_lit and moon_up are fractions from 0 to 1.
    sun_min_alt is the lowest the Sun gets during the night, in degrees (negative = below
    the horizon). Leave it out and the night is treated as fully dark.
    """
    clear = 1 - (0.5 * cloud_low + 0.3 * cloud_mid + 0.2 * cloud_high) / 100
    moon = 1 - 0.6 * moon_lit * moon_up
    darkness = 1 - (bortle - 1) / 12
    haze = np.where(humidity >= 85, 0.8, 1.0)
    return np.clip(10 * clear * moon * darkness * haze * twilight_factor(sun_min_alt), 0, 10)


def twilight_factor(sun_min_alt):
    """How dark the night gets because of the Sun, from 0 (never dark) to 1 (fully dark).

    The Sun 6 degrees below the horizon is the end of civil twilight (still bright);
    18 degrees below is astronomical darkness. In between, the factor rises in a straight line.
    """
    return np.clip((-np.asarray(sun_min_alt, dtype=float) - 6) / 12, 0, 1)
