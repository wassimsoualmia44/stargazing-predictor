import numpy as np

def sky_score(cloud_low,cloud_mid,cloud_high,moon_lit, moon_up, bortle, humidity):
    """we are getting cloud cover and humidity as percentages and the moon hovering as fraction  """
    clear = 1 - (0.5 * cloud_low + 0.3 * cloud_mid + 0.2 * cloud_high) / 100
    moon = 1 - 0.6 * moon_lit * moon_up
    darkness = 1 - (bortle - 1) / 12
    haze = np.where(humidity >= 85, 0.8, 1.0)
    return np.clip(10 * clear * moon * darkness * haze, 0, 10)