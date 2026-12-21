import math

WATER_PERMITTIVITY = 80.1
AIR_PERMITTIVITY = 1.0
WATER_DENSITY = 998.2
AIR_DENSITY = 1.2

PURE_WATER_CONDUCTIVITY = 0.005
CONDUCTIVITY_PER_GRAM_PER_LITER = 0.15

def check_fraction(name, value):
    if not (0.0 <= value <= 1.0):
        raise ValueError("%s must be in [0, 1], got %r" % (name, value))

def water_conductivity(salinity_g_per_liter):
    if salinity_g_per_liter < 0.0:
        raise ValueError("negative salinity: %r" % salinity_g_per_liter)
    return PURE_WATER_CONDUCTIVITY + CONDUCTIVITY_PER_GRAM_PER_LITER * salinity_g_per_liter

def crim_permittivity(porosity, saturation, solid_permittivity,
                      water_permittivity=WATER_PERMITTIVITY):
    check_fraction("porosity", porosity)
    check_fraction("saturation", saturation)
    if solid_permittivity < 1.0:
        raise ValueError("solid permittivity < 1: %r" % solid_permittivity)
    root = ((1.0 - porosity) * math.sqrt(solid_permittivity)
            + porosity * saturation * math.sqrt(water_permittivity)
            + porosity * (1.0 - saturation) * math.sqrt(AIR_PERMITTIVITY))
    return root * root

def mixture_density(porosity, saturation, solid_density,
                    water_density=WATER_DENSITY, air_density=AIR_DENSITY):
    check_fraction("porosity", porosity)
    check_fraction("saturation", saturation)
    if solid_density <= 0.0:
        raise ValueError("zero or negative solid density: %r" % solid_density)
    return ((1.0 - porosity) * solid_density
            + porosity * saturation * water_density
            + porosity * (1.0 - saturation) * air_density)

def archie_conductivity(porosity, saturation, salinity_g_per_liter,
                        factor_a=1.0, exponent_m=2.0, exponent_n=2.0,
                        solid_conductivity=0.0):
    check_fraction("porosity", porosity)
    check_fraction("saturation", saturation)
    if factor_a <= 0.0:
        raise ValueError("zero or negative factor a: %r" % factor_a)
    sigma_water = water_conductivity(salinity_g_per_liter)
    return ((1.0 / factor_a) * (porosity ** exponent_m) * (saturation ** exponent_n)
            * sigma_water + solid_conductivity)

def topp_permittivity(volumetric_water_content):
    t = volumetric_water_content
    if not (0.0 <= t <= 1.0):
        raise ValueError("water content outside [0, 1]: %r" % t)
    return 3.03 + 9.3 * t + 146.0 * t * t - 76.7 * t * t * t

def water_content(porosity, saturation):
    check_fraction("porosity", porosity)
    check_fraction("saturation", saturation)
    return porosity * saturation

def wave_speed(relative_permittivity):
    if relative_permittivity < 1.0:
        raise ValueError("relative permittivity < 1: %r" % relative_permittivity)
    light_speed = 299792458.0
    return light_speed / math.sqrt(relative_permittivity)
