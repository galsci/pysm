import numpy as np
import psutil
import pytest
from astropy.tests.helper import assert_quantity_allclose

import pysm3
from pysm3 import units as u


@pytest.mark.parametrize("model_tag", ["s7"])
def test_synch_model_s7_noscaling(model_tag):
    nside = 2048

    freq = 23 * u.GHz

    model = pysm3.Sky(preset_strings=[model_tag], nside=nside)

    output = model.get_emission(freq)

    input_template = pysm3.models.read_map(
        f"synch/synch_template_nside{nside}_2023.02.25.fits",
        nside=nside,
        field=(0, 1, 2),
    )
    rtol = 1e-5

    assert_quantity_allclose(input_template, output, rtol=rtol)


@pytest.mark.parametrize("model_tag", ["s7"])
def test_synch_model_s7_44(model_tag):
    nside = 2048

    freq = 44 * u.GHz

    model = pysm3.Sky(preset_strings=[model_tag], nside=nside)

    output = model.get_emission(freq)

    input_template = pysm3.models.read_map(
        f"synch/synch_template_nside{nside}_2023.02.25.fits",
        nside=nside,
        field=(0, 1, 2),
    )

    freq_ref = 23 * u.GHz
    beta = pysm3.models.read_map(
        f"synch/synch_beta_nside{nside}_2023.02.16.fits",
        nside=nside,
        field=0,
    )
    curvature = pysm3.models.read_map(
        f"synch/synch_curvature_nside{nside}_2023.02.17.fits",
        nside=nside,
        field=0,
    )
    curvature_term = np.log((freq / (23 * u.GHz)) ** curvature)
    scaling = (freq / freq_ref) ** (beta + curvature_term)

    assert_quantity_allclose(input_template * scaling, output, rtol=1e-6)


@pytest.mark.parametrize("model_tag", ["s4", "s5"])
def test_synch_model_noscaling(model_tag):
    nside = 2048

    freq = 23 * u.GHz

    model = pysm3.Sky(preset_strings=[model_tag], nside=nside)

    output = model.get_emission(freq)

    input_template = pysm3.models.read_map(
        f"synch/synch_template_nside{nside}_2023.02.25.fits",
        nside=nside,
        field=(0, 1, 2),
    )
    rtol = 1e-5

    assert_quantity_allclose(input_template, output, rtol=rtol)


@pytest.mark.parametrize("model_tag", ["s4", "s5"])
def test_synch_44(model_tag):
    freq = 44 * u.GHz
    nside = 2048

    model = pysm3.Sky(preset_strings=[model_tag], nside=nside)

    output = model.get_emission(freq)

    input_template = pysm3.models.read_map(
        f"synch/synch_template_nside{nside}_2023.02.25.fits",
        nside=nside,
        field=(0, 1, 2),
    )

    freq_ref = 23 * u.GHz
    beta = (
        -3.1
        if model_tag == "s4"
        else pysm3.models.read_map(
            f"synch/synch_beta_nside{nside}_2023.02.16.fits",
            nside=nside,
            field=0,
        )
    )
    scaling = (freq / freq_ref) ** beta

    assert_quantity_allclose(input_template * scaling, output, rtol=1e-6)


@pytest.mark.skipif(
    psutil.virtual_memory().total * u.byte < 20 * u.GB,
    reason="Running s6 at high lmax requires 20 GB of RAM",
)
@pytest.mark.parametrize("freq", [23, 44])
def test_s6_vs_s5(freq):
    nside = 2048

    freq = freq * u.GHz

    output_s5 = pysm3.Sky(preset_strings=["s5"], nside=nside).get_emission(freq)
    s6_configuration = pysm3.sky.PRESET_MODELS["s6"].copy()
    del s6_configuration["class"]
    s6 = pysm3.models.PowerLawRealization(
        nside=nside, synalm_lmax=16384, seeds=[555, 444], **s6_configuration
    )
    output_s6 = s6.get_emission(freq)

    rtol = 1e-5

    assert_quantity_allclose(output_s5, output_s6, rtol=rtol, atol=0.05 * u.uK_RJ)


@pytest.mark.parametrize("model_tag", ["s8"])
def test_synch_model_s8_reference_frequencies(model_tag):
    """The s8 amplitude templates are returned unchanged at their own
    reference frequencies: Haslam 408 MHz in intensity, WMAP 23 GHz in Q/U.
    """

    nside = 64

    sky = pysm3.Sky(preset_strings=[model_tag], nside=nside)

    emission_408 = sky.get_emission(408 * u.MHz)
    assert_quantity_allclose(
        emission_408[0],
        pysm3.models.read_map(
            "synch_lowfreq/haslam408_1deg_2026.10.22.fits", nside=nside, field=0
        ),
        rtol=1e-8,
    )

    emission_23 = sky.get_emission(23 * u.GHz)
    assert_quantity_allclose(
        emission_23[1],
        pysm3.models.read_map(
            "synch_lowfreq/wmap23_Q_1deg_2026.10.22.fits", nside=nside, field=0
        ),
        rtol=1e-8,
    )
    assert_quantity_allclose(
        emission_23[2],
        pysm3.models.read_map(
            "synch_lowfreq/wmap23_U_1deg_2026.10.22.fits", nside=nside, field=0
        ),
        rtol=1e-8,
    )


@pytest.mark.parametrize("freq", [45 * u.MHz, 2.3 * u.GHz, 23 * u.GHz])
def test_synch_model_s8_curved_scaling(freq):
    """The s8 emission follows the curved power law of Irfan & Puglisi 2026,
    (nu / nu_ref) ** (beta + cs * ln(nu / 45 MHz)), with the intensity anchored
    at 408 MHz and the polarization at 23 GHz.
    """

    nside = 64

    output = pysm3.Sky(preset_strings=["s8"], nside=nside).get_emission(freq)

    beta = pysm3.models.read_map(
        "synch_lowfreq/beta_1deg_2026.10.22.fits", nside=nside, field=0
    )
    curvature = pysm3.models.read_map(
        "synch_lowfreq/cs_1deg_2026.10.22.fits", nside=nside, field=0
    )
    curvature_term = np.log((freq / (45 * u.MHz)) ** curvature)
    scaling_I = (freq / (408 * u.MHz)) ** (beta + curvature_term)
    scaling_P = (freq / (23 * u.GHz)) ** (beta + curvature_term)

    assert_quantity_allclose(
        pysm3.models.read_map(
            "synch_lowfreq/haslam408_1deg_2026.10.22.fits", nside=nside, field=0
        )
        * scaling_I,
        output[0],
        rtol=1e-6,
    )
    assert_quantity_allclose(
        pysm3.models.read_map(
            "synch_lowfreq/wmap23_Q_1deg_2026.10.22.fits", nside=nside, field=0
        )
        * scaling_P,
        output[1],
        rtol=1e-6,
    )
    assert_quantity_allclose(
        pysm3.models.read_map(
            "synch_lowfreq/wmap23_U_1deg_2026.10.22.fits", nside=nside, field=0
        )
        * scaling_P,
        output[2],
        rtol=1e-6,
    )


def test_synch_model_s8_preset_configuration():
    """The s8 preset declares its native resolution (Nside 256) and its
    1 degree pre-applied beam, which the get_emission output carries.
    """

    nside = 64

    sky = pysm3.Sky(preset_strings=["s8"], nside=nside)
    assert sky.components[0].max_nside == 256
    assert sky.pre_applied_fwhm == 1 * u.deg

    output = sky.get_emission(2 * u.GHz)
    assert output.pre_applied_fwhm == 1 * u.deg


def test_synch_model_s8_differs_from_s1():
    """s8 (low-frequency curved power law, 408 MHz intensity anchoring, Irfan
    & Puglisi 2026 spectral index and curvature) is a distinct model from the
    GHz-domain s1 (pure power law): at 2 GHz, inside the s8 validity range,
    both intensity and polarization differ by tens of percent or more.
    """

    nside = 64

    freq = 2 * u.GHz
    emission_s8 = pysm3.Sky(preset_strings=["s8"], nside=nside).get_emission(freq)
    emission_s1 = pysm3.Sky(preset_strings=["s1"], nside=nside).get_emission(freq)

    relative_difference_I = (
        np.abs(emission_s8[0] - emission_s1[0]) / np.abs(emission_s1[0])
    ).value
    assert np.median(relative_difference_I[np.isfinite(relative_difference_I)]) > 0.1

    polarization_s8 = np.hypot(emission_s8[1], emission_s8[2])
    polarization_s1 = np.hypot(emission_s1[1], emission_s1[2])
    relative_difference_P = (
        np.abs(polarization_s8 - polarization_s1) / np.abs(polarization_s1)
    ).value
    assert np.median(relative_difference_P[np.isfinite(relative_difference_P)]) > 0.2
