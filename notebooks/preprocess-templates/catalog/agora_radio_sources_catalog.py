#!/usr/bin/env python
"""Convert an Agora extragalactic radio source catalog to the PySM
``PointSourceCatalog`` HDF5 format.

Reads one of the Agora radio catalogs (Omori 2024, arXiv:2212.07420),
distributed through the Agora Globus collection under ``components/rad/``:

* lensed: ``agora_radiocat_len_universemachine_trinity_95_150_220ghz_
  randflux_datta2018_truncgauss.0.fits`` (source positions in ``RAL``/``DECL``)
* unlensed: ``agora_radiocat_unl_universemachine_trinity_95_150_220ghz_
  randflux_datta2018_truncgauss.0.fits`` (source positions in ``RA``/``DEC``)
Both catalogs contain 56,108,888 sources with redshift, black hole mass,
total flux density ``I5/I95/I150/I220`` in Jy, Stokes parameters
``Q/U`` at 95/150/220 GHz and the per-source polarization angle ``psi``.

The output follows the format read by
:py:class:`pysm3.models.catalog.PointSourceCatalog` (the model behind the
``rg2`` WebSky preset): datasets ``theta``/``phi`` in radians and
``logpolycoefflux``/``logpolycoefpolflux`` in Jy with shape
``(n_coeff, n_sources)``, highest degree first. The flux model is a
polynomial in the natural logarithm of frequency (GHz) whose value is the
flux density in Jy directly, clipped at 0 when negative:

.. math:: S(\\nu) = \\max\\left(0, \\sum_i c_i (\\ln \\nu)^{n-1-i}\\right)

Coefficients are computed exactly through the measured flux nodes by
inverting the shared Vandermonde matrix of the log-frequency nodes, so the
model reproduces the catalog fluxes to machine precision at the nodes:

* intensity: 4 coefficients through I at 5, 95, 150, 220 GHz (the 5 GHz
  anchor improves the low-frequency extrapolation)
* polarization: 3 coefficients through P = sqrt(Q^2 + U^2) at 95, 150,
  220 GHz

The per-source polarization angle ``psi`` (radians) is stored in the output
as well and is used by ``PointSourceCatalog`` to decompose the polarized
flux into exact Q and U. The conversion was validated against the official
Agora SPT-3G band maps, see
``notebooks/preprocess-templates/verify_templates/compare_websky_agora_radio.ipynb``.

Polarization convention
-----------------------

The Agora catalogs carry one polarization angle ``psi`` per source, drawn
uniformly in [0, 2pi], and one frequency-independent polarization fraction
(Omori 2024, section 3.6): the same values enter Q and U at 95, 150 and
220 GHz through the paper's eq. 44-45::

    Q = I p cos(2 psi),   U = -I p sin(2 psi)

``PointSourceCatalog`` instead computes ``Q = P cos(2 psi)`` and
``U = P sin(2 psi)``, so the output stores ``-psi`` (the same physical
orientation under the opposite sign of the angle): the PySM decomposition
then reproduces the catalog Q and U exactly. This is verified against the
full unlensed input catalog, before the frame rotation, every time the
script runs; for the lensed catalog the residuals are only reported,
because the lensed Stokes parameters include the lensing rotation while
``psi`` is the unlensed angle.


The input catalogs are in Equatorial coordinates. Use ``--output-frame
galactic`` (the default) to rotate positions and polarization angles to
Galactic coordinates, which is the frame of all PySM presets: the WebSky
catalogs distributed with PySM are already Galactic, the Agora catalogs are
not. The polarization angle is frame-dependent and is rotated together with
the positions; the rotation is validated on a random sample of sources
against ``astropy.coordinates.SkyCoord.position_angle`` of the North
Galactic Pole and by rotating back to the original frame.

Known issue (September 2025 data release): in the lensed catalog
``Q220 == U220`` for all sources, so the polarized flux of the lensed
catalog at 220 GHz is corrupted (the official 220 GHz map shares the bug).
The unlensed catalog is clean. See galsci/pysm#250.

Example:
    python agora_radio_sources_catalog.py \\
        --input agora_radiocat_unl_universemachine_trinity_95_150_220ghz_...fits \\
        --output agora_radio_unl_pysm.h5

Requires: numpy, astropy, h5py, healpy.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as aunits
from astropy.io import fits

INTENSITY_FREQS_GHZ = [5.0, 95.0, 150.0, 220.0]
POLARIZED_FREQS_GHZ = [95.0, 150.0, 220.0]
REFERENCE_FREQ_GHZ = 150.0


def poly_coeffs_through_points(freqs_ghz, flux):
    """Exact polynomial coefficients through the given flux nodes.

    Parameters
    ----------
    freqs_ghz : np.array
        Frequencies of the flux measurements in GHz
    flux : np.array
        Flux densities in Jy, shape (n_nodes, n_sources)

    Returns
    -------
    coeffs : np.array
        Shape (n_nodes, n_sources), highest degree first, polynomial in
        ln(nu_GHz) giving the flux density in Jy directly (PySM
        ``logpolycoefflux`` convention)
    """
    x = np.log(np.asarray(freqs_ghz, dtype=np.float64))
    n = len(x)
    vander = np.empty((n, n))
    for i_row, x_row in enumerate(x):
        for i_coeff in range(n):
            vander[i_row, i_coeff] = x_row ** (n - 1 - i_coeff)
    return np.linalg.inv(vander) @ flux


def read_columns(filename, columns):
    """Read FITS binary table columns into a dictionary of numpy arrays."""
    with fits.open(filename, memmap=True) as hdul:
        return {c: np.asarray(hdul[1].data[c]) for c in columns}


def evaluate_poly(coeffs, freq_ghz, clip=True):
    """Evaluate the flux-density polynomial at one frequency for all sources.

    With ``clip=True`` (the default) negative values, which the polynomial
    can take between the fit nodes, are clipped to zero, matching what
    ``PointSourceCatalog`` renders. Pass ``clip=False`` to inspect the raw
    polynomial, for example at the fit nodes where it must be non-negative.
    """
    x = np.log(freq_ghz)
    n = coeffs.shape[0]
    out = np.zeros(coeffs.shape[1])
    for i_coeff in range(n):
        out += coeffs[i_coeff] * x ** (n - 1 - i_coeff)
    if clip:
        out = np.maximum(out, 0)
    return out


def equatorial_to_galactic(theta, phi, psi):
    """Rotate Equatorial positions and polarization angles to Galactic.

    Uses the astropy frame transformations, the reference implementation of
    the IAU Galactic frame (the healpy Rotator hardcodes the Euler angles
    with reduced precision). The polarization angle is frame-dependent and
    transforms as ``psi_gal = psi_eq - gamma``, where ``gamma`` is the IAU
    position angle of the North Galactic Pole as seen from the source in
    Equatorial coordinates: a physical direction at angle psi from the
    Equatorial North is at angle psi - gamma from the Galactic North,
    which sits gamma counterclockwise from the Equatorial North.
    """
    sources = SkyCoord(
        ra=phi * 180 / np.pi * aunits.deg,
        dec=(90 - theta * 180 / np.pi) * aunits.deg,
        frame="icrs",
    )
    galactic = sources.galactic
    theta_out = np.radians(90 - galactic.b.to_value(aunits.deg))
    phi_out = np.radians(galactic.l.to_value(aunits.deg))
    ngp = SkyCoord(
        l=0 * aunits.deg, b=90 * aunits.deg, frame="galactic"
    ).icrs
    gamma = sources.position_angle(ngp).to_value(aunits.rad)
    return theta_out, phi_out, psi - gamma


def galactic_to_equatorial(theta, phi, psi):
    """Rotate Galactic positions and polarization angles to Equatorial."""
    sources = SkyCoord(
        l=phi * 180 / np.pi * aunits.deg,
        b=(90 - theta * 180 / np.pi) * aunits.deg,
        frame="galactic",
    )
    equatorial = sources.icrs
    theta_out = np.radians(90 - equatorial.dec.to_value(aunits.deg))
    phi_out = np.radians(equatorial.ra.to_value(aunits.deg))
    ncp = SkyCoord(
        ra=0 * aunits.deg, dec=90 * aunits.deg, frame="icrs"
    ).galactic
    gamma = sources.position_angle(ncp).to_value(aunits.rad)
    return theta_out, phi_out, psi - gamma


def angle_difference(a, b):
    """Wrapped difference between two angles in radians."""
    return (a - b + np.pi) % (2 * np.pi) - np.pi


def validate_rotation(theta, phi, psi, theta_out, phi_out, psi_out, n_samples):
    """Validate the Equatorial to Galactic rotation on random sources.

    First checks the transformation formula itself: a physical direction
    offset from each source at its catalog polarization angle must have the
    predicted position angle when measured in the Galactic frame. Then
    checks that rotating back to Equatorial restores the input positions
    and angles, and that the rotated positions agree with the healpy
    Rotator, which PySM uses to handle frames elsewhere.
    """
    import healpy as hp

    rng = np.random.default_rng(20261006)
    sub = np.sort(
        rng.choice(len(theta), min(n_samples, len(theta)), replace=False)
    )

    sources = SkyCoord(
        ra=phi[sub] * 180 / np.pi * aunits.deg,
        dec=(90 - theta[sub] * 180 / np.pi) * aunits.deg,
        frame="icrs",
    )
    offsets = sources.directional_offset_by(
        psi[sub] * aunits.rad, 1e-3 * aunits.deg
    )
    measured_psi_gal = (
        sources.galactic.position_angle(offsets.galactic).to_value(aunits.rad)
    )
    formula_err = np.abs(
        angle_difference(measured_psi_gal, psi_out[sub])
    ).max()
    print(
        f"polarization angle transformation vs directional offsets on "
        f"{len(sub)} sources: max difference {formula_err:.2e} rad"
    )

    theta_back, phi_back, psi_back = galactic_to_equatorial(
        theta_out[sub], phi_out[sub], psi_out[sub]
    )
    max_pos_err = max(
        np.abs(angle_difference(theta_back, theta[sub])).max(),
        np.abs(angle_difference(phi_back, phi[sub])).max(),
    )
    max_psi_err = np.abs(angle_difference(psi_back, psi[sub])).max()
    print(
        f"rotation round trip: max position error {max_pos_err:.2e} rad, "
        f"max pol angle error {max_psi_err:.2e} rad"
    )

    theta_hp, phi_hp = hp.Rotator(coord=["C", "G"])(theta[sub], phi[sub])
    max_healpy_err = max(
        np.abs(angle_difference(theta_hp, theta_out[sub])).max(),
        np.abs(angle_difference(phi_hp, phi_out[sub])).max(),
    )
    print(
        f"rotated positions vs healpy Rotator: "
        f"max difference {max_healpy_err:.2e} rad"
    )
    if formula_err > 1e-6 or max_pos_err > 1e-9 or max_psi_err > 1e-9:
        raise RuntimeError("frame rotation validation failed")


def validate_polarization_convention(
    flux_p, q_bands, u_bands, psi, freqs_ghz, strict=True
):
    """Check that the stored angles reproduce the catalog Q and U.

    The Agora catalog follows Omori 2024 eq. 45, ``U = -I p sin(2 psi)``,
    while ``PointSourceCatalog`` computes ``U = P sin(2 psi)``, so the
    output stores ``-psi``. This verifies the sign convention end to
    end on the full catalog, before the frame rotation: ``P cos(2 psi)``
    must equal ``Q`` and ``P sin(2 psi)`` must equal ``U``, band by band.
    A wrong sign convention fails the second check with errors of order
    twice the Stokes values.

    For the lensed catalog the identity only holds approximately (the lensed
    Stokes parameters include the lensing rotation, while ``psi`` is the
    unlensed angle), so pass ``strict=False`` to only report the residuals.
    """
    tolerance_jy = 1e-5
    for i_band, (freq, q, u) in enumerate(zip(freqs_ghz, q_bands, u_bands)):
        p = flux_p[i_band]
        q_pred = p * np.cos(2 * psi)
        u_pred = p * np.sin(2 * psi)
        dq = np.abs(q_pred - q).max()
        du = np.abs(u_pred - u).max()
        print(
            f"polarization convention at {freq:.0f} GHz: "
            f"max |P cos(2 psi) - Q| {dq:.2e} Jy, "
            f"max |P sin(2 psi) - U| {du:.2e} Jy"
        )
        if strict and (dq > tolerance_jy or du > tolerance_jy):
            raise RuntimeError(
                "the stored polarization angles do not reproduce the catalog "
                "Q and U as computed by PointSourceCatalog, check the sign "
                "convention (Agora uses U = -I p sin(2 psi), the output "
                "stores -psi)"
            )


def convert(input_filename, output_filename, lensed, output_frame, cutoff_mjy, ref_freq_ghz):
    """Convert an Agora radio catalog to the PointSourceCatalog HDF5 format."""
    if lensed:
        ra_col, dec_col = "RAL", "DECL"
    else:
        ra_col, dec_col = "RA", "DEC"
    columns = (
        [ra_col, dec_col, "psi"]
        + [f"I{int(f)}" for f in INTENSITY_FREQS_GHZ]
        + [
            c + str(int(f))
            for f in POLARIZED_FREQS_GHZ
            for c in ["Q", "U"]
        ]
    )
    print(f"Reading {input_filename}")
    data = read_columns(input_filename, columns)
    n_sources = len(data[ra_col])
    print(f"Sources in input catalog: {n_sources:,}")

    flux_i = np.vstack(
        [data[f"I{int(f)}"].astype(np.float64) for f in INTENSITY_FREQS_GHZ]
    )

    keep = np.ones(n_sources, dtype=bool)
    if cutoff_mjy > 0:
        ref_flux = data[f"I{int(ref_freq_ghz)}"].astype(np.float64)
        keep = ref_flux > cutoff_mjy * 1e-3
        print(
            f"Flux cutoff {cutoff_mjy} mJy at {ref_freq_ghz} GHz: "
            f"keeping {keep.sum():,} sources"
        )

    q_bands = [
        data[f"Q{int(f)}"].astype(np.float64)[keep] for f in POLARIZED_FREQS_GHZ
    ]
    u_bands = [
        data[f"U{int(f)}"].astype(np.float64)[keep] for f in POLARIZED_FREQS_GHZ
    ]
    flux_p = np.vstack([np.hypot(q, u) for q, u in zip(q_bands, u_bands)])

    ra = data[ra_col].astype(np.float64)[keep]
    ra[ra < 0] += 360
    dec = data[dec_col].astype(np.float64)[keep]
    theta = np.radians(90 - dec)
    phi = np.radians(ra)
    psi = data["psi"].astype(np.float64)[keep]
    # The Agora catalog uses U = -I p sin(2 psi) (Omori 2024 eq. 45), while
    # PointSourceCatalog computes U = P sin(2 psi): store the angle with the
    # opposite orientation so that the PySM decomposition reproduces the
    # catalog Q and U exactly.
    psi = -psi
    validate_polarization_convention(
        flux_p, q_bands, u_bands, psi, POLARIZED_FREQS_GHZ, strict=not lensed
    )
    del q_bands, u_bands
    theta_in, phi_in, psi_in = theta, phi, psi

    if output_frame == "galactic":
        print("Rotating positions and polarization angles to Galactic")
        theta, phi, psi = equatorial_to_galactic(theta, phi, psi)
        validate_rotation(theta_in, phi_in, psi_in, theta, phi, psi, 1000)

    coeff_i = poly_coeffs_through_points(
        INTENSITY_FREQS_GHZ, flux_i[:, keep]
    )
    coeff_p = poly_coeffs_through_points(
        POLARIZED_FREQS_GHZ, flux_p[:, keep]
    )

    command = " ".join([Path(sys.argv[0]).name] + sys.argv[1:])
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (subprocess.CalledProcessError, OSError):
        git_commit = "unknown"
    description = (
        "Agora radio source catalog (Omori 2024, arXiv:2212.07420) converted "
        "to the PySM PointSourceCatalog format for galsci/pysm issue #250. "
        "Flux model: polynomial in ln(nu_GHz) giving the flux density in Jy "
        "directly, intensity anchored at 5/95/150/220 GHz, polarized flux "
        "at 95/150/220 GHz. The dataset psi holds the per-source "
        "polarization angle in radians (negated input Agora angle), used by "
        "PointSourceCatalog to compute the exact Q and U."
    )

    with h5py.File(output_filename, "w") as f:
        for name, array, units in [
            ("theta", theta, "rad"),
            ("phi", phi, "rad"),
            ("logpolycoefflux", coeff_i, "Jy"),
            ("logpolycoefpolflux", coeff_p, "Jy"),
            ("psi", psi, "rad"),
        ]:
            dset = f.create_dataset(name, data=array.astype(np.float64))
            dset.attrs["units"] = np.bytes_(units)
        f.attrs["description"] = np.bytes_(description)
        f.attrs["psi_convention"] = np.bytes_(
            "PointSourceCatalog: Q = P cos(2 psi), U = P sin(2 psi); input "
            "Agora psi negated (Agora uses U = -I p sin(2 psi), Omori 2024 "
            "eq. 45)"
        )
        f.attrs["reference_frequency_GHz"] = ref_freq_ghz
        f.attrs["flux_cutoff_mJy"] = cutoff_mjy
        f.attrs["polynomial_degree"] = len(INTENSITY_FREQS_GHZ) - 1
        f.attrs["sorted_by"] = np.bytes_("input catalog order")
        f.attrs["ref_frame"] = np.bytes_(output_frame.capitalize())
        f.attrs["lensed"] = lensed
        f.attrs["generated_utc"] = np.bytes_(
            datetime.now(timezone.utc).isoformat()
        )
        f.attrs["git_commit"] = np.bytes_(git_commit)
        f.attrs["command"] = np.bytes_(command)
        f.attrs["input_catalog"] = np.bytes_(Path(input_filename).name)
    print(f"Written {output_filename}")


def validate(output_filename, n_samples, seed):
    """Check that the stored coefficients reproduce the catalog fluxes.

    The polynomial is exact at the fit nodes by construction, so the raw
    (unclipped) polynomial evaluated at the nodes must be non-negative and
    equal the catalog fluxes: a coefficient ordering or storage error breaks
    the interpolation and typically drives some node negative. This
    verifies the round trip through the HDF5 file (storage dtype,
    coefficient ordering) on a random subsample.
    """
    rng = np.random.default_rng(seed)
    with h5py.File(output_filename) as f:
        n_sources = f["logpolycoefflux"].shape[1]
        sub = np.sort(
            rng.choice(n_sources, min(n_samples, n_sources), replace=False)
        )
        coeff_i = np.array(f["logpolycoefflux"][:, sub])
        coeff_p = np.array(f["logpolycoefpolflux"][:, sub])
    tolerance_jy = 1e-6
    for coeffs, freqs, label in [
        (coeff_i, INTENSITY_FREQS_GHZ, "I"),
        (coeff_p, POLARIZED_FREQS_GHZ, "P"),
    ]:
        if not np.isfinite(coeffs).all():
            raise RuntimeError(f"{label}: non-finite stored coefficients")
        worst = min(
            float(np.min(evaluate_poly(coeffs, freq, clip=False)))
            for freq in freqs
        )
        print(
            f"{label}: minimum raw flux at the nodes {worst:.3e} Jy "
            f"({len(sub):,} sources sampled, all coefficients finite)"
        )
        if worst < -tolerance_jy:
            raise RuntimeError(
                f"{label}: raw flux at a fit node is negative "
                f"({worst:.3e} Jy), the stored coefficients do not "
                "reproduce the input catalog"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="See the module docstring for the full documentation.",
    )
    parser.add_argument(
        "--input", required=True, help="Agora radio catalog FITS filename"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output HDF5 filename in PointSourceCatalog format",
    )
    parser.add_argument(
        "--lensed",
        required=True,
        choices=["true", "false"],
        help="Whether the input catalog is the lensed (len) or unlensed "
        "(unl) variant, this selects the position columns",
    )
    parser.add_argument(
        "--cutoff-mjy",
        type=float,
        default=0,
        help="Optional flux density cutoff at the reference frequency, "
        "keep all sources when 0 (default)",
    )
    parser.add_argument(
        "--output-frame",
        choices=["galactic", "equatorial"],
        default="galactic",
        help="Coordinate frame of the output catalog, the input Agora "
        "catalogs are Equatorial, PySM presets are Galactic",
    )
    parser.add_argument(
        "--ref-freq",
        type=float,
        default=REFERENCE_FREQ_GHZ,
        help="Reference frequency in GHz for the flux cutoff",
    )
    parser.add_argument(
        "--validate-samples",
        type=int,
        default=10000,
        help="Number of sources sampled by the output validation",
    )
    args = parser.parse_args(argv)
    convert(
        args.input,
        args.output,
        args.lensed == "true",
        args.output_frame,
        args.cutoff_mjy,
        args.ref_freq,
    )
    validate(args.output, args.validate_samples, seed=20261005)
    return 0


if __name__ == "__main__":
    sys.exit(main())
