# Admissibility of Gravitational Extensions in TCGS–SEQUENTION

Henry Arellano-Peña, NEBIOT S.A.S.  
Version 1.8.1 · 1 January 2027

[Read the 94-page paper](TCGS_Gravitational_Extensions_v1_8_1.pdf) · [Download the verification archive](TCGS_Gravitational_Extensions_Verification_v1_8_1.zip) · [Browse the scripts](verification/) · [View the reports](verification/results/)

The paper studies which gravitational extensions are compatible with a prescribed reference mass and which observations can determine a smoothing length. The finite isolated reference has zero gain. A positive background defines a separate boundary problem. Section 4.14 states the outstanding physical assignment. The calculations use analytical and manufactured examples and introduce no new fitted physical parameters. The ECL remains unexhausted.

## Reproduce the calculations

Use Python 3.9 or newer. Extract the full verification archive or clone this repository and run the following commands from its root. Each command uses the Python standard library and runs offline.

~~~sh
python3 -B run_all.py
python3 -B refine_fields.py
~~~

The first command runs the paper’s 26 programs and compares their output with the 26 original reports in [verification/results](verification/results/). It leaves those files unchanged. Keep [verification](verification/) together because several programs import a companion module. Small floating-point differences between platforms can change a last printed digit.

The second command is an optional refinement of the field grid. It reuses the original moment and derivative calculations and compares its output with [field_grid_fine.txt](field_grid_fine.txt). The two notes below are additional checks on the frozen manuscript.

## Two checks on the interpretation

### Choosing external fields

Section 4.7.2 and Appendix A.16 screen pairs of external fields using the direction of the two changes in the Gaussian second moments. A change in sign of the derivative of this direction can make two widths compatible when the amplitude is unknown. A pole of the moment ratio alone does not establish ambiguity.

| Field grid | Distinct pairs | Pairs with a turn | Weaker field among flagged pairs | Lowest stronger field |
|---|---:|---:|---:|---:|
| Paper, 0.06 to 3.98 in steps of 0.04 | 4,851 | 127 (2.62%) | 1.14–1.46 | 1.50 |
| Refined, 0.06 to 4.00 in steps of 0.01 | 77,815 | 1,884 (2.42%) | 1.13–1.49 | 1.46 |

Both scans use 1,001 logarithmically spaced widths from $x=0.05$ to $5$. The derivative test checks both signs of $\det(d,\partial_xd)$ for the vector $d$ defined in Appendix A.16. Repeating it on 501 widths gives the same flagged pairs. Adjacent vector increments alone miss one turn on the finer field grid. For $(1.15,2.08)$ it occurs at $x\simeq0.05003120$, inside the first width interval.

Treat **about 1.13–1.51** for the weaker field as a guide to where extra care is useful. The pairs $(1.129,4.00)$ and $(1.504,1.505)$ also turn. The counts depend on the grid and do not estimate a probability for physical objects. Check the proposed fields themselves and reserve an independent observable when the second moments are ambiguous.

### Positive total density at criticality

For the regular, decaying uniform-reference problem in Theorem 8.14, Eq. (8.21) and Section 8.14 give

$$J_\star=1+\rho_c/\bar\rho.$$

Thus for $\epsilon_B=K\lVert\nabla w\rVert_\infty\le 1/100$ and strictly positive total density $\bar\rho+\rho_c>0$ everywhere, Eq. (8.55) forces $w=0$ for every $\tau>0$ under the theorem's hypotheses. The excess density may be negative where the total density stays positive. The theorem leaves existence beyond its exclusion bounds open.

## Verification index

| Program | Output | Purpose |
| --- | --- | --- |
| [verify_gravitational_extensions.py](verification/verify_gravitational_extensions.py) | [algebra_results.txt](verification/results/algebra_results.txt) | Exact cubic rank, three-probe rank and stability bound, slope threshold, matched-field and directional mass checks |
| [verify_far_field.py](verification/verify_far_field.py) | [far_field_results.txt](verification/results/far_field_results.txt) | Full constitutive flux and radial Gaussian readout of the smooth trial field in Table 4 |
| [verify_virial.py](verification/verify_virial.py) | [virial_results.txt](verification/results/virial_results.txt) | Radial moment, Gaussian gap, change of variables and Newton identities in Table 5 |
| [verify_local_transfer.py](verification/verify_local_transfer.py) | [local_transfer_results.txt](verification/results/local_transfer_results.txt) | Exact rank of the prescribed-field test, flux increments, factor of two and loss of orientation |
| [verify_flux_correction.py](verification/verify_flux_correction.py) | [flux_correction_results.txt](verification/results/flux_correction_results.txt) | Direct high-precision signed determinant comparison through the odd term of order eight in Appendix A.5 |
| [verify_angular_tail.py](verification/verify_angular_tail.py) | [angular_tail_results.txt](verification/results/angular_tail_results.txt) | Exact radial series, harmonic projections and the restricted exterior coefficients in Appendix A.6 |
| [verify_spatial_integrability.py](verification/verify_spatial_integrability.py) | [spatial_integrability_results.txt](verification/results/spatial_integrability_results.txt) | Exact rank of the quadratic curl and joint divergence maps, Appendix A.7 |
| [verify_critical_inverse.py](verification/verify_critical_inverse.py) | [critical_inverse_results.txt](verification/results/critical_inverse_results.txt) | Harmonic moments, mass and heat inversion for an anisotropic field, Appendix A.8 |
| [verify_anisotropic_exterior.py](verification/verify_anisotropic_exterior.py) | [anisotropic_exterior_results.txt](verification/results/anisotropic_exterior_results.txt) | Full angular projections through inverse order eight, translation and logarithmic resonance, Appendix A.9 |
| [verify_gaussian_test.py](verification/verify_gaussian_test.py) | [gaussian_test_results.txt](verification/results/gaussian_test_results.txt) | Explicit exclusion bounds, determinant and triaxial weighted equation, Appendix A.10 |
| [verify_point_response.py](verification/verify_point_response.py) | [point_response_results.txt](verification/results/point_response_results.txt) | Fourier and enclosed-mass checks of the force, sum rule, near-critical scaling and two crossings, Appendix A.11 |
| [verify_supercritical.py](verification/verify_supercritical.py) | [supercritical_results.txt](verification/results/supercritical_results.txt) | Linear sphere condition, quotient norm, compatible mass and sampled residual, Appendix A.13 |
| [verify_zero_field.py](verification/verify_zero_field.py) | [zero_field_results.txt](verification/results/zero_field_results.txt) | Exact exterior determinant and sign-certified radial inversion in the unsmoothed law, Appendix A.13 |
| [verify_selector_response.py](verification/verify_selector_response.py) | [selector_response_results.txt](verification/results/selector_response_results.txt) | Prescribed-field determinant derivatives, selector relabeling and one-shell rank loss |
| [verify_finite_reference.py](verification/verify_finite_reference.py) | [finite_reference_results.txt](verification/results/finite_reference_results.txt) | Finite profiles, two central responses, pushforward and finite-amplitude exterior |
| [verify_gain_moments.py](verification/verify_gain_moments.py) | [gain_moments_results.txt](verification/results/gain_moments_results.txt) | Cumulant inversion, common-source comparison and regularization limits |
| [verify_exterior_scale.py](verification/verify_exterior_scale.py) | [exterior_scale_results.txt](verification/results/exterior_scale_results.txt) | Exact off-critical gain and length recovery for two displacement maps |
| [verify_critical_scale.py](verification/verify_critical_scale.py) | [critical_scale_results.txt](verification/results/critical_scale_results.txt) | Critical monopole, dipole and degree-three recovery with translation and log checks |
| [verify_source_units.py](verification/verify_source_units.py) | [source_units_results.txt](verification/results/source_units_results.txt) | Nonlinear angular normalization, coordinate change and dimensional rescaling |
| [verify_source_transport.py](verification/verify_source_transport.py) | [source_transport_results.txt](verification/results/source_transport_results.txt) | Positive-width recovery using reference masses, held-out cumulative mass and two conservative allocations |
| [verify_finite_amplitude.py](verification/verify_finite_amplitude.py) | [finite_amplitude_results.txt](verification/results/finite_amplitude_results.txt) | Radial linear flux, 20 pairs of ordered iterations, mesh comparisons and reflected heat residuals |
| [verify_preparation_records.py](verification/verify_preparation_records.py) | [preparation_records_results.txt](verification/results/preparation_records_results.txt) | Single-family coefficient inversion, two finite preparations, common width and common pair |
| [verify_reference_stretch.py](verification/verify_reference_stretch.py) | [reference_stretch_results.txt](verification/results/reference_stretch_results.txt) | Three mass pairs, radius bias, withheld quantile, sensitivities and mesh refinement |
| [verify_external_fields.py](verification/verify_external_fields.py) | [external_fields_results.txt](verification/results/external_fields_results.txt) | Gaussian angular moments, field pairs, repeated ratio, fourth radial moment and Newtonian limit |
| [verify_field_grid.py](verification/verify_field_grid.py) | [field_grid_results.txt](verification/results/field_grid_results.txt) | 4,851 field pairs, direction changes, poles and an off-grid example |
| [verify_stretch_precision.py](verification/verify_stretch_precision.py) | [stretch_precision_results.txt](verification/results/stretch_precision_results.txt) | Outer quantile, joint stretch fit and precision from 13 radius differences |

## Computational assistance and license

The manuscript describes the use of OpenAI language models in mathematical development, critical checking, writing and code preparation. The author retains responsibility for the scientific content and publication decisions.

Copyright © 2027 Henry Arellano-Peña. This article and its original calculations are distributed under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).
