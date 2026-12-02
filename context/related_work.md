# Related work, baselines and venue — verified source list

Compiled 2026-11-16. Access date for every URL below is 2026-11-16.
This file feeds `context/paper_context.md` §6. Nothing in it was written from
memory: memory supplied search leads, and every entry states what was actually
opened.

## How to read the status marks

- **VERIFIED (full text)** — the paper or document itself was opened and read
  (open-access PDF, author manuscript in an institutional repository, or the
  specification itself). Claims attributed to it come from the text.
- **VERIFIED (abstract only)** — bibliographic data confirmed against the
  publisher's Crossref deposit (`api.crossref.org/works/<DOI>`), and the
  abstract was read. The source of the abstract is named. The summary is
  restricted to what the abstract says.
- **BIBLIOGRAPHIC ONLY — content UNVERIFIED** — title, authors, venue, volume,
  pages and year are confirmed against Crossref, but neither abstract nor text
  could be opened (Elsevier's ScienceDirect and MDPI returned HTTP 403 to
  automated requests, and the indexes held no abstract). The entry may be cited
  for *existence*; any sentence about what it shows must be checked by a human
  with library access before it enters the draft.
- **UNVERIFIED** — not confirmed; the reason is given.

Two access limits apply throughout. (1) ScienceDirect and mdpi.com block
automated fetches, so for Elsevier papers only Crossref metadata was available
unless an open copy existed; for MDPI papers the abstract came from Crossref or
OpenAlex. (2) Abstracts taken from OpenAlex or Semantic Scholar are index
copies of the publisher abstract, not the publisher page itself, and some were
truncated at about 1,300 characters.

---

## 1. Mandlburger and co-workers: the sensor, the river, the reference data

**M1. Mandlburger, G., Rhomberg-Kauert, J., Gueguen, L.-A., Mulsow, C.,
Brezovsky, M., Dammert, L., Haines, J., Glas, S., Himmelsbach, T., Schulte,
F., Amon, P., Winiwarter, L., Jutzi, B., Maas, H.-G. (2025). Mapping shallow
inland running waters with UAV-borne photo and laser bathymetry — The Pielach
River showcase. *Hydrographische Nachrichten – Journal of Applied
Hydrography*, HN 130 (03/2025), pp. 42–55. DOI 10.23784/HN130-06.**
VERIFIED (full text) — https://www.dhyg.de/images/fachbeitraege/DOI_10.23784_HN130-06.pdf
(page range 42–55 is from the dataset record M2; the PDF footers show 43–54).

The paper of the reference dataset. It describes the October 2024 campaign
after the September 2024 flood: a RIEGL VQ-840-GL survey at 60 m AGL (532 nm,
elliptical Palmer scan, ±20° lateral / ±14° along-track field of view) and a
RIEGL miniVUX-3UAV near-infrared survey. Waveforms of the green scanner were
processed "using the standard OWP approach and the water-specific
Surface-Volume-Bottom (SVB) algorithm (Schwarz et al. 2019)". It states that
OWP "uses a reduced set of the recorded waveforms around signal peaks to
extract points online during flight", that SVB is applied in post-processing
and fits an exponential decomposition, "requiring an extended record of the
reflected laser pulse", and that SVB "improves the water surface detection".
SVB points on land are called outliers "because the algorithm is tailored for
bathymetric waveforms". Refraction correction used a gridded water-surface
model derived from the **near-infrared** scanner's water-surface returns, gaps
filled by interpolation, in OPALS module Snellius. Its Fig. 2 caption gives
the waveform units used in our data (one sample ≈ 0.5 ns, amplitude in ADC
units). Underwater accuracy against total-station points: 0.5 cm ± 2 cm.

What it does **not** contain: any description of how the point cloud was
classified. The word "classification" does not occur in connection with the
LiDAR points, and no ASPRS class is mentioned. The paper's contribution is the
benchmark and three image-based bathymetry methods, not water/land
classification.

**M2. Mandlburger, G. et al. (2025). Pielach River research dataset October
2024 — Mapping shallow inland running waters with UAV-borne photo and laser
bathymetry. TU Wien Research Data, version 1.0.0, CC BY 4.0. DOI
10.48436/taz19-r6618.** VERIFIED (record page, top-level `readme.txt`, and
the `readme.txt` inside archives 03, 04 and 05 were downloaded and read) —
https://researchdata.tuwien.ac.at/doi/10.48436/taz19-r6618

Published 2025-03-07, 50.2 GiB, eleven folders. The classified topo-bathymetric
subset (`03_LiDAR_topobathy_classified`) is described as "geo-referenced,
strip-adjusted, refraction-corrected, classified", LAS 1.4 point format 6,
with extra bytes Reflectance [dB], Amplitude [dB] and FWA ("full waveform
indicator, 0|1"). Its class list, verbatim from the folder readme:

| Code | Readme wording |
|---|---|
| 2 | (dry) ground |
| 3 / 4 / 5 | low / medium / high vegetation |
| 7 | low point (outlier) |
| 18 | high point (outlier) |
| 40 | river bottom |
| 41 | water surface |
| 43 | water colum (outlier) |

The topographic subset (`04_LiDAR_topo_classified`) lists 2, 3, 4, 5,
"9 ... water (surface)" and "40 ... submerged ground (river bottom)". The
water-surface model (`05`) is a 0.5 m GeoTIFF.

How the classification was produced is **not described publicly** beyond one
line in the top-level readme's software list: "Pix4Dsurvey (point cloud
labelling)", next to RiPROCESS, OPALS and CloudCompare. There is no statement
of rules, thresholds, manual editing extent or accuracy. A paper using these
classes as reference must say so, and should describe them as "the classes
shipped with the dataset" rather than as a documented product of OWP + SVB.

Two things to correct in our own notes. (a) **Class 43 is used by the dataset
for water-column outliers**, not for the ASPRS meaning "submerged object"
(see A2 below). It is still a below-surface return, so counting it as water is
defensible, but the paper must use the dataset's wording. (b) The record's
description gives the acquisition date once as "October 24-25, 2025"; the
readme and the paper say 2024. That is a typo in the record.

**M3. Mandlburger, G., Pfennigbauer, M., Schwarz, R., Flöry, S., Nussbaumer,
L. (2020). Concept and Performance Evaluation of a Novel UAV-Borne
Topo-Bathymetric LiDAR Sensor. *Remote Sensing* 12(6), 986. DOI
10.3390/rs12060986.** BIBLIOGRAPHIC ONLY — content UNVERIFIED (Crossref
confirms the record; mdpi.com returned 403 and no index held the abstract).
Per its title this is the sensor-concept paper for the VQ-840-G family; M5
cites it for the sensor. Read it before attributing any specification to it;
use the datasheet (S1) for numbers.

**M4. Mandlburger, G., Pfennigbauer, M., Pfeifer, N. (2013). Analyzing near
water surface penetration in laser bathymetry — A case study at the River
Pielach. *ISPRS Annals* II-5/W2, 175–180. DOI
10.5194/isprsannals-II-5-W2-175-2013.** VERIFIED (abstract only, Crossref).
VQ-820-G (532 nm) and VQ-580 (1064 nm) flown together over the Pielach. The
green first returns do not mark the water surface: mean penetration into the
water column is 10–25 cm relative to the NIR reference, but the *upper hull*
of the green surface echoes agrees with NIR to centimetres, so a water-surface
model can be derived from green echoes alone. Relation to us: this is the
published basis for taking the *top* of a dense layer, not its mean, as the
water sheet, and for our +0.3 m margin being generous.

**M5. Mandlburger, G., Hauer, C., Wieser, M., Pfeifer, N. (2015).
Topo-Bathymetric LiDAR for Monitoring River Morphodynamics and Instream
Habitats — A Case Study at the Pielach River. *Remote Sensing* 7(5),
6160–6195. DOI 10.3390/rs70506160.** VERIFIED (full text, TU Wien repository
copy) — https://repositum.tuwien.at/bitstream/20.500.12708/177/2/Mandlburger%20Gottfried%20-%202015%20-%20Topo-bathymetric%20LiDAR%20for%20monitoring%20river...pdf

**The closest prior art for water/land separation on this river.** §3.2
derives the water-surface model *semi-automatically*: the cloud is cut into
cross-sections perpendicular to a 2-D river axis and "the operator ... manually
defines the water level height ... and the lateral extent" per section, with
automatic extrapolation between sections; the result is a 0.5 m grid. §3.3 then
states: "All points on or below this surface are classified as water (i.e.,
wet points)". Wet points are split into surface, body and bottom using
reflectance, depth below the surface model and neighbourhood density, with
three kinds of thresholds (depth, reflectance, neighbourhood) that the authors
say depend on Secchi depth, point density and atmospheric conditions. The
paper notes that at low flow only 25% of 1 m² cells held a surface echo, and
that occasional misclassification was accepted because the goal was a terrain
model. Relation to us: this is an elevation rule against a local surface model
plus a reflectance cue — the same two signals our bootstrap uses — but the
surface comes from an operator and the thresholds are set per mission.

**M6. Mandlburger, G., Pfennigbauer, M., Schwarz, R., Pöppl, F. (2023). A
Decade of Progress in Topo-Bathymetric Laser Scanning Exemplified by the
Pielach River Dataset. *ISPRS Annals* X-1/W1-2023, 1123–1130. DOI
10.5194/isprs-annals-X-1-W1-2023-1123-2023.** VERIFIED (full text) —
https://isprs-annals.copernicus.org/articles/X-1-W1-2023/1123/2023/

Reviews Pielach surveys since 2013 with four sensors. Its §2.2 is the only
public text found that explains **what a RIEGL bathymetric scanner stores of a
waveform** — see S3 below, where it is quoted. It also reports that SVB finds
the surface and the bottom "with a higher probability" than OWP's independent
trigger, and that no SVB surface echo is resolvable where depth is below the
pulse length (about 25 cm). It names "precise modeling of dynamic water
surfaces" and "full waveform processing in complex" situations as open topics.

**M7. Mandlburger, G., Jutzi, B. (2019). On the Feasibility of Water Surface
Mapping with Single Photon LiDAR. *ISPRS Int. J. Geo-Information* 8(4), 188.
DOI 10.3390/ijgi8040188.** VERIFIED (abstract only, Crossref). Conference
version: Mandlburger & Jutzi (2018), *ISPRS Annals* IV-1, 109–116, DOI
10.5194/isprs-annals-IV-1-109-2018, VERIFIED (abstract only, Crossref). Green
returns underestimate water level; aggregated to 10 m cells the mean deviation
from a reference level is under 5 cm, at 1–5 m cells the underestimate is
5–20 cm. Relation: quantifies how cell size trades against surface bias, which
bears on our 2 m surface grid.

**M8. Mandlburger, G. (2022). A review of active and passive optical methods
in hydrography. *The International Hydrographic Review* 28, 8–52. DOI
10.58440/ihr-28-a15.** VERIFIED (abstract only, Crossref). Review covering
laser bathymetry, photo bathymetry and spectrally derived bathymetry, with a
stated focus on refraction correction and signal processing. A general
background citation.

**M9. Rhomberg-Kauert, J., Dammert, L., Grömer, M., Pfennigbauer, M.,
Mandlburger, G. (2024). Macrophyte detection with bathymetric LiDAR —
Applications of high-dimensional data analysis for submerged ecosystems. *The
International Hydrographic Review* 30(2), 98–115. DOI 10.58440/ihr-30-2-a16.**
VERIFIED (abstract only, Crossref). Detects submerged vegetation by
"high-dimensional data analysis and clustering", i.e. without training labels,
and scores it against manual annotation (mean precision 0.70–0.86). Relation:
the same group has already published an unsupervised classifier for a
bathymetric-LiDAR class, so "no labels" alone is not new in this literature;
the target class (vegetation, not water/land) and the use of waveforms differ.

**M10. Wagner, N., Franke, G., Schmieder, K., Mandlburger, G. (2024).
Automatic Classification of Submerged Macrophytes at Lake Constance Using
Laser Bathymetry Point Clouds. *Remote Sensing* 16(13), 2257. DOI
10.3390/rs16132257.** VERIFIED (abstract only, Crossref). A decision-based
(rule) classifier for three underwater vegetation classes; the abstract reports
good results in training areas and "certain deficiencies" in independent test
areas. Relation: a published case of rule thresholds not carrying over to new
areas, in the same sensor family.

**M11. Pournodrati, L. A., Mandlburger, G., Soergel, U. (2026). Multi-branch
Deep Learning Architecture for bathymetric LiDAR Point Cloud Classification.
*ISPRS Annals* XI-1-2026, 81–90. DOI 10.5194/isprs-annals-XI-1-2026-81-2026.**
VERIFIED (full text) — https://isprs-annals.copernicus.org/articles/XI-1-2026/81/2026/

Supervised, on annotated clouds. Three branches (XYZ; a 1-D U-Net on RGB; a
1-D U-Net on per-point "waveform-derived attributes", meaning intensity,
return number and number of returns — or amplitude, reflectance and pulse
deviation for RIEGL data — not the sampled waveform). Classes include water
surface, seabed, ground, vegetation. Two datasets: Stavanger (Optech CZMIL
SuperNova) and Loosdorf ponds (RIEGL VQ-840-G, described in M9). On Loosdorf one pond
trains and another tests: overall accuracy 78.56%, mIoU 59.6%. Relation: the
most recent supervised work with Mandlburger as co-author; it needs
annotation, uses no raw waveform, and its own cross-pond test shows a marked
drop between two ponds of one survey.

**M12. Pournodrati, L. A., Baba, M. M., Gangelhoff, J., Sörgel, U. (2025).
Multi-scale Transformer-based classification of bathymetric LiDAR data in
shallow water environments. *ISPRS Archives* XLVIII-2/W10-2025, 1–6. DOI
10.5194/isprs-archives-XLVIII-2-W10-2025-1-2025.** VERIFIED (abstract only,
Crossref). Voxel-based window-attention network for bathymetric point clouds;
supervised. Background only.

---

## 2. Sensor specification, OWP and SVB — and what is public about waveform storage

**S1. RIEGL Laser Measurement Systems GmbH (2026). RIEGL VQ-840-GL Data
Sheet, dated 2026-08-27.** VERIFIED (full text) —
https://www.riegl.com/fileadmin/media/Products/05_Bathymetry_Scanning/RIEGL_VQ-840-GL/RIEGL_VQ-840-GL_Datasheet_2026-08-27.pdf
(linked from https://www.riegl.com/en-uk/products/detail/riegl-vq-840-gl).

Stated values: laser wavelength 532 nm; pulse repetition rate 50–200 kHz;
beam divergence selectable 1–6 mrad; receiver field of view selectable
3–18 mrad; nearly elliptic scan, ±20° across and ±14° along track; accuracy
20 mm, precision 15 mm (one sigma at 150 m); up to 15 targets per pulse in
online waveform processing; maximum depth 1.7 / 1.8 / 2.0 Secchi depths at
200 / 100 / 50 kHz; about 9.8 kg. Measuring principle: "echo signal
digitization, online waveform processing, full waveform recording". On
storage it says only "concurrent comprehensive full waveform storage for all
measurements for subsequent full waveform analysis" and that "the digitized
echo waveforms can be stored for subsequent off-line full waveform analysis".
Cite the datasheet by its date; the 2024 survey predates this revision, and an
older revision (2024-08-30) exists on third-party sites but was not read.

**S2. Pfennigbauer, M., Wolf, C., Weinkopf, J., Ullrich, A. (2014). Online
waveform processing for demanding target situations. *Proc. SPIE* 9080, Laser
Radar Technology and Applications XIX, 90800J. DOI 10.1117/12.2052994.**
VERIFIED (abstract only; Crossref for the record, OpenAlex for the abstract).
The abstract says RIEGL instruments provide point clouds by online waveform
processing, or full waveform data for external analysis, or both, and studies
OWP's limits in turbid media using a fog chamber. This is the reference M1
gives for OWP. It is not a description of the bathymetric export format.

**S2b. Pfennigbauer, M., Ullrich, A. (2010). Improving quality of laser
scanning data acquisition through calibrated amplitude and pulse deviation
measurement. *Proc. SPIE* 7684, Laser Radar Technology and Applications XV,
76841F. DOI 10.1117/12.849641.** VERIFIED (abstract only; Crossref, OpenAlex).
Introduces calibrated amplitude, reflectance and pulse deviation as OWP
outputs. This is the citation for where `reflectance_dB` comes from.

**S3. What is and is not public about waveform storage and "SVB export".**

Public, and quotable:
- M6 §2.2: "The effective rate at which sampled waveform blocks are stored,
  the length of the sample blocks, and the way their locations within the
  range gate is determined generally depend on the instrument type and the
  chosen measurement rate." Recording "can be triggered by signal detection
  performed on the digitized echo signal within the instrument in real-time.
  This conditional waveform storage ... record[s] only potentially
  'interesting' parts of the return signal." And: "Starting with the VQ-840-G,
  the possibility of unconditional waveform recording was introduced. This
  means that waveforms are stored in a predefined section of the range gate
  for every laser shot without employing any target detection."
- M1: OWP uses "a reduced set of the recorded waveforms around signal peaks";
  SVB needs "an extended record of the reflected laser pulse".
- SVB itself is published in detail (W3, W4 below).

Not public, as far as this search found:
- No RIEGL document or paper describes an *SVB export format*, and none says
  that SVB or RiPROCESS writes "only samples around each echo". The storage
  behaviour is described as a property of the **recording mode of the
  instrument** (conditional sample blocks versus unconditional recording of a
  range-gate section), not of the SVB algorithm.
- The RiPROCESS implementation of SVB, its parameters, and the file format
  from which per-point waveform tables are exported are not documented in
  anything opened here. RIEGL's waveform library documentation was not found.
- Which recording mode each of our two surveys used is not stated in any
  public source. That the Pielach rows hold short non-contiguous sample blocks
  and the Inn rows hold about 700 contiguous samples is our own measurement.

Consequence for the paper: **do not write "the SVB export stores only samples
around each echo".** What can be written and cited is: RIEGL bathymetric
scanners store waveforms either as detection-triggered sample blocks or
unconditionally over a section of the range gate (M6); our Pielach records
have the form of the first and our Inn records the form of the second; which
setting produced each is an inference from the data, not a documented fact.
This also sharpens the transfer discussion: the difference between the two
sites' waveform records is consistent with a recording-mode difference, which
is a survey setting and not a site property.

---

## 3. Full-waveform decomposition and deconvolution

**W1. Hofton, M. A., Minster, J. B., Blair, J. B. (2000). Decomposition of
laser altimeter waveforms. *IEEE Trans. Geosci. Remote Sens.* 38(4),
1989–1996. DOI 10.1109/36.851780.** VERIFIED (abstract only; Crossref,
OpenAlex). Decomposes a return waveform into Gaussian components, initialised
from inflection points of a smoothed copy and optimised by
Levenberg–Marquardt; demonstrated on LVIS data. The foundational Gaussian
decomposition citation.

**W2. Wagner, W., Ullrich, A., Ducic, V., Melzer, T., Studnicka, N. (2006).
Gaussian decomposition and calibration of a novel small-footprint
full-waveform digitising airborne laser scanner. *ISPRS J. Photogramm. Remote
Sens.* 60(2), 100–112. DOI 10.1016/j.isprsjprs.2005.12.001.** BIBLIOGRAPHIC
ONLY — content UNVERIFIED (Elsevier 403; no abstract in any index).

**W2b. Mallet, C., Bretar, F. (2009). Full-waveform topographic lidar:
State-of-the-art. *ISPRS J. Photogramm. Remote Sens.* 64(1), 1–16. DOI
10.1016/j.isprsjprs.2008.09.007.** BIBLIOGRAPHIC ONLY — content UNVERIFIED.

**W2c. Jutzi, B., Stilla, U. (2006). Range determination with waveform
recording laser systems using a Wiener Filter. *ISPRS J. Photogramm. Remote
Sens.* 61(2), 95–107. DOI 10.1016/j.isprsjprs.2006.09.001.** BIBLIOGRAPHIC
ONLY — content UNVERIFIED.

**W2d. Roncat, A., Bergauer, G., Pfeifer, N. (2011). B-spline deconvolution
for differential target cross-section determination in full-waveform laser
scanning data. *ISPRS J. Photogramm. Remote Sens.* 66(4), 418–428. DOI
10.1016/j.isprsjprs.2011.02.002.** BIBLIOGRAPHIC ONLY — content UNVERIFIED.

**W3. Schwarz, R., Pfeifer, N., Pfennigbauer, M., Ullrich, A. (2017).
Exponential Decomposition with Implicit Deconvolution of Lidar Backscatter
from the Water Column. *PFG – J. Photogramm. Remote Sens. Geoinf. Sci.* 85(3),
159–167. DOI 10.1007/s41064-017-0018-z.** VERIFIED (abstract only; Crossref
for the record, TU Wien repository page for the abstract) —
https://repositum.tuwien.at/handle/20.500.12708/18388. Fits a model of
exponential segments, motivated by water-column backscatter physics, using
the stored system waveform, so that deconvolution is implicit in the fit;
shown on a nearshore airborne survey. (The repository page lists pages 1–13
for the manuscript; use Crossref's 159–167.)

**W4. Schwarz, R., Mandlburger, G., Pfennigbauer, M., Pfeifer, N. (2019).
Design and evaluation of a full-wave surface and bottom-detection algorithm
for LiDAR bathymetry of very shallow waters. *ISPRS J. Photogramm. Remote
Sens.* 150, 1–10. DOI 10.1016/j.isprsjprs.2019.02.002.** VERIFIED (full text,
accepted manuscript) — https://repositum.tuwien.at/bitstream/20.500.12708/18381/1/Schwarz%20Roland%20-%202019%20-%20Design%20and%20Evaluation%20of%20a%20Full-Wave%20Surface%20and...pdf

**The SVB paper.** Target problem: water shallower than 2 m, where surface and
bottom echoes are hard to separate; single 532 nm wavelength. The abstract
reports negligible bias and virtually no depth dependence against
total-station reference. The sensor section says "depending on trigger
conditions, the waveform data are evaluated on-line and additionally stored
to disk for post processing". SVB assumes water: it does not decide whether a
pulse hit water or land, which is why M1 treats SVB points on land as
outliers. Relation: SVB answers "where are surface and bottom within a water
waveform"; our paper answers the prior question "is this return water or
land", using the waveform as a classifier input rather than fitting a physical
model to it.

**W5. Li, N., Truong, M.-L., Schwarz, R., Pfennigbauer, M., Ullrich, A.
(2024). Deep learning assisted exponential waveform decomposition for
bathymetric LiDAR. *ISPRS Archives* XLVIII-2-2024, 195–202. DOI
10.5194/isprs-archives-XLVIII-2-2024-195-2024.** VERIFIED (abstract only,
Crossref). Networks trained on *synthetic* waveforms supply initial values for
the exponential decomposition; applied to real VQ-840-G waveforms. Relation:
RIEGL's own group already applies deep learning to raw VQ-840-G waveforms
without hand labels — by simulation rather than by bootstrap — and for
decomposition rather than classification.

**W6. Abady, L., Bailly, J.-S., Baghdadi, N., Pastol, Y., Abdallah, H.
(2014). Assessment of Quadrilateral Fitting of the Water Column Contribution
in Lidar Waveforms on Bathymetry Estimates. *IEEE Geosci. Remote Sens. Lett.*
11(4), 813–817. DOI 10.1109/LGRS.2013.2279271.** VERIFIED (abstract only;
Crossref, OpenAlex). Two Gaussians (surface, bottom) plus a quadrilateral for
the water column, on simulated waveforms.

**W7. Xing, S., Wang, D., Xu, Q., Lin, Y., Li, P., Jiao, L., Zhang, X., Liu,
C. (2019). A Depth-Adaptive Waveform Decomposition Method for Airborne LiDAR
Bathymetry. *Sensors* 19(23), 5065. DOI 10.3390/s19235065.** VERIFIED
(abstract only, Crossref). Different models for shallow and deep waveforms;
RMSE 0.09 m for the water surface.

**W8. Wang, C., Li, Q., Liu, Y., Wu, G., Liu, P., Ding, X. (2015). A
comparison of waveform processing algorithms for single-wavelength LiDAR
bathymetry. *ISPRS J. Photogramm. Remote Sens.* 101, 22–35. DOI
10.1016/j.isprsjprs.2014.11.005.** BIBLIOGRAPHIC ONLY — content UNVERIFIED.

**W9. Kogut, T., Bakuła, K. (2019). Improvement of Full Waveform Airborne
Laser Bathymetry Data Processing based on Waves of Neighborhood Points.
*Remote Sensing* 11(10), 1255. DOI 10.3390/rs11101255.** VERIFIED (abstract
only, Crossref). Secondary analysis of waveforms using neighbouring pulses to
recover seabed objects. Background.

---

## 4. Water-surface and bottom detection; refraction correction

M4, M5, M7 and W4 above are the core of this group. In addition:

**R1. Westfeld, P., Maas, H.-G., Richter, K., Weiß, R. (2017). Analysis and
correction of ocean wave pattern induced systematic coordinate errors in
airborne LiDAR bathymetry. *ISPRS J. Photogramm. Remote Sens.* 128, 314–325.
DOI 10.1016/j.isprsjprs.2017.04.008.** BIBLIOGRAPHIC ONLY — content
UNVERIFIED. Cited by M1 for the effect of non-planar water surfaces.

**R2. Szafarczyk, A., Toś, C. (2022, issue dated 2023). The Use of Green
Laser in LiDAR Bathymetry: State of the Art and Recent Advancements. *Sensors*
23(1), 292. DOI 10.3390/s23010292.** VERIFIED (abstract only, Crossref).
General review; states green lasers reach about three Secchi depths.

**R3. Guenther, G. C., Cunningham, A. G., LaRocque, P. E., Reid, D. J.
(2000). Meeting the accuracy challenge in airborne lidar bathymetry. Proc.
20th EARSeL Symposium, Dresden.** UNVERIFIED — no DOI, not opened; known only
from M1's reference list. **Philpot, W. (ed.) (2019). Airborne Laser
Hydrography II. Cornell University Library, hdl.handle.net/1813/58722.**
UNVERIFIED — listed in M1's references, not opened.

Refraction correction as applied to the reference data is described in M1
(Snell's law at a gridded water-surface model, OPALS Snellius, citing M5).
Our paper classifies points and does not correct refraction; one sentence and
M1/M5 suffice.

---

## 5. Automatic water/land and water-surface classification of LiDAR

### 5a. Rules on elevation, intensity and geometry

**C1. Höfle, B., Vetter, M., Pfeifer, N., Mandlburger, G., Stötter, J.
(2009). Water surface mapping from airborne laser scanning using signal
intensity and elevation data. *Earth Surf. Process. Landforms* 34(12),
1635–1649. DOI 10.1002/esp.1853.** VERIFIED (abstract only, Crossref).
Automatic water/land classification from **near-infrared** topographic ALS:
water shows many laser-shot dropouts and low backscatter; intensities are
corrected, dropouts modelled, a seeded region growing finds water segments,
and an object-based step makes the final split. Demonstrated on **the Inn**
(a regulated reach) and a braided pro-glacial river. Relation: the classical
rule-based method, and on one of our two rivers, but for 1064 nm data where
water is nearly opaque; it does not address green returns from below the
surface.

**C2. Smeeckaert, J., Mallet, C., David, N., Chehata, N., Ferraz, A. (2013).
Large-scale classification of water areas using airborne topographic lidar
data. *Remote Sens. Environ.* 138, 134–148. DOI 10.1016/j.rse.2013.07.004.**
BIBLIOGRAPHIC ONLY — content UNVERIFIED.

**C3. Zhao, X., Wang, X., Zhao, J., Zhou, F. (2019). Water–land
classification using three-dimensional point cloud data of airborne LiDAR
bathymetry based on elevation threshold intervals. *J. Appl. Remote Sens.*
13(3), 034511. DOI 10.1117/1.JRS.13.034511.** VERIFIED (abstract only,
Crossref). RANSAC on the infrared channel's points gives a rough water/land
split; the mean and standard deviation of the water-surface points define
elevation threshold intervals; 98.26% on Optech CZMIL data. Relation: this is
the published form of our elevation baseline (and uses RANSAC for the surface,
as our geometry stage does), but it needs an infrared channel and assumes
elevation separates the classes.

**C4. Shaker, A., Yan, W. Y., LaRocque, P. E. (2019). Automatic land-water
classification using multispectral airborne LiDAR data for near-shore and
river environments. *ISPRS J. Photogramm. Remote Sens.* 152, 94–108. DOI
10.1016/j.isprsjprs.2019.04.005.** VERIFIED (abstract only, and truncated;
Crossref for the record, Semantic Scholar for the abstract). Proposes "two
automatic training data selection methods": a Gaussian mixture model on the
elevation/intensity histogram, and a scan-line intensity-elevation ratio;
the selected samples then train a classifier on multispectral (Optech Titan)
intensity features. Relation: **the closest published analogue to our
bootstrap-then-train design** — automatic training labels from elevation and
intensity, then a supervised model, for land/water. It uses three-wavelength
topographic LiDAR, not green waveforms; the truncated abstract did not show
its accuracy or how it treats land below the water level. Read the full paper
before the draft: it is the work a reviewer is most likely to hold against a
"label-free bootstrap is new" claim.

### 5b. Waveform-based and machine-learning classifiers

**C5. Liang, G., Zhao, X., Zhao, J., Zhou, F. (2021). Feature Selection and
Mislabeled Waveform Correction for Water–Land Discrimination Using Airborne
Infrared Laser. *Remote Sensing* 13(18), 3628. DOI 10.3390/rs13183628.**
VERIFIED (abstract only; Crossref, OpenAlex). Unsupervised: K-means on
infrared waveform features combined with DBSCAN on spot positions to correct
mislabelled waveforms; waveform amplitude is the best single feature; CZMIL
data. Relation: label-free water/land discrimination from waveform clustering
already exists, for the infrared channel.

**C6. Liang, G., Zhao, X., Zhao, J., Zhou, F. (2023). MVCNN: A Deep
Learning-Based Ocean–Land Waveform Classification Network for
Single-Wavelength LiDAR Bathymetry. *IEEE J. Sel. Top. Appl. Earth Obs.
Remote Sens.* 16, 656–674. DOI 10.1109/JSTARS.2022.3229062.** VERIFIED
(abstract only; Crossref, OpenAlex). A 1-D CNN per green channel (CZMIL deep
and shallow channels) with majority voting; overall accuracy 99.41%.
Supervised. Relation: a 1-D CNN on raw green waveforms for ocean/land already
exists; ours differs in needing no labels, in the masked-reconstruction
pretraining, and in the river setting.

**C7. Kim, H., Lee, J. (2026). Land–Water Discrimination Based on
Single-wavelength Waveform Features in Airborne Bathymetric LiDAR. *Sensors
and Materials* 38(6), 3421–3440. DOI 10.18494/SAM6196.** VERIFIED (full text)
— https://sensors.myu-group.co.jp/sm_pdf/SM4511.pdf. Green-only waveforms
from a Seahawk system, Gaussian decomposition, hand-crafted component
features, four tree models (decision tree, random forest, XGBoost, LightGBM).
Validation accuracy about 0.99; on two separate test datasets about 0.95,
with a threshold method dropping to about 0.90. Supervised with ground-truth
labels. Relation: **the nearest supervised counterpart** — same task, same
single-wavelength constraint, same classifier family as our XGBoost head.
Earlier work by the same group: Kim, H., Lee, J., Kim, J., Hur, H. (2024),
Machine Learning Based Water Labeling Using Waveform Features of Airborne
Bathymetric LiDAR, *J. Coastal Res.* SI 116, 225–229, DOI
10.2112/JCR-SI116-046.1 — VERIFIED (abstract only, Crossref; the abstract's
own citation line says 2023, Crossref's issue date is 2024-01-04).

**C8. Letard, M., Collin, A., Corpetti, T., Lague, D., Pastol, Y., Ekelund,
A. (2022). Classification of Land-Water Continuum Habitats Using Exclusively
Airborne Topobathymetric Lidar Green Waveforms and Infrared Intensity Point
Clouds. *Remote Sensing* 14(2), 341. DOI 10.3390/rs14020341.** VERIFIED
(abstract only, Crossref). Random forest on green-waveform features, infrared
intensity and elevation for 21 land and sea covers; 90.5% with all three
combined. Supervised.

**C9. Letard, M., Lague, D., Le Guennec, A., Lefèvre, S., Feldmann, B.,
Leroy, P., Girardeau-Montaut, D., Corpetti, T. (2024). 3DMASC: Accessible,
explainable 3D point clouds classification. Application to bi-spectral
topo-bathymetric lidar data. *ISPRS J. Photogramm. Remote Sens.* 207,
175–197. DOI 10.1016/j.isprsjprs.2023.11.022.** VERIFIED (abstract only;
Crossref for the record, arXiv:2401.09481 for the abstract) —
https://arxiv.org/abs/2401.09481. Multi-scale, multi-cloud features including
distance to ground or water surface; under 2,000 training samples per class;
91% on complex multi-class tasks and 98% on lower-level ones, coastal and
fluvial data. Supervised. Code is public (see Baselines).

**C10. Kogut, T., Weistock, M. (2019). Classifying airborne bathymetry data
using the Random Forest algorithm. *Remote Sens. Lett.* 10(9), 874–882. DOI
10.1080/2150704X.2019.1629710.** VERIFIED (abstract only; Crossref,
OpenAlex). Random forest on 16 waveform and geometric features: 100% water
surface, 99.9% seabed, 60% objects. Conference companion: Kogut, Weistock,
Bakuła (2019), *ISPRS Archives* XLII-2/W16, 143–148, DOI
10.5194/isprs-archives-XLII-2-W16-143-2019 — VERIFIED (abstract only,
Crossref). Supervised; classes are within water, not water versus land.

**C11. Lowell, K., Calder, B. (2021). Extracting Shallow-Water Bathymetry
from Lidar Point Clouds Using Pulse Attribute Data: Merging Density-Based and
Machine Learning Approaches. *Marine Geodesy* 44(4), 259–286. DOI
10.1080/01490419.2021.1925790.** VERIFIED (abstract only; Crossref,
OpenAlex). A density-based depth estimate, **unsupervised k-means to produce a
preliminary classification, then XGBoost on pulse-return metadata** for the
final Bathy/NotBathy call; agreement with an operational reference 0.84–0.999.
Relation: a second published "unsupervised preliminary labels, then gradient
boosting" pipeline in bathymetric LiDAR. The target is bathymetry versus
not-bathymetry, not water versus land, and no waveforms are used.

**C12. Paul, O., Ekhtari, N., Glennie, C. L. (2025). Automated depth
correction of bathymetric LiDAR point clouds using PointCNN semantic
segmentation. *Frontiers in Remote Sensing* 6, 1521446. DOI
10.3389/frsen.2025.1521446.** VERIFIED (full text, first 100,000 of 134,000
characters) — https://www.frontiersin.org/journals/remote-sensing/articles/10.3389/frsen.2025.1521446/full

River surface, riverbed, ground, other. Trained on the Swan River (RIEGL
VQ-840-G) and Eel River (Optech Aquarius), **tested on an unseen third river**
(Snake River, Optech Aquarius): river-surface IoU 0.89, riverbed IoU 0.70.
Labels were made manually (NCALM, TerraScan). No code repository is given;
the model was built with Esri's `arcgis.learn`. Relation: **direct
counter-evidence to a blanket "models do not transfer between rivers"
claim.** A point-cloud network on geometry transferred across rivers and
across two sensor types with usable accuracy. Our negative result is for
*waveform* features between two differently recorded surveys with no labels;
it must be worded as that and nothing wider.

**C13. Roshandel, S., Liu, W., Wang, C., Li, J. (2022). Semantic Segmentation
of Coastal Zone on Airborne Lidar Bathymetry Point Clouds. *IEEE Geosci.
Remote Sens. Lett.* 19, 1–5. DOI 10.1109/LGRS.2022.3161191.** VERIFIED
(abstract only; Crossref, OpenAlex). PointNet-family segmentation into water
surface and seabed with voxel sampling. Supervised.

**C14. Song, A., Lee, J. (2024). Seabed Segmentation of Airborne Bathymetric
Light Detection and Ranging Point Cloud Using Window-based Attention and
Orthogonal Regularized PointNet. *Sensors and Materials* 36(9), 3997. DOI
10.18494/SAM5331.** BIBLIOGRAPHIC ONLY — content UNVERIFIED (not opened).

**C15. Chen, Y., Wu, L., Qian, Y., Le, Y., Yang, Y., Zhang, D., Zhou, L.,
Guo, H., Wang, L. (2025). A novel strategy of full-waveform light detection
and ranging bathymetry based on spatial gram angle difference field
conversion and deep-learning network architecture. *Remote Sens. Environ.*
318, 114615. DOI 10.1016/j.rse.2025.114615.** BIBLIOGRAPHIC ONLY — content
UNVERIFIED. Listed because it shows what RSE accepts in this area (see Venue).

### 5c. What the search did not find

No paper was found that classifies water versus land from **green-wavelength
full waveforms without hand labels**, and none that pretrains a network on
bathymetric waveforms by masked reconstruction. Searches run (general web
search, 2026-11-16) combined "self-supervised", "weakly supervised",
"label-free", "pseudo-label", "unsupervised" with "bathymetric LiDAR",
"full-waveform", "water-land" and "green laser". This is an absence in a
search, not a proof of absence: Scopus, Web of Science and IEEE Xplore were
not queried, and Chinese-language journals (several ocean/land waveform
papers appear there) were not read.

---

## 6. Label-free and self-supervised learning; masked autoencoders

**L1. He, K., Chen, X., Xie, S., Li, Y., Dollár, P., Girshick, R. (2022).
Masked Autoencoders Are Scalable Vision Learners. *Proc. IEEE/CVF CVPR 2022*,
15979–15988. DOI 10.1109/CVPR52688.2022.01553.** VERIFIED (abstract only;
Crossref, OpenAlex). Mask a high proportion of image patches (e.g. 75%) and
reconstruct them with an asymmetric encoder–decoder. The origin of the
pretraining scheme our waveform network borrows.

**L2. Pang, Y., Wang, W., Tay, F. E. H., Liu, W., Tian, Y., Yuan, L. (2022).
Masked Autoencoders for Point Cloud Self-supervised Learning. *Computer
Vision – ECCV 2022*, LNCS, 604–621. DOI 10.1007/978-3-031-20086-1_35.**
VERIFIED (abstract only; Crossref for the record, arXiv:2203.06604 for the
abstract) — https://arxiv.org/abs/2203.06604. Point-MAE: masks point patches,
reconstructs with a standard Transformer. **Yu, X., Tang, L., Rao, Y., Huang,
T., Zhou, J., Lu, J. (2022). Point-BERT. *CVPR 2022*, 19291–19300. DOI
10.1109/CVPR52688.2022.01871** — BIBLIOGRAPHIC ONLY, content UNVERIFIED.

**L3. Zerveas, G., Jayaraman, S., Patel, D., Bhamidipaty, A., Eickhoff, C.
(2021). A Transformer-based Framework for Multivariate Time Series
Representation Learning. *Proc. 27th ACM SIGKDD*, 2114–2124. DOI
10.1145/3447548.3467401.** VERIFIED (abstract only; Crossref, OpenAlex).
Unsupervised pretraining for time series that helps downstream classification
"even without leveraging additional unlabeled data, i.e., by reusing the
existing data samples" — the same regime as ours (pretrain and fine-tune on
the one survey). The citation for masked pretraining on 1-D signals.
**Huang, P.-Y. et al. (2022). Masked Autoencoders that Listen. *NeurIPS 35*,
28708–28720. DOI 10.52202/068431-2081** — BIBLIOGRAPHIC ONLY, content
UNVERIFIED.

**L4. Ikeda, K., Hara, R., Nagata, R., Sako, O., Ding, Z., Kado, T., Fujioka,
I., Beppu, T., Isogawa, M., Yoshioka, K. (2026). Ghost-FWL: A Large-Scale
Full-Waveform LiDAR Dataset for Ghost Detection and Removal.
arXiv:2603.28224; the arXiv page states "accepted to CVPR 2026 (Main
Conference)".** VERIFIED (arXiv abstract page) —
https://arxiv.org/abs/2603.28224. Introduces FWL-MAE, "a masked autoencoder
for self-supervised representation learning" on full-waveform LiDAR, for
mobile (automotive) scanners. Code: https://github.com/Keio-CSG/Ghost-FWL.
The author list on the arXiv page had a formatting error between two names;
check it, and the final proceedings pages, before citing. Relation: **a
masked autoencoder on full-waveform LiDAR already exists.** Our paper cannot
claim the idea; it can claim the application to bathymetric waveforms and the
absence of labels downstream (FWL-MAE fine-tunes on 7.5 billion peak
annotations).

**L5. Gao, Y., Xia, S., Wang, P., Xi, X., Nie, S., Wang, C. (2026). LiDAR
remote sensing meets weak supervision: Concepts, methods, and perspectives.
*ISPRS J. Photogramm. Remote Sens.* 235, 72–104. DOI
10.1016/j.isprsjprs.2026.03.004.** VERIFIED (abstract only; Crossref for the
record, arXiv:2503.18384 for the abstract) — https://arxiv.org/abs/2503.18384.
Review organised around incomplete, inexact, inaccurate and cross-domain
supervision, covering pseudo-labelling, self-training and label refinement.
Our pipeline is "inaccurate supervision" in its terms (rule-generated noisy
labels plus pseudo-label refinement). The right umbrella citation, and proof
that ISPRS J. publishes on this theme.

**L6. Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., Ré, C.
(2017). Snorkel: Rapid Training Data Creation with Weak Supervision. *Proc.
VLDB Endowment* 11(3), 269–282. DOI 10.14778/3157794.3157797.** VERIFIED
(abstract only, Crossref). Users write labelling functions expressing
heuristics instead of hand-labelling; a model is trained on their denoised
output. The general-ML name for what our bootstrap does.

**L7. Xu, X., Lee, G. H. (2020). Weakly Supervised Semantic Point Cloud
Segmentation: Towards 10× Fewer Labels. *CVPR 2020*, 13703–13712. DOI
10.1109/CVPR42600.2020.01372.** VERIFIED (abstract only; Crossref, OpenAlex).
Point-cloud segmentation with a small labelled fraction. Background.

**Pseudo-labelling origin (Lee, D.-H., 2013, ICML workshop).** UNVERIFIED —
no DOI and not opened. Cite L5 for pseudo-labelling instead, or verify
separately.

**Method ingredients — record confirmed, cited for the method not a claim.**
Otsu, N. (1979), A Threshold Selection Method from Gray-Level Histograms,
*IEEE Trans. Syst. Man Cybern.* 9(1), 62–66, DOI 10.1109/TSMC.1979.4310076.
Fischler, M. A., Bolles, R. C. (1981), Random sample consensus, *Commun. ACM*
24(6), 381–395, DOI 10.1145/358669.358692 (abstract read, Crossref). Chen, T.,
Guestrin, C. (2016), XGBoost: A Scalable Tree Boosting System, *Proc. 22nd ACM
SIGKDD*, 785–794, DOI 10.1145/2939672.2939785. Lin, T.-Y., Goyal, P.,
Girshick, R., He, K., Dollár, P. (2017), Focal Loss for Dense Object
Detection, *ICCV 2017*, 2999–3007, DOI 10.1109/ICCV.2017.324. All four:
bibliographic data VERIFIED via Crossref.

---

## 7. Domain shift, negative transfer, spatial validation, radiometric normalisation

**D1. Tuia, D., Persello, C., Bruzzone, L. (2016). Domain Adaptation for the
Classification of Remote Sensing Data: An Overview of Recent Advances. *IEEE
Geosci. Remote Sens. Mag.* 4(2), 41–57. DOI 10.1109/MGRS.2016.2548504.**
VERIFIED (abstract only; Crossref, OpenAlex). When training samples come from
a different image or region than the one mapped, spectral shifts "are likely
to make the model fail"; causes named are acquisition conditions and changes
in the observed objects. The standard remote-sensing citation for what our
transfer study observes.

**D2. Pan, S. J., Yang, Q. (2010). A Survey on Transfer Learning. *IEEE
Trans. Knowl. Data Eng.* 22(10), 1345–1359. DOI 10.1109/TKDE.2009.191.**
VERIFIED (abstract only; Crossref, OpenAlex). **D3. Wang, Z., Dai, Z.,
Póczos, B., Carbonell, J. (2019). Characterizing and Avoiding Negative
Transfer. *CVPR 2019*, 11285–11294. DOI 10.1109/CVPR.2019.01155.** VERIFIED
(abstract only; Crossref, OpenAlex) — gives a formal definition of negative
transfer. **D4. Zhang, W., Deng, L., Zhang, L., Wu, D. (2023). A Survey on
Negative Transfer. *IEEE/CAA J. Autom. Sinica* 10(2), 305–329. DOI
10.1109/JAS.2022.106004.** VERIFIED (abstract only; Crossref, OpenAlex).

A wording caution from D3 and D4: negative transfer means that using source
data makes target performance *worse than not using it*. Our measurement is
that a source-fitted model scores near chance on the target. That is failed
transfer under domain shift. It is negative transfer only where we show the
source-fitted model does worse than a target-only fit — which we do, since the
per-site fit is the comparison. State the comparison explicitly.

**D5. Roberts, D. R. et al. (14 authors; last author Dormann, C. F.) (2017).
Cross-validation strategies for data with temporal, spatial, hierarchical, or
phylogenetic structure. *Ecography* 40(8), 913–929. DOI 10.1111/ecog.02881.**
VERIFIED (abstract only, Crossref). Random cross-validation on structured
data seriously underestimates predictive error; block cross-validation is the
remedy. The citation for our y-percentile folds and 10 m block bootstrap.
**D6. Ploton, P. et al. (2020). Spatial validation reveals poor predictive
performance of large-scale ecological mapping models. *Nature Commun.* 11,
4540. DOI 10.1038/s41467-020-18321-y.** VERIFIED (abstract only, Crossref).
**D7. Meyer, H., Pebesma, E. (2021). Predicting into unknown space?
Estimating the area of applicability of spatial prediction models. *Methods
Ecol. Evol.* 12(9), 1620–1633. DOI 10.1111/2041-210X.13650.** VERIFIED
(abstract only, Crossref).

**D8. Kashani, A. G., Olsen, M. J., Parrish, C. E., Wilson, N. (2015). A
Review of LIDAR Radiometric Processing: From Ad Hoc Intensity Correction to
Rigorous Radiometric Calibration. *Sensors* 15(11), 28099–28128. DOI
10.3390/s151128099.** VERIFIED (abstract only, Crossref). Intensity
"normalization", "correction" and "calibration" lack standardisation. Supports
the statement that a dB reflectance scale is survey-specific unless
rigorously calibrated; M5 says the same of its reflectance threshold
("mission independence can be achieved by performing radiometric calibration
using external reference targets"). **Höfle, B., Pfeifer, N. (2007),
Correction of laser scanning intensity data: Data and model-driven
approaches, *ISPRS J.* 62(6), 415–433, DOI 10.1016/j.isprsjprs.2007.05.008**
and **Wagner, W. (2010), Radiometric calibration of small-footprint
full-waveform airborne laser scanner measurements: Basic physical concepts,
*ISPRS J.* 65(6), 505–513, DOI 10.1016/j.isprsjprs.2010.06.007** — both
BIBLIOGRAPHIC ONLY, content UNVERIFIED.

No paper was found on site-relative (percentile or rank) normalisation of
LiDAR waveform features specifically. Our result that it does not help should
be presented as our own measurement without a literature claim either way.

---

## 8. ASPRS LAS classification codes

**A1. ASPRS (2025). LAS Specification 1.4 – R16. Version approved November
2011; revision date 27 August 2025.** VERIFIED (full text) —
https://github.com/ASPRSorg/LAS/releases/download/1.4.R16/LAS_1_4_r16.pdf
Table 17, "ASPRS Standard Point Classes (Point Data Record Formats 6-10)",
defines **class 9 = Water**, 23–63 reserved, 64–255 user definable. R13 (July
2013) added the Domain Profile section. LAS 1.5 R00 (approved August 2025,
https://lasformat.org) now exists; the reference files are LAS 1.4 point
format 6, so cite 1.4.

**A2. ASPRS (2013). LAS Domain Profile Description: Topo-Bathy Lidar. July
17, 2013.** VERIFIED (full text, Internet Archive copy of the ASPRS file; the
asprs.org URL now returns 404) —
http://web.archive.org/web/20240528180406/https://www.asprs.org/wp-content/uploads/2010/12/LAS_Domain_Profile_Description_Topo-Bathy_Lidar.pdf
Defines, for point formats 6–10: **40** bathymetric point (seafloor or
riverbed); **41** water surface ("distinct from Point Class 9, which is used
in topographic-only lidar and only designates 'water,' not 'water surface'");
**42** derived water surface; **43** submerged object, not otherwise
specified; **44** IHO S-57 object; **45** no-bottom-found-at. A revision
(v2) has been under discussion since 2021 and is not published
(https://github.com/ASPRSorg/LAS/issues/117, read).

Result: 40 and 41 in the reference follow the profile; 9 in the topographic
file follows LAS 1.4; **43 does not** — the dataset uses it for water-column
outliers, the profile for submerged objects. Our notes and §6 of
`paper_context.md` say "43 submerged"; the paper must say "43, used by the
dataset for water-column returns".

---

## Venue

What could and could not be read: IEEE GRSS and ISPRS pages opened normally.
Elsevier's guide-for-authors pages and MDPI's APC and statistics pages
returned HTTP 403, so for those the scope came from Elsevier's journal
catalogue page and the cost from DOAJ (MDPI) or was not confirmed (Elsevier).
**No Elsevier APC below is publisher-confirmed; check both in a browser.**

| Venue | Scope fit | Length | Open-access cost | Review time (publisher-stated) | Realistic? |
|---|---|---|---|---|---|
| *ISPRS J. Photogramm. Remote Sens.* (Elsevier, hybrid; IF 12.9) | Central: laser scanning, point-cloud processing, machine learning for EO are named topics [1] | No limit found on the page read; Perspective papers ≤ 4,000 words | UNVERIFIED. Third-party pages quoting the guide give USD 3,310; subscription route is free | None found | Scope yes, bar no — see below |
| *Remote Sensing of Environment* (Elsevier, hybrid; IF 12.3) | Partial: "biophysical and quantitative approaches at local to global scales" [2]; a per-survey classifier on two reaches is small for it | Not found | UNVERIFIED. Third-party figures disagree (USD 4,190–4,450) | None found | No |
| *IEEE Trans. Geosci. Remote Sens.* (hybrid; IF 9.4) | Requires "novel methodological advancement"; experimental data must be complete [3] | No maximum; overlength charge USD 230 per page beyond 10 printed pages for papers submitted after 2026-01-01 (USD 200 for GRSS members) [3] | USD 2,800 for 2026 submissions, optional [3][4] | None stated; single-blind, at least two reviewers [3] | Possible, a stretch |
| *Remote Sensing* (MDPI, gold OA) | Good; M3, M5, M10, C5, C8, W9 all appeared here | No limit found | CHF 2,700 (DOAJ record, updated 2026-09-17, pointing to MDPI's APC page) [5] | DOAJ lists 6 weeks submission to publication [5]; MDPI's own statistics page not readable | Yes |
| *ISPRS Annals* / *Archives* (Copernicus, OA) | Good; M4, M6, M11, W5 appeared here | Full paper about 6–8 pages [7] | No APC; costs are covered through the associated conference [6] | Tied to event deadlines; DOAJ lists 16 weeks [5] | Yes, for a short version |

Sources read: [1] https://shop.elsevier.com/journals/isprs-journal-of-photogrammetry-and-remote-sensing/0924-2716 ·
[2] https://shop.elsevier.com/journals/remote-sensing-of-environment/0034-4257 ·
[3] https://www.grss-ieee.org/publications/author-resources/tgrs-information-for-authors/ ·
[4] https://www.grss-ieee.org/publications/transactions-on-geoscience-remote-sensing/ ·
[5] DOAJ journal records via https://doaj.org/api/search/journals/issn:2072-4292, `issn:2194-9042`, `issn:1682-1750` ·
[6] https://isprs.org/publications/annals.aspx ·
[7] https://isprs.org/documents/orangebook/app5.aspx

Notes on the Annals and Archives: papers are accepted only through ISPRS
events. Full papers get double-blind review and go to the Annals; abstract
submissions are evaluated and their full papers go to the Archives without
further review [6][7]. The 2026 Congress has passed (M11 is in its Annals
volume, published July 2026). Which 2027 events are open, and their
deadlines, was not checked.

**Recommendation: MDPI *Remote Sensing* for the full paper.** Reasons, in
order of weight:

1. *The evidence fits it and does not fit the top three.* Two reaches of
   about 230,000 points each, one sensor, a reference on one site and the
   author's own labels on the other, and a headline gain over an elevation
   rule of +0.034 [0.007, 0.070] on one site and none shown on the other.
   ISPRS J. and RSE publish at impact factor above 12; the comparable recent
   papers found here bring a public plugin and two labelled datasets (C9) or a
   three-river train/test design (C12, and that went to a Frontiers journal).
   The honest framing in §7 and §13–15 of `paper_context.md` is a strength
   for a careful reader and a liability at a venue selecting for effect size.
2. *The audience is there.* The Pielach group's own river and sensor papers
   (M3, M5, M10) and the closest unsupervised water/land paper (C5) are in
   this journal.
3. *No length limit*, which the two-site audit trail, the failure-mode
   analysis and the supplementary transfer study need.
4. *Cost is known*: CHF 2,700, against an unconfirmed USD 3,310 or more for
   Elsevier open access. If the author's institution has an Elsevier or IEEE
   agreement that removes the charge, that changes point 4 only.

If the charge is a constraint, or a faster first outing is wanted, a 6–8 page
ISPRS Annals paper on the bootstrap and the two-site result alone is the
alternative; it costs a conference registration instead of an APC and is the
venue where the Pielach group publishes method notes. TGRS is the option if
the paper is rewritten around the method (sheet bootstrap plus masked
pretraining) with at least one external baseline added; without a baseline it
is likely to be returned for lack of comparison.

Not researched, and worth ten minutes before deciding: *PFG – Journal of
Photogrammetry, Remote Sensing and Geoinformation Science* (Springer;
published W3) and the *ISPRS Open Journal of Photogrammetry and Remote
Sensing* (Elsevier gold OA; a third-party page gave an APC of USD 1,800,
unconfirmed).

---

## Positioning

Relative to the closest work, three things are new together. First, the
water/land decision for green-wavelength returns is made with no hand labels
and no second wavelength: the published rule methods need an operator-drawn
water level (M5) or an infrared channel (C1, C3, C5), and the published
waveform classifiers need annotated training data (C6, C7, C8). Second, the
training labels come from a per-cell dense-layer "sheet" plus surface-layer
reflectance rather than from elevation, which is what lets the method call
land below the water level correctly where an elevation rule cannot. Third,
the evaluation states where it does not beat the elevation rule and reports a
pre-registered, blind-labelled test on the second site. The individual
ingredients are not new and must not be presented as such: automatic training
labels from elevation and intensity followed by a supervised land/water
classifier (C4), unsupervised preliminary labels followed by XGBoost (C11),
1-D CNNs on green waveforms (C6), and a masked autoencoder on full-waveform
LiDAR (L4) are all published.

**Most likely reviewer objection.** "You compare only against your own
elevation rule. Shaker et al. (C4) already select land/water training data
automatically, Kim and Lee (C7) and Liang et al. (C6) already classify green
waveforms, and Paul et al. (C12) transfer a river model to an unseen river —
so what does the deep waveform model add, and is the transfer failure a
property of the data or of your features?" The paper's own ablation makes
this sharper: the bootstrap alone reaches F1 0.755 on Pielach and 97.6%
balanced accuracy on the Inn development regions, and the full pipeline is not
shown to beat elevation on Pielach. The
answer needs (a) at least one external label-free baseline run on both sites,
(b) the bootstrap-only row in the main results table, so the contribution of
the waveform model is visible rather than implied, and (c) the transfer claim
restricted to waveform features across two differently recorded surveys, with
C12 cited as the contrasting geometric result.

A second objection follows from S3: if the two surveys differ in waveform
recording mode, the cross-site study partly measures a sensor setting. The
existing control (re-exporting both through one echo-window function,
`context/cross_site_transfer.md`) addresses this and should be in the main
text, with M6 cited for the two recording modes.

---

## Baseline candidates

| # | Baseline | Labels needed | Code | Description sufficient to implement? |
|---|---|---|---|---|
| B1 | **Published water-surface model rule** (M5 §3.3): water = at or below the surface model. On Pielach use the dataset's own 0.5 m grid `Pielach_20241024_WSM.tif` (M2, folder 05) | None | None needed | Yes. One raster lookup. Pielach only; Inn has no published surface |
| B2 | **GMM auto-labels on the elevation/reflectance histogram, then a classifier** (C4, first method) | None | None found | Partly. Only the truncated abstract was read; the full paper (paywalled) is needed for the feature set. The GMM step can be implemented from the abstract |
| B3 | **K-means on waveform amplitude plus DBSCAN on positions** (C5) | None | None found | Likely yes; the paper is open access at mdpi.com (not machine-readable here). Written for the infrared channel — would be run on green waveforms, and that change must be stated |
| B4 | **Elevation threshold intervals from a RANSAC water plane** (C3) | None | None found | Abstract gives the three steps; needs an infrared channel in its original form. On our data it reduces to roughly the elevation rule we already report |
| B5 | **3DMASC** (C9): multi-scale features plus random forest | Yes, under 2,000 points per class | Public: https://github.com/dgirardeau/q3DMASC (CloudCompare plugin, no licence file seen); command line `-3dmasc_classify`; Python helpers at https://github.com/p-leroy/lidar_platform; documentation https://lidar.univ-rennes.fr/en/3dmasc | Yes. Supervised, so it is an upper-bound comparison, or can be trained on our bootstrap labels to isolate the value of the waveform model |
| B6 | **Tree models on Gaussian-decomposition waveform features** (C7) | Yes | None found | Yes, the paper lists features and settings. Supervised upper bound; very close to our XGBoost head |
| B7 | **PointCNN river segmentation** (C12) | Yes, manual | None released; built on Esri `arcgis.learn` (licensed) | Not practical |
| — | Region growing on NIR intensity and dropouts (C1) | None | None found | Not applicable to green-only data |

**Recommended set.** B1 on Pielach, because it is the reference group's own
published rule and uses their own surface, so it is the strongest and fairest
form of the elevation baseline there. B2 on both sites, because C4 is the
nearest prior design and a GMM on elevation and reflectance is the obvious
"simple label-free" alternative to the sheet bootstrap. B3 on both sites as
the published unsupervised waveform method. All three are label-free, so the
comparison is like for like, and each is a day's work or less. B5, trained on
the hand-drawn Inn regions, is worth adding as a supervised ceiling if space
allows; it is the only candidate with public code.

Caution on B1: `Pielach_20241024_WSM.tif` is part of the same dataset as the
reference classes, and M1 says the surface model was used for refraction
correction of that cloud; the reference classification may therefore have
been derived with its help, which would favour B1. This is not documented
either way (M2). Report B1 with that caveat.

---

## Anchor status (for `paper_context.md` §6 and §9)

| §6 anchor | Status | What remains |
|---|---|---|
| Mandlburger and co-workers | **Verified** (M1, M2, M5, M6 full text; M4, M7–M10 abstract) | M3 (2020 sensor paper): record only — read before citing any content |
| VQ-840-GL, OWP/SVB | **Verified** (S1, W4 full text; S2, S2b, W3 abstract). SVB export behaviour: **not publicly documented** — see S3; the claim must be reworded | Nothing to fetch; a wording decision |
| Full-waveform decomposition | **Partly verified** (W1, W3–W7, W9) | W2, W2b, W2c, W2d, W8: record only (Elsevier) |
| Water surface, bottom, refraction | **Verified** for the core (M4, M5, M7, W4) | R1 record only; R3 (Guenther 2000, Philpot 2019) unverified |
| Label-free / self-supervised, MAE | **Verified** for the core (L1–L7, abstract level) | Point-BERT, Audio-MAE record only; Lee 2013 unverified; L4 author list and proceedings pages to check |
| Domain shift, negative transfer | **Verified** (D1–D8, abstract level) | Höfle & Pfeifer 2007, Wagner 2010 record only |
| ASPRS LAS classes | **Verified** (A1, A2 full text). Class 43 in the reference does not follow the profile | Fix "43 submerged" wording |
| Closest prior art (task 2) | C1, C3–C13 verified at abstract or full-text level | C2, C14, C15 record only; **C4 must be read in full** |

The §9 citation checkbox stays unticked: fourteen entries are confirmed as
records only, three are unverified, and C4 — the paper most likely to be held
against the novelty claim — was read only as a truncated abstract.
