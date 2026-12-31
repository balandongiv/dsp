"""Entries researched and read by the manager: openings and items 6.4 to 6.7 (quotes tested against lead/*.txt)."""
import json, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).parent
R = []
def add(id, item, lead, role, who, source, year, typ, url, claim, quote, note, checked="yes"):
    R.append(dict(id=id, claim=claim, role=role, who=who, source=source, year=year, type=typ, url=url, quote=quote, slide_idea=item, checked=checked, check_note=note, _lead=lead))
O = "OPENING: see claim"
add("E1", O, "fin2", "for", "ENTSO-E Expert Panel", "Grid Incident in Spain and Portugal on 28 April 2025, Final Report", 2026, "investigation report",
 "https://eepublicdownloads.blob.core.windows.net/public-cdn-container/clean-documents/Publications/2025/iberian-blackout/Final%20Report%20on%20the%20Grid%20Incident%20in%20Spain%20and%20Portugal%20on%2028%20April%202025.pdf",
 "In the half hour before the blackout of 28 April 2025 in Spain and Portugal the grid oscillated twice. The investigators used a sliding FFT on grid measurements: the first oscillation stood out at 0.63 Hz, the second (12:19 to 12:22) at 0.2 Hz. The panel names many interacting factors for the blackout, oscillations among them.",
 "The FFT results clearly indicate that this mode has a predominant oscillation frequency of 0.63 Hz",
 "Final report: summary, pages 11, 71 and 76 to 78 read. The FFT was part of the investigation afterwards. Never say that the oscillation alone caused the blackout, or that an FFT would have prevented it.")
add("E3", O, "eleaf", "limit", "Schlueter and Gutenbrunner", "EfficientLEAF: A Faster LEarnable Audio Frontend of Questionable Use", 2022, "paper", "https://arxiv.org/pdf/2207.05508",
 "On six audio tasks (speech, music, environment), a learned audio front end had no clear accuracy advantage over a fixed mel spectrogram.",
 "none of the frontends has a clear advantage over the others in terms of resulting accuracy",
 "Introduction read. An earlier paper (LEAF, 2021) reported a gain for the learned front end: 76.9 against 73.9 % on average over eight tasks. Say that the results differ. The fixed input is a spectrogram, so it uses Fourier steps.")
add("E4", O, "gwnsr", "for", "UK Air Accidents Investigation Branch (AAIB)", "Sikorsky S-92A, G-WNSR, 28 December 2016: safety recommendation document", 2026, "investigation report",
 "https://assets.publishing.service.gov.uk/media/69aef580c78869bf8eb8a588/G-WNSR_Safety_Recommendation_Document.pdf",
 "On 27 December 2016 a helicopter's vibration monitoring system recorded exceedances related to a tail rotor bearing. They were not identified in the check that night. The next day yaw control was lost while landing on an offshore platform. There were no injuries.",
 "recorded vibration data which contained a series of exceedances related to the tail rotor pitch change shaft",
 "First pages read. The text does not say how the monitoring system calculates its values, so do not show a spectrum as recorded and do not say that an FFT would have prevented it. The report blames the presentation in the tool, not the calculation.", "partly")
add("E5", O, "mill", "limit", "Belykh and colleagues", "Emergence of the London Millennium Bridge instability without synchronisation", 2021, "paper", "https://www.nature.com/articles/s41467-021-27568-y",
 "The sideways instability of the London Millennium Bridge on its opening day in 2000 is often explained by walkers in step at a natural frequency. The authors' models show that unsynchronised walkers can start it too; additional dampers cured the problem.",
 "retrofitting additional dampers successfully cures the problem",
 "Introduction, tables and discussion read in part. The new explanation comes from models. Use as a warning: one matching frequency is not proof of the cause.", "partly")
add("E10", O, "esoapp", "for", "Orsted, in National Grid ESO technical report, Appendix D", "Technical Report on the events of 9 August 2019: Appendices", 2019, "investigation report",
 "https://www.ofgem.gov.uk/sites/default/files/docs/eso_technical_report_-_appendices_-_final.pdf",
 "On 9 August 2019 in Great Britain, the wind farm Hornsea One fell from 799 MW to 62 MW after a disturbance on the grid. Its operator found an insufficiently damped electrical resonance below the grid frequency. The control software was updated.",
 "an insufficiently damped electrical resonance in the sub-synchronous frequency range",
 "Appendix D read in part. The operator's own report. It gives no value of the resonance frequency in the parts read; do not invent one. The outage had further causes (a power station also tripped).")
# 6.4
add("E31", "6.4.1: see claim", "bat", "for", "Bat Conservation Trust (UK)", "Guidelines for passive acoustic surveys of bats in woodland", "undated", "official page",
 "https://www.bats.org.uk/our-work/science-research/passive-acoustic-surveys/guidelines-for-passive-acoustic-surveys-of-bats-in-woodland",
 "The UK guideline for recording bats in woodland sets the recorder to 384 kHz.", "Sample rate: 384 kHz",
 "Settings read. The page does not give the reason; that 384 kHz shows frequencies up to 192 kHz, and an audio recorder at 48 kHz only up to 24 kHz, is our own calculation (half the rate, Part 2).")
add("E32", "6.4.2: see claim", "bearin", "for", "Authors of the paper PMC9371231", "Bearing Fault Diagnosis Using Lightweight and Robust One-Dimensional Convolution Neural Network in the Frequency Domain", 2022, "paper", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9371231",
 "In a laboratory bearing study, a network that reads the spectrum became more accurate when more samples were used: 1024, 2048 and 4096 points were compared, with added noise.",
 "accuracy of the developed 1D-CNN model was enhanced when the number of sampling points from the test samples",
 "Section 5.1 read. No percentages for the three lengths in the text (only in a figure), so give none. At a fixed sampling frequency more samples also mean a longer record.")
add("E33", "6.4.3: see claim", "hrvA", "for", "Bourdillon and colleagues", "Minimal Window Duration for Accurate HRV Recording in Athletes", 2017, "paper", "https://pmc.ncbi.nlm.nih.gov/articles/PMC5554345/",
 "In heart-rate records of athletes, a time-domain value (RMSSD) stayed reliable when the record was cut from 4 to 2 minutes, but the power in the low-frequency band and the total power needed the full 4 minutes.",
 "whereas the 4-min window was necessary for LF and total power", "Abstract, methods and discussion passages read. LF is the slow band, 0.04 to 0.15 Hz: one cycle takes about 7 to 25 s (our calculation).")
add("E34", "6.4.4: see claim", "beck", "for", "Beck and colleagues", "Fast core rotation in red-giant stars revealed by gravity-dominated mixed modes (Nature 2012)", 2012, "paper", "https://arxiv.org/pdf/1112.2825",
 "In light curves of red giant stars from the Kepler telescope, single spectral lines were found to be split into close groups. From the splitting, with models, the authors conclude that the core rotates at least ten times faster than the surface.",
 "the core must rotate at least ten times faster than the surface", "Abstract and main text read. Observation: the splitting. Conclusion with stellar models: the factor ten. That a short record would merge the lines is our link; do not give a record length.")
add("E35", "6.4.5: see claim", "gwosc", "for", "LIGO Scientific Collaboration and Virgo Collaboration", "A guide to LIGO-Virgo detector noise and extraction of transient gravitational-wave signals", 2020, "paper", "https://arxiv.org/pdf/1908.11170",
 "The guide to the open gravitational-wave data says that a window must be applied before the FFT; without it, spectral leakage appears.", "Failing to window the data will lead to spectral leakage and spurious correlations in the phase between bins",
 "Passage on the FFT and Figure 3 text read. Documented practice; the raw data are dominated by low-frequency noise. Do not claim that a detection was lost.")
add("E36", "6.4.6: see claim", "zf2", "limit", "Tong and colleagues, Columbia University", "Virtual Scanner Games: expanding access to Magnetic Resonance (MR) education through interactive web tutorials", 2023, "paper", "https://arxiv.org/pdf/2304.05582",
 "Teaching material for MRI shows a 32 × 32 image that is zero-filled to 1024 × 1024: the pixels become smooth, but the lost details do not come back.", "true resolution is not improved because the new image contains no more information than the old",
 "Tutorial text in the appendix read. An example for teaching, in two dimensions (image); the same step as zero-padding a record.")
add("E37", "6.4.7: see claim", "einst", "for", "Knispel and colleagues", "Pulsar Discovery by Global Volunteer Computing (Science 2010)", 2010, "paper", "https://arxiv.org/pdf/1008.2172",
 "In radio data recorded at Arecibo in February 2007, volunteers' computers found a pulsar with 40.8 rotations per second on 11 July 2010. The search uses Fourier algorithms that add up to 16 harmonics and measures how unlikely a peak is in noise.",
 "On 11 July, the 24-ms PSR J2007+2722 was discovered with a significance of S = 169.7",
 "Full paper read in the arXiv version. The year 2010 is the year of the paper. Do not draw a measured spectrum; a noisy trace is a schematic.")
# 6.5
add("E38", "6.5.1: see claim", "syrab", "limit", "Bronskill and colleagues", "Syrinx-like artifacts on MR images of the spinal cord (Radiology 166:485)", 1988, "paper abstract", "https://pubmed.ncbi.nlm.nih.gov/3336725/",
 "MR images of the spinal cord often show a central stripe that looks like a disease (a syrinx). It is an artefact of cutting off the recorded data; it was reproduced by calculation and with a test object.",
 "This syrinx-like manifestation of a truncation artifact occurs in objects having a width of only a few pixels",
 "Abstract only. In the paper the measured spatial frequencies are cut off. That this is the same as a rectangular window on a time record is our link.", "partly")
add("E39", "6.5.2: see claim", "sanct", "for", "NOAA and US Navy", "SanctSound: sound pressure spectral density, Gray's Reef (site GR03)", "undated", "official page", "https://coastwatch.pfeg.noaa.gov/erddap/griddap/noaaSanctSound_GR03_03_PSD_1h.html",
 "NOAA and the US Navy calculate the sound spectra of a US marine sanctuary with a Hann window of 48,000 samples and a resolution of 1 Hz.", "Hann window length = 48,000",
 "Processing history of the data set read. Documented practice for this data set; the page does not say why Hann was chosen.")
add("E40", "6.5.3: see claim", "etsi", "for", "ETSI", "ES 201 108 V1.1.3: distributed speech recognition, front-end feature extraction", 2003, "standard", "https://www.etsi.org/deliver/etsi_ES/201100_201199/201108/01.01.03_60/es_201108v010103p.pdf",
 "The European standard for speech recognition front ends multiplies every short frame of speech (25 ms at 8 and 16 kHz) by a Hamming window, 0.54 minus 0.46 times a cosine.", "A Hamming window of length N is applied to the output of the pre-emphasis block",
 "Sections 4.2.4 and 4.2.7 read. A standard of 2003; do not call it the present state of speech recognition.")
add("E41", "6.5.4: see claim", "harris", "for", "Fredric J. Harris", "On the use of windows for harmonic analysis with the discrete Fourier transform (Proc. IEEE 66)", 1978, "paper", "https://web.mit.edu/xiphmont/Public/windows.pdf",
 "Harris put a tone of amplitude 0.01 at bin 16 beside a tone of amplitude 1 at bin 10.5. With the rectangular window the side lobes of the strong tone hid the weak one completely; other windows made it visible.",
 "the sidelobe structure of the larger signal has completely swamped the main lobe of the smaller signal",
 "Page 76 read as an image, because the text layer of the scan is poor. A calculated example, not a measurement.")
add("E42", "6.5.5: see claim", "heinzel", "for", "Heinzel, Ruediger and Schilling, Max Planck Institute for Gravitational Physics", "Spectrum and spectral density estimation by the DFT, including a comprehensive list of window functions", 2002, "other", "https://holometer.fnal.gov/GH_FFT.pdf",
 "A report from a gravitational-wave laboratory: every window is a compromise between the width of the peak, the accuracy of its height and the leakage. The Hann peak is 1.44 bins wide (at −3 dB).",
 "They usually involve some compromise between the width of the resulting peak in the frequency domain",
 "Section 8 read. A technical report, not a peer-reviewed paper. The rectangular window's 0.89 bins come from our own calculation, not from the passage read.")
# 6.6
add("E43", "6.6.1: see claim", "kouk", "for", "Koukoura and colleagues", "Wind turbine gearbox planet bearing failure prediction using vibration data", 2018, "paper", "https://strathprints.strath.ac.uk/66053/1/Koukoura_etal_JoP_2018_Wind_turbine_gearbox_planet_bearing_failure_prediction_using_vibration_data.pdf",
 "On an offshore type wind turbine gearbox whose bearing later failed, the RMS of the vibration showed no change before the failure. The envelope spectrum showed peaks at the bearing's frequencies a few months before.",
 "RMS does not reveal any noticeable change in condition",
 "Results section and Figures 3 to 5 read. The peaks appear only after the frequency band is chosen well (Figure 5); with a fixed band there was no clear difference (Figure 4). An envelope spectrum is the spectrum of the outline of the vibration, not of the raw signal. The classifier made errors: do not promise detection.")
add("E44", "6.6.2: see claim", "abbot", "for", "Abbot and colleagues", "North Atlantic right whale localization and source level estimation using two coherently beamformed linear arrays", 2025, "paper", "https://tethys.pnnl.gov/sites/default/files/publications/Abbot_etal_2025.pdf",
 "Off southern New England in March and April 2022, buoys searched the spectrogram for the upcall of right whales, about 80 to 250 Hz and one second long. On one day whales were detected and located repeatedly over two hours.",
 "one or more North Atlantic right whales were detected and localized repeatedly over a two-hour period", "Abstract, call description and system section read. Demonstration in an offshore wind construction area. No detection rate given here; do not claim that ship strikes were avoided.")
add("E45", "6.6.3: see claim", "mcsa2", "for", "Oak Ridge National Laboratory (US patent 4,965,513)", "Motor current signature analysis method for diagnosing motor operated devices", 1990, "other", "https://patents.google.com/patent/US4965513",
 "In the spectrum of the motor current of a motor-operated valve (4 poles, 60 Hz supply), engineers read the actual motor speed as a peak at 29.3 Hz and the slip frequency as a peak at 2.8 Hz, without a sensor on the valve.",
 "the actual motor speed is represented by the peak B at 29.3 Hz", "Description read. A patent: the inventors' own example. 29.3 Hz is 1758 rpm (our calculation).")
add("E46", "6.6.4: see claim", "srms", "for", "Singer and Seering, MIT, for NASA", "Preshaping Command Inputs to Reduce Telerobotic System Oscillations", 1990, "paper", "https://ntrs.nasa.gov/api/citations/19900020564/downloads/19900020564.pdf",
 "In a computer model of the unloaded space shuttle arm, commands shaped to the arm's own frequencies reduced the vibration that remains after a move by a factor of 25.", "a factor of 25",
 "Abstract and results read. SIMULATION with the Draper model, not a flight. The frequency values are not in the passage; do not invent them. The text layer of the scan is poor.")
add("E47", "6.6.5: see claim", "whisper", "for", "Radford and colleagues, OpenAI", "Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)", 2022, "paper", "https://arxiv.org/pdf/2212.04356",
 "The speech recognition model Whisper, trained on 680,000 hours of audio, does not read the raw sound: its input is a mel spectrogram with 80 channels, computed on 25 ms windows.", "80-channel log",
 "Abstract and Section 2.2 read. The paper does not claim that the spectrogram is the reason for the quality.")
add("E48", "6.6.6: see claim", "metal", "for", "Ahmet Nur, Bitlis Eren University", "Power Quality Challenges in the Metal Industry: An IEEE and IEC Standards-Based Case Study", 2026, "paper", "https://dergipark.org.tr/tr/download/article-file/5508314",
 "Measurements at 18 points of a metal factory: one 112 kW drive drew a current with 129.88 % total harmonic distortion on one phase, with a third harmonic of 80 % of the fundamental.",
 "had a very high ITHD1 of 129.88% and included an extremely high 3rd harmonic component of 80%",
 "Table 4 and its discussion read. This is current at one machine. The limits of IEEE 519 hold at the connection to the grid, so do not say that this machine breaks the limit; the authors speak of a risk.")
# 6.7
add("E49", "6.7.1: see claim", "gw17", "for", "LIGO Scientific Collaboration and Virgo Collaboration", "GW170817: Observation of Gravitational Waves from a Binary Neutron Star Inspiral", 2017, "paper", "https://arxiv.org/pdf/1710.05832",
 "On 17 August 2017 a noise burst of the instrument (saturation shorter than 5 ms) hit the Livingston detector 1.1 s before two neutron stars merged. Knowing when it happened let the team suppress it and confirm the signal.",
 "a short instrumental noise transient appeared in the LIGO-Livingston detector 1.1 s before the coalescence time",
 "Sections II and III read. The team used time-frequency pictures and the time series. That one magnitude spectrum of the whole record would not show the time is our link.")
add("E50", "6.7.2: see claim", "rr", "limit", "Luo and colleagues (GE), in NREL report TP-5000-54530", "Wind Turbine Gearbox Condition Monitoring Round Robin Study: Vibration Analysis, Chapter 3", 2012, "investigation report", "https://digital.library.unt.edu/ark:/67531/metadc845835/m2/1/high_res_d/1048981.pdf",
 "Engineers in a US wind energy study write that a direct FFT does not give accurate gearbox features when the turbine speed changes: the peaks are smeared over several bins. They resample the signal to the shaft position.",
 "will cause the fundamental order and harmonics in the frequency domain to be smeared into multiple frequency bins", "Section 3.1 read. A statement of practice with their own method; no error rate is given in the passage.")
add("E51", "6.7.3: see claim", "redpdf", "for", "Hotovec and colleagues", "Strongly gliding harmonic tremor during the 2009 eruption of Redoubt Volcano", 2013, "paper", "https://courses.washington.edu/ess502/HotovecEtAl2013JVG.pdf",
 "Before six nearly consecutive explosions of Redoubt Volcano (Alaska, 2009), the fundamental frequency of the ground tremor glided from below 1 Hz up to 30 Hz in less than 10 minutes, then 10 to 60 s of relative quiet followed.",
 "followed by a relative seismic quiescence of 10 to 60 s immediately prior to explosion",
 "Abstract, Figure 3 and its caption read. The spectrograms were analysed afterwards; do not present them as a warning system.")
plain = lambda t: "".join(c for c in re.sub(r"-\s*\n\s*", "", t.lower().replace("ﬁ", "fi").replace("ﬂ", "fl")) if c.isalnum())
for r in R:
    t = plain((H / "lead" / f"{r.pop('_lead')}.txt").read_text(encoding="utf-8", errors="replace"))
    if plain(r["quote"]) not in t: print("NOT LITERAL", r["id"], r["quote"])
    if len(r["quote"].split()) > 25: print("LONG", r["id"])
(H / "evidence_b.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8"); print(len(R), "entries")
