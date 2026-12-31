"""Manager's final evidence for Part 2; copies each opened source to _work/sources/<ID>.*  Usage: make_evidence.py <candidate folder>"""
import json, shutil, sys
from pathlib import Path
cand = Path(sys.argv[1]); here = Path(__file__).parent; dest = here / "sources"
if not (here / "evidence_codex.json").exists():
    shutil.copy(here.parent / "evidence.json", here / "evidence_codex.json")
    shutil.copytree(dest, here / "sources_codex", dirs_exist_ok=True)
for old in dest.glob("E*.*"): old.unlink()   # copies are in sources_codex
R = []
def e(file, idea, claim, quote, who, source, year, typ, url, note, checked="yes", role="for"):
    key = f"E{len(R)+1}"; src = cand / file; head = src.read_bytes()[:4]
    shutil.copy(src, dest / (key + (".pdf" if head == b"%PDF" else ".html")))
    R.append(dict(id=key, claim=claim, role=role, who=who, source=source, year=year, type=typ, url=url, quote=quote, slide_idea=idea, checked=checked, check_note=note))
P="paper"
# Opening
e("grid1.bin","OPENING, main case: a false frequency in a power grid",
 "Dominion Energy engineers saw a mode near 8 Hz in ordinary grid monitor data (30 values per second). Data at 60 per second and waveform data at 960 per second showed the real oscillation near 22 Hz; the 8 Hz was an alias. It came from solar power plants.",
 "the mode around 8 Hz is actually the result of aliasing from this actual oscillation mode around 22 Hz","Wang and colleagues, Dominion Energy and Rensselaer Polytechnic Institute","Identifying Oscillations Injected by Inverter-Based Solar Energy Sources",2022,P,"https://arxiv.org/pdf/2202.11579",
 "Abstract, method and figure 3 text read. The arithmetic |22 - 30| = 8 is ours and agrees. No blackout, damage or wrong operator action is reported: do not show one.")
e("patriot_wb.bin","OPENING: numbers kept with too few digits",
 "25 February 1991, Dhahran: a Patriot battery had run for about 100 hours. Its computer converted time with 24-bit registers and lost precision. The time was wrong by 0.3433 s, the tracking window shifted by 687 m, the Scud was not tracked and 28 American soldiers died.",
 "This conversion results in a loss of precision causing a less accurate time calculation.","US General Accounting Office (GAO)","Patriot Missile Defense: Software Problem Led to System Failure at Dhahran, Saudi Arabia, IMTEC-92-26",1992,"investigation report","https://web.archive.org/web/2020id_/https://www.gao.gov/assets/imtec-92-26.pdf",
 "Whole report read, table in appendix II: 8 h 0.0275 s and 55 m, 20 h 0.0687 s and 137 m, 100 h 0.3433 s and 687 m. This is rounding of a computed number, NOT an error of an ADC: say so. The link to quantisation is ours. Popular versions say the clock drifted or name a rounding of 0.1; the report says loss of precision when time was converted. The corrected software arrived the day after. Archive copy, because gao.gov refuses downloads.")
e("E24.html","OPENING: measured gain from choosing the rate",
 "In a 2021 study of a balance test with eight motion sensors, reducing the rate from 100 to 20 values per second cut the data by 80 % and the training time of the model by 67.7 %; mean accuracy fell by 0.2 %.",
 "When the sampling rate was 20 Hz, the average accuracy of the model decreased by 0.2%.","Authors of the balance-assessment study, Sensors","Wearable IMU-Based Human Activity Recognition Algorithm for Clinical Balance Assessment",2021,P,"https://www.mdpi.com/1424-8220/21/22/7628",
 "Passages on figures 6 and 7 read, not the whole paper. One data set, one model. Below 20 Hz accuracy fell more.")
e("E25.pdf","OPENING, objection: the chip does it for me",
 "A family of audio converters by Texas Instruments has a built-in anti-alias filter, so the maker says that no external one is needed.",
 "has a built-in anti-alias filter, so no external anti-alias filter is needed","Texas Instruments","PCM6xx0 Integrated Analog Anti-Aliasing Filter and Flexible Digital Filter, SBAA421",2020,"manufacturer","https://www.ti.com/lit/an/sbaa421/sbaa421.pdf",
 "Introduction read. Holds for this chip family. A maker describes its own product.",role="limit")
e("E4w.bin","OPENING, limit: what the chip cannot do",
 "In an oversampling converter, input near multiples of the internal clock is still aliased. The digital filter behind it cannot remove that; a simple analogue filter in front is often enough.",
 "cannot be of any help attenuating these signals","Analog Devices","Using Sigma-Delta Converters, Part 1 (Analog Dialogue)","undated","manufacturer","https://web.archive.org/web/2025id_/https://www.analog.com/en/resources/analog-dialogue/articles/using-sigma-delta-converters-1.html",
 "Questions on the anti-aliasing filter read. The source says a simple RC filter usually suffices. Archive copy, analog.com refuses downloads.",role="limit")
# 2.1
e("E19.html","2.1.1: one reading against the course over time",
 "Apollo 13, 14 April 1970: the time record of oxygen tank 2 lets us follow the seconds before the bang. The last pressure sent was 995.7 psia at 55:54:52.703; then telemetry was lost for 1.8 seconds.",
 "Last telemetered pressure from oxygen tank #2 before telemetry loss was 995.7 psia.","NASA","Apollo 13 Timeline (Apollo by the Numbers, SP-4029)",2000,"official page","https://www.nasa.gov/wp-content/uploads/static/history/SP-4029/Apollo_13h_Timeline.htm",
 "Timeline rows around 55:54:53 read. Year of SP-4029 from the series, not from this page. Values between listed times are not given: no smooth curve may be drawn as recorded. The use as a reason for the time domain is ours.")
e("E12.html","2.1.2: seconds between two readings are law",
 "US rules for flight recorders state the seconds per sampling interval for each quantity: 1 s for pressure altitude, 0.5 or 0.25 s for pitch and lateral control positions.",
 "The control inputs may be sampled alternately once per second to produce the sampling interval of 0.5 or 0.25, as applicable.","US Federal Aviation Administration","14 CFR Part 121, Appendix M: Airplane Flight Recorder Specifications","undated","regulation","https://ecfr.io/Title-14/Part-121/Appendix-appendix-m-to-part-121",
 "Table header and rows 1, 2, 12 and 13 read on a copy of the eCFR, not on ecfr.gov. The rule gives no reason for the numbers; 'fast things need short gaps' is ours.")
e("E13.pdf","2.1.3: wrong clocks after the blackout",
 "After the blackout of 14 August 2003 in the US and Canada, investigators found that some time stamps were not accurate: computers were backlogged or clocks were not set to the national standard. They had to cross-check events.",
 "these time stamps were not accurate because the computers that recorded the information became backlogged","US-Canada Power System Outage Task Force","August 14, 2003 Outage: Sequence of Events",2003,"investigation report","https://www.ferc.gov/sites/default/files/2020-05/09-12-03-blackout-sum.pdf",
 "Section 'Event Times' read. The time stamps did not cause the blackout; they made the investigation harder.")
e("E1.html","2.1.4: a planet made by the observing times",
 "A 2012 planet candidate at the star Alpha Centauri B repeated every 3.24 days. A new analysis found that this signal almost certainly came from the times of observation: simulated data without a planet but with the same times gave the same detection.",
 "almost certainly arises from the window function (time sampling) of the original data","Rajpaul, Aigrain and Roberts, University of Oxford","Ghost in the time series: no planet for Alpha Cen B",2015,P,"https://arxiv.org/abs/1510.05598",
 "Abstract only. The year 2012 and the affiliation are not in the abstract: do not put them on the slide. Keep 'almost certainly'.","partly")
e("fifteenlead.bin","2.1.5: more channels, other heart attacks seen",
 "Greek hospital study, 186 patients with acute coronary syndrome: 12 ECG leads showed the severe heart attack type STEMI in 158. In the other 28 the three extra leads on the back were needed for the diagnosis.",
 "the interpretation of the posterior leads was required in 28 patients","Vogiatzis and colleagues, General Hospital of Veroia","The Importance of the 15-lead Versus 12-lead ECG Recordings",2019,P,"https://pmc.ncbi.nlm.nih.gov/articles/PMC6511271/",
 "Abstract read. One hospital. It compares 12 with 15 leads, not one with many; 'leads are channels' is ours. The paper prints 84.5 % and 15.1 %: use the counts.")
e("corrida.bin","2.1.6: sugar values now or when asked",
 "CORRIDA trial, 60 adults with type 1 diabetes: with real-time glucose values and alarms, time in low sugar during four active days was 6.8 % against 11.4 % with a sensor that shows values only when scanned.",
 "demonstrating the value of rtCGM alarms during exercise and in daily diabetes self-management","Haskova and colleagues, Diabetes Care","Real-time CGM Is Superior to Flash Glucose Monitoring: The CORRIDA Randomized Controlled Trial",2020,P,"https://pmc.ncbi.nlm.nih.gov/articles/PMC7576432/",
 "Abstract read. Two different sensors were compared. Values on demand are not the same as purely historical data; say 'later, when scanned'. Four weeks at home: 5.3 against 7.3 %.")
# 2.2
e("genesis.bin","2.2.1: the sensor the wrong way round",
 "8 September 2004: the Genesis capsule hit the ground in Utah because its acceleration switches had been designed the wrong way round. They could not sense the braking and never started the parachutes.",
 "G-switch sensors were in an inverted orientation, per an erroneous design, and were unable to sense sample return capsule deceleration","NASA Genesis Mishap Investigation Board","Genesis Mishap Report, Volume I",2005,"investigation report","https://www.nasa.gov/wp-content/uploads/2015/01/149414main_Genesis_MIB.pdf",
 "Summary and section 4 read. Year and date from the report's timeline; the impact was at 9:58:52 local time. The sensor was a switch, not an analogue sensor: say so in talk.")
e("E15.pdf","2.2.2: a voice as 8000 moments per second",
 "The telephone standard G.711 recommends 8000 samples per second for a voice, with eight binary digits for each.",
 "Eight binary digits per sample should be used for international circuits","CCITT, now ITU","Recommendation G.711: Pulse Code Modulation of Voice Frequencies",1980,"standard","https://search.itu.int/history/HistoryDigitalCollectionDocLibrary/4.258.43.en.1008.pdf",
 "Sections 2 and 3.1 read. The steps of G.711 are not equal in size (A-law, mu-law); ours are. Say so in talk.")
e("asos.bin","2.2.3: a weather station rounds to whole degrees",
 "US automatic weather stations round the 5-minute mean temperature to the nearest whole degree Fahrenheit, then convert it to the nearest 0.1 degree Celsius.",
 "rounded to the nearest degree Fahrenheit, converted to the nearest 0.1 degree Celsius","US National Weather Service","Automated Surface Observing System (ASOS) User's Guide",1998,"official page","https://www.weather.gov/media/asos/aum-toc.pdf",
 "Section on the temperature algorithm read. That this is a form of quantisation, done after the ADC, is our wording.")
e("E14w.bin","2.2.4: a number that does not fit its code",
 "4 June 1996: Ariane 501 broke up about 37 seconds after ignition. A 64-bit floating-point number was larger than a 16-bit signed integer can hold; the conversion failed in both reference systems and guidance was lost.",
 "The floating point number which was converted had a value greater than what could be represented by a 16-bit signed integer.","Ariane 501 Inquiry Board (J. L. Lions)","Ariane 5 Flight 501 Failure, Report by the Inquiry Board",1996,"investigation report","https://www-users.cse.umn.edu/~arnold/disasters/ariane5rep.html",
 "Text of the report on a university page. Not an ADC: a conversion of number formats in software. The largest 16-bit signed value 32767 is general knowledge. Root cause: specification and design errors.")
e("E16w.bin","2.2.5: small and large shaking in one record",
 "Digital earthquake stations use 24-bit digitisers together with high-gain and low-gain sensors, so that small and large signals stay on scale.",
 "24 bit digitizers, thus allowing both small and large signals to stay on scale","US Geological Survey","Seismographs - Keeping Track of Earthquakes","undated","official page","https://web.archive.org/web/2025id_/https://www.usgs.gov/programs/earthquake-hazards/seismographs-keeping-track-earthquakes",
 "Paragraph 'Digital Seismometers' read. The two gains help too, not the bits alone.")
e("rhines.bin","2.2.6: the cost of rounding, counted",
 "A study of 644 million daily temperatures found that 63 % were biased by double rounding (Fahrenheit, Celsius, round again). The mean absolute correction was only 0.018 degrees Celsius.",
 "for the 63% of samples found to have been biased by double-rounding","Rhines, Tingley, McKinnon and Huybers","Decoding the precision of historical temperature observations",2015,P,"https://phuybers.sites.fas.harvard.edu/Doc/Rhines_QJRMS2015.pdf",
 "Abstract and introduction read. The authors say global mean trends are unlikely to be affected. Rounding of records, not of an ADC.")
# 2.3
e("E2pmc.bin","2.3.1: which rate for the heartbeat",
 "ECGs of patients recorded at 1000 values per second were reduced. At 500 and 250 the results for heart rate variability agreed very well, at 100 some did, at 50 they were not acceptable.",
 "A 250-Hz sampling frequency would be acceptable for HRV analysis.","Kwon and colleagues, Healthcare Informatics Research","Electrocardiogram Sampling Frequency Range Acceptable for Heart Rate Variability Analysis",2018,P,"https://pmc.ncbi.nlm.nih.gov/articles/PMC6085204/",
 "Abstract and method read. At 100 Hz: fine for time-domain results, not for frequency-domain results.")
e("E18.pdf","2.3.2: half of 8000 is 4000",
 "The speech coder G.711.1, run at 8000 samples per second, delivers sound only up to 4000 Hz; at 16 000 it reaches 7000 Hz.",
 "for 8-kHz sampling, the output may produce signal with a bandwidth ranging from 50 up to 4 000 Hz","International Telecommunication Union","Report ITU-R M.2530-0, Annex 4",2023,"official page","https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-M.2530-2023-PDF-E.pdf",
 "Annex A4.1 read. The report does not use the word Nyquist; 8000 / 2 = 4000 is ours.")
e("shannon.bin","2.3.3: the promise, in the words of its author",
 "Shannon proved in 1949 that a signal without frequencies above W is completely determined by its values at points 1/(2W) seconds apart. He called it common knowledge in the field.",
 "it is completely determined by giving its ordinates at a series of points spaced","Claude Shannon, Bell Telephone Laboratories","Communication in the Presence of Noise (reprint of Proc. IRE 1949)",1949,P,"https://web.cs.miami.edu/home/burt/learning/Csc524.092/docs/shannonpaper.pdf",
 "Theorem 1 read in the 1998 reprint. The formula signs are lost in the text file; the spacing is 1/(2W) seconds. The theorem holds for signals with no component at W itself: we teach fs > 2B.")
e("riuma.pdf","2.3.4: when a fall detector gets too few values",
 "A fall detector was tested on many public data sets with fewer and fewer values per second. Its results began to drop only below 10 to 15 per second; the authors find 20 can be enough.",
 "only begins to decrease for sampling rates lower than","Santoyo-Ramon and colleagues, University of Malaga","A study of the influence of the sensor sampling frequency on the performance of wearable fall detectors",2022,P,"https://riuma.uma.es/bitstreams/4e7f24c6-3323-4e6e-9d23-886fb5f5e46e/download",
 "Abstract and results passages read in the university's copy. Recorded public data, a neural network; not a real accident.")
e("E3x.bin","2.3.5: five times faster, about one bit better",
 "Analog Devices calculates: raising the rate from 2000 to 10 000 samples per second for a 1000 Hz signal, followed by a digital filter, gives 7 dB, or about one bit more resolution, if the noise is broadband white noise.",
 "or about 1 bit of resolution","Analog Devices","Guide to Antialiasing Filter Basics","undated","manufacturer","https://web.archive.org/web/2025id_/https://www.analog.com/en/technical-articles/guide-to-antialiasing-filter-basics.html",
 "Section 'Oversampling' read, archive copy. A calculation, not a measurement. dB, noise and SNR are not known to the students: show 'about 1 bit' and the condition.")
e("E17full.pdf","2.3.6: a 12-hour tide that seems to last 62 days",
 "The satellites TOPEX and Jason see the main ocean tide, which repeats every 12.4 hours, as a wave with a period of 62.1 days, because they pass each place so seldom.",
 "the T/P-Jason alias period for M2 is 62.1 days","NASA Goddard Space Flight Center","GOT5 ocean tide model, technical memorandum",2025,"official page","https://science.gsfc.nasa.gov/sed/content/uploadFiles/publication_files/GOT5-TechMemo.pdf",
 "Section with figure 14 read. The repeat time of 9.9156 days is in the memorandum (read); the tide period of 12.42 h is general knowledge. Recalculated: 9.9156 days hold 19.16 tides, the rest of 0.16 gives 62.1 days. The alias is known and corrected with tide models; remaining errors stay in the maps.")
e("elusive.bin","2.3.7: high vibration inside the chip's band",
 "For a digital vibration sensor run at 4000 values per second, the maker warns that vibration above 3 kHz appears as a false vibration inside the useful band of 1 kHz and can be misread.",
 "thereby causing an erroneous interpretation of the output","DeSimone and Tallur, Analog Devices","Elusive Tones: Aliasing Effects in Digital MEMS Accelerometers in Condition Monitoring",2017,"manufacturer","https://web.archive.org/web/2025id_/https://www.analog.com/en/resources/technical-articles/elusive-tones-aliasing-effects-in-digital-mems-accelerometers-in-condition-monitoring.html",
 "Text read, archive copy. 3 kHz at 4 kHz gives |3 - 4| = 1 kHz, correct. The article's general sentence 'f is indistinguishable from S/2 + f' is wrong (it is S - f): do not copy it. No failure of a machine is reported.")
# 2.4
e("reali.html","2.4.1: finding the beat between two values",
 "Pulse signals from eight volunteers were reduced from 64 to 8 values per second. Fitting a curve between the values made the time between beats significantly more accurate at 32, 16 and 8 per second.",
 "cubic-spline interpolation significantly increased IBIs accuracy at 32, 16, and 8 Hz sampling rates","Reali and colleagues, Sensors","Information Retrieval from Photoplethysmographic Sensors",2022,P,"https://pmc.ncbi.nlm.nih.gov/articles/PMC8877143/",
 "Abstract and method read. Eight healthy people. Before the reduction an anti-aliasing filter was used.")
e("fonda.bin","2.4.2: a straight line across a sugar gap",
 "Glucose sensors leave gaps. Researchers filled them by spreading the difference between the last and the next reading evenly over the missed times. They suggest marking gaps of 60 minutes or more.",
 "distributed the pregap and postgap glucose difference evenly across the expected time points","Fonda, Lewis and Vigersky","Minding the Gaps in Continuous Glucose Monitoring: A Method to Repair Gaps to Achieve More Accurate Glucometrics",2013,P,"https://pmc.ncbi.nlm.nih.gov/articles/PMC3692219/",
 "Method and discussion passages read. Filling gaps belongs to Part 4; here it only shows how the straight line is calculated.")
e("longwall.bin","2.4.3: the closest picture in time",
 "In a monitoring system for underground coal mining each laser scan is joined with the camera picture closest in time. Before that, a shift of about 32 ms between the two clocks was corrected; under 3 ms remained.",
 "associate each LiDAR frame with the temporally closest camera frame using a nearest neighbour matching strategy","Authors of the longwall monitoring study","Development and Validation of an Integrated LiDAR-Camera System for Real-Time Monitoring of Underground Longwall Operations",2026,P,"https://arxiv.org/pdf/2605.02516",
 "Paragraph on time synchronisation read. Preprint. The scan rates are not in the passage.")
e("E21.html","2.4.4: 512 values per second made into 13",
 "Movement records at 512 values per second were changed to 50, 25 and 13, with a low-pass filter before values were dropped. Mean score of the activity classifier: 0.92, 0.91 and 0.87.",
 "decimation is applied by selecting samples from the filtered output","Authors of the activity recognition study, Applied Sciences","Optimization of Physical Activity Recognition for Real-Time Wearable Systems",2019,P,"https://www.mdpi.com/2076-3417/9/22/4833",
 "Method and figure 5 text read. 25 test subjects. The abstract calls the results similar except for cycling. The study does not compare with and without the filter.")
e("multiwave.bin","2.4.5: sensors that do not count alike",
 "Health and wearable data often come at different rates, and common AI models are often unsuitable for them. A method that treats fast and slow parts separately improved several models.",
 "standard deep learning models are often unsuitable for such datasets, as signals are typically sampled at different rates","Deznabi and Fiterau","MultiWave: Multiresolution Deep Architectures through Wavelet Decomposition for Multivariate Time Series Prediction",2023,P,"https://arxiv.org/pdf/2306.10164",
 "Abstract and introduction read, no result number taken. The paper offers an alternative to resampling: it shows the problem, not that resampling is the best answer.","partly")
# 2.5
e("E9.pdf","2.5.1: phones do not keep the beat",
 "Tests with 36 phones and watches of 13 models: the highest rate of the motion sensor differs between devices, and under heavy load the time between values becomes irregular. Recognition of activities got worse.",
 "heavy multitasking and I/O load on mobile devices, as exhibited in typical usage scenarios, often lead to unstable sampling rates","Stisen and colleagues, Aarhus University and others","Smart Devices are Different",2015,P,"https://pure.au.dk/ws/files/93103132/sen099_stisenAT3.pdf",
 "Abstract and sampling-rate section read. Much of the irregularity was in the arrival times, less in the creation times.")
e("infant.html","2.5.2: sixteen times less data",
 "A movement suit for infants gave 1248 numbers per second. Two sensors at 13 values per second gave 78, sixteen times less, without loss for the analysis studied.",
 "from 1248 numbers per second; 5.0 kilobytes/s with 32-bit floats to 78 numbers per second","Authors of the infant movement study, JMIR mHealth and uHealth","Trade-Offs Between Simplifying Inertial Measurement Unit-Based Movement Recordings",2025,P,"https://pmc.ncbi.nlm.nih.gov/articles/PMC12151449/",
 "Discussion passage read. 1248 / 78 = 16, 1248 x 4 bytes = 4992 bytes, both agree. Holds for the movement classes studied. Fewer sensors helped as well as a lower rate.")
e("E8.html","2.5.3: 15 months to send a few days of data",
 "New Horizons flew past Pluto in July 2015 and collected about 100 times more data than it could send before flying on. The last of more than 50 gigabits arrived on 25 October 2016, after 15 months.",
 "taking about 100 times more data on close approach to Pluto and its moons than it could have sent home before flying onward","NASA","New Horizons Returns Last Bits of 2015 Flyby Data to Earth",2016,"official page","https://www.nasa.gov/general/new-horizons-returns-last-bits-of-2015-flyby-data-to-earth/",
 "Whole article read. Mostly images, not 1-D signals; the limit of the link is the same. 50 gigabits in 15 months as a mean rate would be ours.")
e("yu.html","2.5.4: a tag on a bird and its battery",
 "A paper on motion tags for small birds reports earlier work: at 25 values per second the battery lasted more than twice as long as at 100, and the memory filled four times more slowly.",
 "High sampling rates of accelerometer will cause faster battery drainage and faster filling of the memory.","Yu and colleagues, Animal Biotelemetry","Accelerometer sampling requirements for animal behaviour classification and estimation of energy expenditure",2023,P,"https://link.springer.com/10.1186/s40317-023-00339-w",
 "Abstract and introduction read. The battery figure is cited from Khan and others, which we did not open: 'more than double' second-hand. The paper itself needed more than 100 Hz for swallowing and 12.5 Hz for flight.","partly")
e("larsson.bin","2.5.5: gold by two thousandths of a second",
 "Munich 1972, 400 m medley: two swimmers had 4:31.98. The thousandths, 4:31.981 against 4:31.983, decided the gold. After a dispute about the accuracy the federation limited times to hundredths.",
 "the controversy over the accuracy of such timing caused FINA to change their rules","Olympedia","Gunnar Larsson, biography","undated","other","https://www.olympedia.org/athletes/50424",
 "Biography read. Present pool rules allow +0.010 m on 50 m (World Aquatics pool certification form, 2025, read): at about 1.5 m/s that is roughly 7 ms per length. That comparison is ours and belongs in talk, named as a teaching calculation.")
# 2.6
e("E10.pdf","2.6.1: 100 values per second on 100 000 wrists",
 "UK Biobank: a wrist sensor recorded movement at 100 values per second for seven days within a range of plus or minus 8 g. 103 712 data sets came back, 96 600 people gave valid data.",
 "capture triaxial acceleration data over a seven day period at 100Hz with a dynamic range of +-8g","Doherty and colleagues, University of Oxford","Large Scale Population Assessment of Physical Activity Using Wrist Worn Accelerometers",2017,P,"https://biobank.ndph.ox.ac.uk/showcase/ukb/docs/acc_plos_0169649.pdf",
 "Abstract and method read. The number of bits is not in the passages read.")
e("iasaw.bin","2.6.2: what an archive must not lose",
 "The international association of sound archives recommends at least 48 000 samples per second for copies of old recordings and names 96 000 as a higher rate, because the rate fixes the highest frequency that is kept.",
 "The sampling rate fixes the maximum limit on frequency response","International Association of Sound and Audiovisual Archives (IASA)","TC-04, chapter 2: Key Digital Principles",2009,"standard","https://web.archive.org/web/2025id_/https://www.iasa-web.org/tc04/key-digital-principles",
 "Section 2.2 read, archive copy; the live address has moved. Section 2.3 read too: it recommends at least 24 bit for analogue material and says that 16 bit, the CD standard, may be too little for damaged discs.")
e("cdc_wb.bin","2.6.3: a vaccine fridge every 30 minutes",
 "The US health agency recommends that the digital logger in a vaccine fridge measures and records the temperature at least every 30 minutes, with a probe in a buffer such as glycol.",
 "measure and record temperatures at least every 30 minutes","US Centers for Disease Control and Prevention","Vaccine Storage and Handling Toolkit",2025,"official page","https://web.archive.org/web/2025id_/https://www.cdc.gov/vaccines/hcp/downloads/storage-handling-toolkit.pdf",
 "Section on data loggers read in the 2025 archive copy; the live file refuses downloads. That the buffer smooths fast changes like a filter is ours.")
e("pronto.bin","2.6.4: a walking robot listens fast",
 "For walking robots the motion sensor is read 400 to 1000 times per second, while cameras and laser scanners come at about 10 per second. A state estimator joins them although the slow ones arrive late.",
 "sensed by the IMU at high frequencies in the range 0.4","Camurri and colleagues, Frontiers in Robotics and AI","Pronto: A Multi-Sensor State Estimator for Legged Robots in Real-World Scenarios",2020,P,"https://pmc.ncbi.nlm.nih.gov/articles/PMC7805780/",
 "Passages on rates, delay and the HyQ robot (1 kHz sensors) read. No fall caused by a low rate is reported.")
e("E23.html","2.6.5: a small defect far above its own frequency",
 "Siemens example at 2000 turns per minute: the defect in the outer ring repeats about 121 times per second, but the good and the bad bearing differ clearly only between 30 and 35 kHz.",
 "The good baseline bearing and the faulted bearing show significant differences in the 30 kHz to 35 kHz range","Siemens","Early Detection of Bearing Faults using Simcenter Testlab","undated","manufacturer","https://community.sw.siemens.com/articles/en_US/Knowledge/Early-Detection-of-Bearing-Faults-using-Simcenter-Testlab",
 "Figures 5 to 10 text read. The band comes from the resonance of that sensor. 'More than 70 000 samples per second' follows from the rule fs > 2B and is ours.")
(here.parent / "evidence.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf8")
print(len(R), [r["id"]+" "+r["slide_idea"].split(":")[0] for r in R])
