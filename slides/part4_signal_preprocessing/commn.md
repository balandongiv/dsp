**Common preprocessing steps**

- **Denoising and filtering:** Removing white noise, periodic interference, or unwanted frequency bands (e.g., low-pass, bandpass, or wavelet denoising).
- **Detrending and offset removal:** Stripping baseline drift, DC offsets, or linear trends so slow shifts don't skew results.
- **Gap filling and outlier handling:** Interpolating missing samples, smoothing glitches, and replacing spikes or corruptions.
- **Resampling, alignment, and scaling:** Synchronizing time bases, handling non-uniform sampling, and normalizing amplitudes across channels.
- **Artifact separation & segmentation:** Splitting recordings at changepoints or isolating overlapping interference (such as ICA or decomposition in multi-channel data)