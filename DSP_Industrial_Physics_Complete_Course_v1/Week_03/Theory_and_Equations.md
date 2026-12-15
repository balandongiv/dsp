# E. Theory and equations
The ADC model is idealised and memoryless; real ADC transfer curves and reference voltages require specifications/calibration. Amplitude quantisation happens after sampling; neither operation can undo errors caused by the other.

## Essential 1: count and step
\(L=2^b,\quad \Delta=(u-l)/L\).
Here b is positive integer bit depth (dimensionless), L number of codes (dimensionless), l lower input bound and u upper input bound in volts V (or stated input unit U), Δ code-bin width in the same unit. Assumptions: uniform bins, ideal conversion, known range, no missing codes. Use for preliminary resolution/range choice; not for calibrated accuracy or a nonuniform converter. Example: b=12, l=0 V, u=40 V gives L=4096, Δ=0.009765625 V. Doubling the span doubles Δ at fixed bits. Error: using 2^b−1 while still claiming this bin convention. Two endpoint reconstruction levels with L−1 intervals constitute another valid model, not the one here.

## Essential 2: declared quantiser convention
\(c=\operatorname{clip}(\lfloor (x-l)/\Delta\rfloor,0,L-1),\quad q=l+(c+1/2)\Delta\).
Input x and reconstructed q are in U; code c is an integer. clip clamps the code to the displayed integer limits; floor chooses the largest integer no greater than its argument. Nominal input interval is **[l,u)**: L half-open bins [l+cΔ,l+(c+1)Δ). Reconstruction is the bin midpoint, never either rail. Values below l or at/above u are flagged overload; x=u clamps to the final code by design. At an internal boundary, choose the higher bin; either midpoint is equally distant. This is an educational mid-rise/bin-midpoint convention, not a claim about all hardware ADC transition offsets.
Use to explain code ambiguity and saturation; not to estimate the original converter's bit depth by requantising an existing recording. Example 2-bit [0,4) V: x=[0,0.99,1,3.99,4,5] gives codes [0,0,1,3,3,3] and q=[0.5,0.5,1.5,3.5,3.5,3.5] V. At 5 V the output cannot distinguish it from 4 V. Clipping destroys amplitude information; later smoothing cannot recover it. Error: interpreting the final code as exactly 4 V.

## Essential 3: deterministic residual and its bound
\(e=q-x,\quad |e|\leq\Delta/2\) for non-overloaded inputs.
e is reconstruction minus input, in U; bound assumes the ideal midpoint model and exact known range. For the 12-bit 0–40 V example half-step=4.8828125 mV. A 20 mV change spans 2.048 codes, but its exact visibility depends on starting position, noise, calibration and required reliability. Use the bound to check numerical implementation and allocation of quantisation error. Do not apply the bound to overload: 41 V reconstructs as 39.9951171875 V, residual −1.0048828125 V. Error: treating half-step as the entire measurement uncertainty.

## Supporting: lecturer enrichment / retrieval after Week 4; excluded from core Week 3 assessment
Standard deviation describes numerical spread. This optional model is not a prerequisite for Week 3 calculations; use the deterministic half-step bound in the timed core.

### Uncertainty interpretation, no derivation
\(\sigma_e=\Delta/\sqrt{12}\).
σ_e is standard deviation in U under a zero-mean uniform error model on [−Δ/2,Δ/2]. This is a statistical approximation requiring adequate input variation and absence of overload; error may be correlated with a small periodic or constant input. At Δ=9.765625 mV, σ_e≈2.8191 mV. Recognise/interpret only; use for a justified quantisation uncertainty component, not guaranteed noise for every signal and not total accuracy. At a fixed DC input the quantisation residual can be fixed, not random. Do not teach SQNR/ENOB calculations as core content.

## Essential measurement reasoning (no additional formula)
Range must cover credible extrema including margin; a smaller range improves step but increases overload risk. Input-referred units require known conditioning gain. Reference uncertainty, gain/offset errors, sensor calibration, analogue noise, drift and bandwidth independently limit measurement quality. An ideal quantiser applied to a recorded vibration trace adds a known educational degradation to an already acquired measurement; it does not recover its original analogue input or quantify original ADC accuracy.

## Sources
- Analog Devices, *The ABCs of Analog to Digital Converters: How ADC Errors Affect System Performance*: https://www.analog.com/en/resources/technical-articles/the-abcs-of-analog-to-digital-converters-how-adc-errors-affect-system-performance.html — resolution/accuracy distinction, nonideal error components. Own endpoint convention is explicitly declared above.
- Analog Devices University, Chapter 20: https://wiki.analog.com/university/courses/electronics/text/chapter-20 — ADC code and LSB framework.
- NumPy floor and clip: https://numpy.org/doc/stable/reference/generated/numpy.floor.html and https://numpy.org/doc/stable/reference/generated/numpy.clip.html — implementation operations.
