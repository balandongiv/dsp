"""Numerical DSP references independent of classroom measured recordings."""
import unittest
import numpy as np
import pandas as pd
import pywt
from scipy import signal

class DSPReferences(unittest.TestCase):
    def test_alias_indistinguishable_samples(self):
        fs=100; t=np.arange(100)/fs
        # 80 Hz aliases to a negative 20 Hz sine at this rate.
        np.testing.assert_allclose(np.sin(2*np.pi*80*t),-np.sin(2*np.pi*20*t),atol=2e-13)

    def test_uniform_midpoint_quantisation_and_clipping(self):
        low,high,bits=0.,10.,12; step=(high-low)/2**bits
        x=np.linspace(.1,9.9,1001)
        q=low+(np.floor((x-low)/step)+.5)*step
        self.assertLessEqual(np.max(abs(q-x)),step/2+1e-14)
        self.assertAlmostEqual(step,0.00244140625)
        clipped=np.clip(np.array([-2.,12.]),low,high-step)
        self.assertTrue(np.all(abs(clipped-[-2.,12.])>step/2))

    def test_impulse_convolution_length_and_alignment(self):
        x=np.array([0,1,0,0]); h=np.ones(3)/3
        y=np.convolve(x,h,'full')
        np.testing.assert_allclose(y,[0,1/3,1/3,1/3,0,0])
        self.assertEqual(len(y),len(x)+len(h)-1)

    def test_fft_peak_amplitude_psd_and_no_nyquist_doubling(self):
        fs=1024; n=1024; t=np.arange(n)/fs; x=3*np.sin(2*np.pi*64*t)
        amp=abs(np.fft.rfft(x))/n; amp[1:-1]*=2
        self.assertEqual(np.argmax(amp),64); self.assertAlmostEqual(amp[64],3)
        f,p=signal.welch(x,fs=fs,nperseg=n,window='boxcar',detrend=False)
        self.assertAlmostEqual(p.sum()*(f[1]-f[0]),4.5)
        y=(-1.)**np.arange(n); a=abs(np.fft.rfft(y))/n; a[1:-1]*=2
        self.assertAlmostEqual(a[-1],1)

    def test_stft_event_time_frequency(self):
        fs=1000; t=np.arange(2000)/fs
        x=np.sin(2*np.pi*100*t)*((t>=.8)&(t<1.2))
        f,tt,z=signal.stft(x,fs=fs,nperseg=200,noverlap=150,boundary=None)
        k,j=np.unravel_index(abs(z).argmax(),z.shape)
        self.assertAlmostEqual(f[k],100); self.assertTrue(.8<=tt[j]<=1.2)

    def test_cwt_scale_to_frequency_and_interior_peak(self):
        fs=1000; t=np.arange(1000)/fs; w='cmor1.5-1.0'
        targets=np.array([25.,50.,100.]); scales=pywt.frequency2scale(w,targets/fs)
        c,f=pywt.cwt(np.sin(2*np.pi*50*t),scales,w,sampling_period=1/fs)
        np.testing.assert_allclose(f,targets)
        self.assertEqual(np.argmax(np.mean(abs(c[:,200:800])**2,axis=1)),1)

    def test_fir_response_and_causal_delay(self):
        fs=1000; taps=signal.firwin(101,100,fs=fs)
        f,h=signal.freqz(taps,worN=8192,fs=fs)
        self.assertGreater(abs(h[np.argmin(abs(f-30))]),.99)
        self.assertLess(abs(h[np.argmin(abs(f-250))]),.005)
        impulse=np.zeros(500); impulse[100]=1
        self.assertEqual(np.argmax(signal.lfilter(taps,[1],impulse)),150)

    def test_iir_sos_stability_and_forward_backward_response(self):
        fs=1000; sos=signal.butter(4,100,fs=fs,output='sos')
        _,p,_=signal.sos2zpk(sos); self.assertTrue(np.all(abs(p)<1))
        _,h=signal.sosfreqz(sos,worN=[100],fs=fs)
        self.assertAlmostEqual(abs(h[0]),1/np.sqrt(2),places=10)
        t=np.arange(20000)/fs; x=np.sin(2*np.pi*100*t)
        y=signal.sosfiltfilt(sos,x)
        ratio=np.sqrt(np.mean(y[2000:-2000]**2)/np.mean(x[2000:-2000]**2))
        self.assertAlmostEqual(ratio,.5,places=5)

    def test_cross_correlation_lag_sign(self):
        x=np.zeros(100); x[20:23]=[1,2,1]; y=np.zeros(100); y[27:30]=[1,2,1]
        lags=signal.correlation_lags(len(x),len(y)); k=lags[np.argmax(signal.correlate(x,y))]
        self.assertEqual(k,-7); self.assertEqual(-k/1000,.007)

    def test_rolling_boundaries_and_missingness(self):
        s=pd.Series([1.,2.,3.,np.nan,5.]); y=s.rolling(3,min_periods=3).mean()
        self.assertTrue(y.iloc[:2].isna().all()); self.assertEqual(y.iloc[2],2)
        self.assertTrue(y.iloc[3:].isna().all())

    def test_false_positives_and_zero_mad(self):
        reference=np.array([1,1,1.]); mad=np.median(abs(reference-np.median(reference)))
        self.assertEqual(mad,0) # zero denominator must be handled explicitly.
        truth=np.array([0,0,0,1]); flags=np.array([0,1,0,1])
        fp=np.sum((truth==0)&(flags==1)); tn=np.sum((truth==0)&(flags==0))
        self.assertAlmostEqual(fp/(fp+tn),1/3)
        self.assertNotEqual(flags.mean(),fp/(fp+tn))

    def test_median_destroys_useful_narrow_impulse(self):
        x=np.zeros(101); x[50]=1; y=signal.medfilt(x,5)
        self.assertEqual(y[50],0)
        self.assertGreater(np.sqrt(np.mean((y-x)**2)),0)

if __name__=='__main__': unittest.main(verbosity=2)
