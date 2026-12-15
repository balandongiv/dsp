"""Independent edge/reference checks against functions extracted from actual lessons.
Only pure definitions are loaded; no opaque teaching output is trusted.
"""
from pathlib import Path
import ast,json,unittest
import numpy as np
from scipy import signal
from scipy.signal import spectrogram
ROOT=Path(__file__).resolve().parents[1]
def definitions(week):
    notebook=json.loads((ROOT/f'Week_{week:02}/Lecturer_Notebook.ipynb').read_text())
    context={'np':np,'signal':signal,'spectrogram':spectrogram,'correlate':signal.correlate,'correlation_lags':signal.correlation_lags}
    for cell in notebook['cells']:
        if cell['cell_type']=='code':
            tree=ast.parse(''.join(cell['source']))
            funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
            exec(compile(ast.Module(body=funcs,type_ignores=[]),f'Week_{week:02} actual helpers','exec'),context)
    return context
class ActualLessonHelpers(unittest.TestCase):
    def test_quantise_invalid_and_negative_range(self):
        q=definitions(3)['quantise']
        for args in [([1],0,0,1),([1],2,1,1),([np.nan],2,0,1)]:
            with self.assertRaises(ValueError):q(*args)
        y,d,over=q(np.array([-1.,-.5,0.,.5,1.]),2,-1,1)
        np.testing.assert_allclose(y,[-.75,-.25,.25,.75,.75]); self.assertTrue(over[-1])
    def test_local_rms_complete_windows(self):
        f=definitions(4)['local_rms'];a=np.array([1.,-2.,3.,-4.])
        np.testing.assert_allclose(f(a,1),abs(a))
        self.assertAlmostEqual(f(a,4)[0],np.sqrt(7.5))
        with self.assertRaises(ValueError):f(a,5)
        for m in [2,3]: np.testing.assert_allclose(f(a,m),[np.sqrt(np.mean(a[i:i+m]**2)) for i in range(len(a)-m+1)])
    def test_fft_padding_and_odd_scaling(self):
        f=definitions(6)['amplitude_spectrum'];n=999;t=np.arange(n)/999.;x=1.7*np.cos(2*np.pi*37*t)
        ff,a=f(x,999.,'boxcar');self.assertAlmostEqual(a[37],1.7)
        fp,ap=f(x,999.,'boxcar',nfft=3*n)
        self.assertAlmostEqual(ap[111],1.7);self.assertAlmostEqual(fp[111],37)
        _,an=f(np.cos(np.pi*np.arange(1000)),1000.,'hann'); self.assertAlmostEqual(an[-1],1)
    def test_stft_helper_density_integral_and_frame_counts(self):
        f=definitions(7)['local_density'];fs=1024.;t=np.arange(4096)/fs;x=2*np.sin(2*np.pi*64*t)
        freq,tt,p=f(x,fs,256,64)
        self.assertEqual(len(tt),61);self.assertAlmostEqual(tt[0],.125)
        np.testing.assert_allclose(p.sum(axis=0)*(freq[1]-freq[0]),2,atol=1e-10)
    def test_correlation_actual_overlap_energy_and_swap(self):
        f=definitions(11)['bounded_similarity'];rng=np.random.default_rng(12)
        x=rng.normal(size=500);y=np.r_[np.zeros(13),.8*x[:-13]]+.2
        l,s,k=f(x,y,40);self.assertEqual(k,-13)
        _,ss,ks=f(y,x,40);self.assertEqual(ks,13)
        self.assertLessEqual(max(abs(s)),1+1e-12)
        with self.assertRaises(ValueError):f(x,y,300)
    def test_features_actual_mad_and_no_drop_leak(self):
        d=definitions(13);fs=1000;t=np.arange(1001)/fs
        F,dropped=d['features'](np.sin(2*np.pi*20*t)+5,fs)
        self.assertEqual(F.shape,(4,2));self.assertEqual(dropped,1)
        np.testing.assert_allclose(F[:,0],1/np.sqrt(2),atol=1e-12)
        with self.assertRaises(ValueError):d['fit_reference'](np.ones((5,2)))
        with self.assertRaises(ValueError):d['features'](np.zeros(1000),fs)
if __name__=='__main__':unittest.main(verbosity=2)
