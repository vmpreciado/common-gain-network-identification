"""Distributional and numerical checks independent of the held-out graph labels."""
import numpy as np

from bound_study.model import BINS,LENGTH,LOW,HIGH
from gain_study.recordings import block_law
from record_only.simulation import topology
from validate_reconstruction import DT
from .experiment import bilinear
from .recordings import window_mode


def window_check(n,level,power):
    graph,_=topology(n,39000,"uneven",1,.4)
    mode=window_mode(graph,level)
    f,d=len(BINS),len(mode.transition)
    q=2*f*n
    boundary=np.vstack((mode.boundary.real.reshape(-1,d),mode.boundary.imag.reshape(-1,d)))
    cov=np.zeros((q+d,q+d))
    mix=(power-LOW)/(HIGH-LOW)
    for driver,p in zip(mode.drivers,(1-mix,mix)):
        for i,mapping in enumerate(driver.maps):
            ix=np.r_[np.arange(i*n,(i+1)*n),np.arange((f+i)*n,(f+i+1)*n),np.arange(q,q+d)]
            cov[np.ix_(ix,ix)] += p*mapping.T@mapping
        cov[q:,q:]+=p*driver.tail.T@driver.tail
    correction=np.eye(q+d)
    correction[:q,q:]=-boundary
    dense=block_law(graph,level,LENGTH,BINS,common_power=power)
    actual=correction@cov@correction.T
    expected=dense.innovation_root@dense.innovation_root.T
    np.testing.assert_allclose(actual,expected,rtol=2e-11,atol=3e-12)
    np.testing.assert_allclose(boundary@(np.eye(d)-mode.transition),dense.response[:q],
                               rtol=2e-11,atol=1e-12)
    np.testing.assert_allclose(mode.transition,dense.response[q:],atol=1e-13)
    print(f"{n} nodes, gain {level}, power {power}: max covariance difference {np.max(abs(actual-expected)):.3g}",flush=True)


def lag_check():
    rng=np.random.default_rng(318703)
    gains=np.array([.8,.9,1.])
    n,count=4,20
    y=rng.normal(size=(3,count,LENGTH,n))
    f=np.fft.rfft(y*np.hanning(LENGTH+1)[:-1][None,None,:,None],axis=2)
    use=np.zeros(f.shape[2],bool);use[BINS]=True
    f[:,:,~use]=0.
    filtered=np.fft.irfft(f,n=LENGTH,axis=2)
    x=filtered.reshape(3,-1,n)
    dx=((np.roll(filtered,-1,axis=2)-filtered)/DT).reshape(3,-1,n)
    design=np.column_stack((x.reshape(-1,n),(x*np.array([-1,0,1])[:,None,None]).reshape(-1,n)))
    gram=design.T@design
    theta=np.linalg.lstsq(design,dx.reshape(-1,n),rcond=None)[0]
    res=dx.reshape(-1,n)-design@theta
    score=theta[n:].T/np.sqrt((res**2).sum(0)[:,None]*np.diag(np.linalg.inv(gram))[None,n:]/count)
    coeff=f[:,:,BINS].transpose(2,0,3,1)
    spectra=coeff@coeff.conj().swapaxes(-1,-2)/count
    np.testing.assert_allclose(bilinear(spectra,count,gains),score,rtol=1e-11,atol=1e-12)


if __name__=="__main__":
    for n in (12,20,32):
        for level,p in ((.8,.7),(.875,1.23),(1.,1.3)):
            window_check(n,level,p)
    lag_check()
    print("Time-domain regression and its spectral evaluation agree.")
