"""Penalized logistic regression with an unpenalized intercept and a damped Newton iteration."""
import numpy as np
from scipy.linalg import solve
from scipy.special import expit
import torch

P = {'penalty': 0.1, 'max_iter': 100, 'gradient_limit': 1e-08}

def logit(x,y,t):
    n=len(x)
    lam=P['penalty']
    k=x@x.T/lam
    beta=np.zeros(x.shape[1])
    intercept=0.
    for i in range(P['max_iter']):
        z=x@beta+intercept
        p=expit(z)
        err=p-y
        grad=max(np.max(np.abs(x.T@err+lam*beta)),abs(err.sum()))
        if grad<=P['gradient_limit']:
            return expit(t@beta+intercept)
        variance=p*expit(-z)
        assert (variance>0).all()
        u,v=solve(k+np.diag(1/variance),np.c_[z-err/variance,np.ones(n)],assume_a='pos').T
        new_intercept=u.sum()/v.sum()
        new_beta=x.T@(u-v*new_intercept)/lam
        loss=lambda logits,w: np.sum(np.logaddexp(0,logits)-y*logits)+lam*(w@w)/2
        for m in range(31):
            b=beta+(new_beta-beta)*2.**(-m)
            a=intercept+(new_intercept-intercept)*2.**(-m)
            if loss(x@b+a,b)<=loss(z,beta)+1e-12:
                beta,intercept=b,a
                break
        else: raise RuntimeError('Newton step failed')
    raise RuntimeError('Convergence not reached')
