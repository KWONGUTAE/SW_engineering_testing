#--------------------------------------------------------------------------------
#Copyright (c) 2017 Jeongju Sohn and Shin Yoo
#
#Permission is hereby granted, free of charge, to any person obtaining a copy of
#this software and associated documentation files (the "Software"), to deal in
#the Software without restriction, including without limitation the rights to
#use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
#the Software, and to permit persons to whom the Software is furnished to do so,
#subject to the following conditions:
#
#The above copyright notice and this permission notice shall be included in all
#copies or substantial portions of the Software.
#
#THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
#FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
#COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
#IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
#CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#--------------------------------------------------------------------------------
"""
methods of target sbfl risk evaluation formulas
"""
import numpy

def ochiai(ep, ef, np, nf):
    divisor = numpy.sqrt((ef + nf) * (ef + ep))
    return numpy.divide(ef, divisor, where=divisor!=0)

def jaccard(ep, ef, np, nf,):
    return ef/(ef + nf + ep)

def wong1(ep, ef, np, nf):
    return ef

def wong2(ep, ef, np, nf):
    return ef - ep

def wong3(ep, ef, np, nf):
    susp = numpy.where(
        ep <= 2,
        ep,
        numpy.where(
            ep <= 10,
            2 + 0.1 * (ep - 2),
            2.8 + 0.001 * (ep - 10)
        )
    )
    return susp

def tarantula(ep, ef, np, nf): 
    rf = ef/(ef + nf)
    rp = ep/(ep + np)
    susp = rf/(rf + rp)
    return susp

def ample(ep, ef, np, nf):
    susp = abs(ef/(ef + nf) - ep/(ep + np))
    return susp

def gp13(ep, ef, np, nf):
    susp = ef * (1 + numpy.where(2*ep+ef == 0, 0, 1/(2*ep + ef))) 
    return susp

def russellRao(ep, ef, np, nf):
    susp = ef/(ef + ep + nf + np)
    return susp

def sorensenDice(ep, ef, np, nf):
    susp = 2.0*ef/(2.0*ef + ep + nf)
    return susp

def kulczynski1(ep, ef, np, nf):
    susp = numpy.where(nf + ep == 0, 0., ef/(nf + ep))
    return susp

def simpleMatching(ep, ef, np, nf):
    susp = (ef + np)/(ef + ep + nf + np)
    return susp

def m1(ep, ef, np, nf):
    susp = numpy.where(nf + ep == 0, 0., (ef + np)/(nf + ep))
    return susp

def rogerstanimoto(ep, ef, np, nf):
    susp = (ef + np)/(ef + np + 2.0*nf + 2.0*ep)
    return susp

def hamming(ep, ef, np, nf):
    susp = ef + np
    return susp

def ochiai2(ep, ef, np, nf):
    divisor = numpy.sqrt((ef + ep) * (nf + np) * (ef + np) * (ep + nf))
    susp = numpy.where(divisor == 0, 0., ef*np/divisor)
    return susp

def hamann(ep, ef, np, nf):
    susp = (ef + np - ep - nf)/(ef + ep + nf + np)
    return susp

def dice(ep, ef, np, nf):
    susp = 2.0 * ef/(ef + ep + nf)
    return susp

def kulczynski2(ep, ef, np, nf):
    susp = (1.0/2.0) * (ef/(ef + nf) + numpy.where(ef + np == 0, 0., ef/(ef + np)))
    return susp

def sokal(ep, ef, np, nf):
    susp = (2.0*ef + 2.0*np)/(2.0*ef + 2.0*np + nf + ep)
    return susp

def m2(ep, ef, np, nf):
    susp = ef/(ef + np + 2.0*nf + 2.0*ep)
    return susp

def goodman(ep, ef, np, nf):
    susp = (2.0*ef - nf - ep)/(2.0*ef + nf + ep)
    return susp

def euclid(ep, ef, np, nf):
    susp = numpy.sqrt(ef + np)
    return susp

def anderberg(ep, ef, np, nf):
    susp = ef/(ef + 2.0*ep + 2.0*nf)
    return susp

def zoltar(ep, ef, np, nf):
    susp = ef/(ef + ep + nf + numpy.where(ef == 0, 0., 10000.0*nf*ep/ef))
    return susp

def er1a(ep, ef, np, nf):
    susp = numpy.where(ef < ef + nf, -1.0, np)
    return susp

def er1b(ep, ef, np, nf):
    susp = ef - ep/(ep + np + 1)
    return susp

def er5b(ep, ef, np, nf):
    susp = ef/(ef + nf + ep + np)
    return susp
    
def gp02(ep, ef, np, nf):
    susp = 2.0*(ef + numpy.sqrt(ep + np)) + numpy.sqrt(ep)
    return susp

def gp03(ep, ef, np, nf):
    susp = numpy.sqrt(abs(ef*ef - numpy.sqrt(ep)))
    return susp

def gp19(ep, ef, np, nf):
    susp = ef * numpy.sqrt(numpy.abs(nf - np))
    return susp