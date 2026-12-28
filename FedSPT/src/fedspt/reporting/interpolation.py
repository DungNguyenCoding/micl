"""Compact convex score-tail reporting, including adaptive minimax segmentation.

The client sees all scores. The server receives only decoded TailReport objects.
Allocation may use ANY admissible integer count, not just reporting knots.
"""
from __future__ import annotations
from dataclasses import dataclass
import struct
import numpy as np


@dataclass(frozen=True)
class TailReport:
    counts: np.ndarray
    values: np.ndarray
    dimension: int
    round: int
    client_id: int

    def evaluate(self, counts):
        x = np.asarray(counts)
        if np.any(x < 0) or np.any(x > self.dimension):
            raise ValueError("Tail count outside coordinate range")
        return np.interp(x, self.counts, self.values)


def tail_from_scores(sorted_scores):
    s = np.asarray(sorted_scores,dtype=np.float64)
    if s.ndim != 1 or not len(s) or not np.isfinite(s).all() or np.any(s < 0) or np.any(np.diff(s) > 1e-12*np.maximum(1,np.abs(s[:-1]))):
        raise ValueError("Reporting requires descending nonnegative scores")
    return np.r_[np.cumsum(s[::-1])[::-1],0.]


def chord_error(tail, a, b, slopes=None):
    """Maximum integer-grid chord error; convex slopes permit binary search."""
    if b <= a+1:
        return 0.
    slopes = np.diff(tail) if slopes is None else slopes
    slope = (tail[b]-tail[a])/(b-a)
    j = int(np.clip(np.searchsorted(slopes, slope, side="left"), a, b))
    ids = np.unique(np.clip([j-1,j,j+1], a, b))
    err = tail[a]+(ids-a)*slope-tail[ids]
    return max(0.,float(err.max()))


def adaptive_knots(tail, segments, relative_tolerance=1e-7):
    """Bisection of error level + farthest feasible convex segment.

    Returns an at-most-N-segment minimax partition within the declared tolerance,
    split deterministically to exactly N segments. Endpoint errors are tested on
    the complete integer grid, not just at floating interpolation positions.
    """
    y = np.asarray(tail,dtype=np.float64)
    d = len(y)-1
    n = min(int(segments),d)
    if n < 1:
        raise ValueError("segments must be positive")
    if n == d or y[0] == 0:
        return np.arange(d+1) if n==d else np.linspace(0,d,n+1,dtype=int)
    slopes = np.diff(y)
    # Reverse cumulative sums can create tiny slope inversions. The actual
    # maximum is checked after fitting; monotonic search uses rounded-up slopes.
    search_slopes = np.maximum.accumulate(slopes)
    def path(error):
        knots = [0]
        while knots[-1] < d and len(knots) <= n:
            a = knots[-1]
            lo, hi = a+1,d
            while lo < hi:
                mid=(lo+hi+1)//2
                if chord_error(y,a,mid,search_slopes) <= error:
                    lo=mid
                else:
                    hi=mid-1
            knots.append(lo)
        return knots
    low, high = 0.,float(y[0])
    best = path(high)
    tolerance = max(np.finfo(float).tiny,abs(y[0])*relative_tolerance)
    for _ in range(56):
        mid = (low+high)/2
        trial = path(mid)
        if trial[-1] == d:
            high,best = mid,trial
        else:
            low=mid
        if high-low <= tolerance:
            break
    while len(best) < n+1:
        gaps=np.diff(best)
        j=int(np.argmax(gaps))
        best.insert(j+1,(best[j]+best[j+1])//2)
    return np.asarray(best,dtype=np.int64)


def make_report(sorted_scores, mode, segments, round_index, client_id, tolerance=1e-7):
    y=tail_from_scores(sorted_scores)
    d=len(sorted_scores)
    if mode == "exact":
        knots=np.arange(d+1)
    elif mode == "common":
        knots=np.unique(np.linspace(0,d,min(segments,d)+1,dtype=np.int64))
    elif mode == "adaptive":
        knots=adaptive_knots(y,segments,tolerance)
    else:
        raise ValueError("Unknown score reporting mode")
    report=TailReport(knots,y[knots],d,int(round_index),int(client_id))
    dense=report.evaluate(np.arange(d+1))
    scale=max(float(y[0]),np.finfo(float).tiny)
    if np.min(dense-y) < -1e-12*scale:
        raise RuntimeError("Convex interpolation is not an upper estimate")
    stats={"report_segments":len(knots)-1,"report_max_error":max(0.,float(np.max(dense-y))),
           "report_mean_error":max(0.,float(np.mean(dense-y))),"report_total_score":float(y[0])}
    return report,stats


def encode_report(report):
    n=len(report.counts)-1
    if report.dimension >= 2**32 or not np.array_equal(report.counts,np.sort(np.unique(report.counts))):
        raise ValueError("Invalid report knots")
    return (struct.pack("<4sQIII",b"FSTR",report.round,report.client_id,report.dimension,n)
            +np.asarray(report.counts,dtype="<u4").tobytes()+np.asarray(report.values[:-1],dtype="<f8").tobytes())


def decode_report(message, round_index, client_id, dimension):
    if len(message)<24:
        raise ValueError("Truncated tail report")
    magic,r,k,d,n=struct.unpack("<4sQIII",message[:24])
    if (magic,r,k,d)!=(b"FSTR",round_index,client_id,dimension) or not 1<=n<=d or len(message)!=24+4*(n+1)+8*n:
        raise ValueError("Tail report identity/length mismatch")
    counts=np.frombuffer(message, dtype="<u4", count=n+1, offset=24).astype(np.int64)
    values=np.r_[np.frombuffer(message,dtype="<f8",count=n,offset=24+4*(n+1)),0.]
    if counts[0]!=0 or counts[-1]!=d or np.any(np.diff(counts)<=0) or not np.isfinite(values).all() or np.any(values<0) or np.any(np.diff(values)>0):
        raise ValueError("Invalid tail report contents")
    slopes=np.diff(values)/np.diff(counts)
    if np.any(np.diff(slopes)<-1e-10*max(1.,float(values[0]))):
        raise ValueError("Report is not convex")
    return TailReport(counts,values,d,r,k)
