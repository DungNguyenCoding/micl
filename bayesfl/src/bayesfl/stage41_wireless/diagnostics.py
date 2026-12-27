"""Offline/full-proposal diagnostics, not inputs to the server allocator."""
from __future__ import annotations
import torch
from ..stage41.protocol import finite


@torch.no_grad()
def distortion(state, snapshot, candidates, ids_by_client):
    d=state.d;k=len(candidates)
    old_h=state.eta.sum(0,dtype=torch.float64).cpu()
    old_l=state.prior_precision+state.lam.sum(0,dtype=torch.float64).cpu()
    dense_h=torch.zeros(d,dtype=torch.float64);dense_l=dense_h.clone()
    sparse_h=dense_h.clone();sparse_l=dense_h.clone()
    local_energy=0.;rows=[]
    for cid,candidate in enumerate(candidates):
        dh=candidate.reply.first.double()-state.eta[cid].double().cpu()
        dl=candidate.reply.second.double()-state.lam[cid].double().cpu()
        ids=ids_by_client[cid].cpu();omit=torch.ones(d,dtype=torch.bool);omit[ids]=False
        dense_h+=dh;dense_l+=dl
        sparse_h[ids]+=dh[ids];sparse_l[ids]+=dl[ids]
        h=dh.square();l=.25*dl.square()
        local_energy+=float((h[omit]+l[omit]).sum())
        rows.append(dict(total_dn2_h=float(h.sum()),total_dn2_lambda=float(l.sum()),
                         omitted_dn2_h=float(h[omit].sum()),omitted_dn2_lambda=float(l[omit].sum())))
    omitted_h=dense_h-sparse_h;omitted_l=dense_l-sparse_l
    omit_energy=float((omitted_h.square()+.25*omitted_l.square()).sum())
    bound=k*local_energy
    ratio=omit_energy/bound if bound>0 else 0.
    if ratio > 1+1e-9:
        raise RuntimeError('Aggregate omission exceeds Cauchy-Schwarz bound')
    sparse_accept=(old_l+sparse_l)>state.prior_precision
    dense_accept=(old_l+dense_l)>state.prior_precision
    reject_h=torch.where(sparse_accept,torch.zeros_like(sparse_h),sparse_h)
    reject_l=torch.where(sparse_accept,torch.zeros_like(sparse_l),sparse_l)
    gap_h=dense_accept*dense_h-sparse_accept*sparse_h
    gap_l=dense_accept*dense_l-sparse_accept*sparse_l
    raw_dense_l=old_l+dense_l;raw_sparse_l=old_l+sparse_l
    proper=bool((raw_dense_l>0).all() and (raw_sparse_l>0).all())
    raw_kl=None
    if proper:
        mu_d=(old_h+dense_h)/raw_dense_l;mu_s=(old_h+sparse_h)/raw_sparse_l
        r=raw_sparse_l/raw_dense_l
        raw_kl=float((.5*(r-1-r.log()+raw_sparse_l*(mu_d-mu_s).square())).sum())
        if not torch.isfinite(torch.tensor(raw_kl,dtype=torch.float64)):
            raise FloatingPointError('Nonfinite raw proper-posterior KL')
    committed_d_l=old_l+dense_accept*dense_l;committed_s_l=old_l+sparse_accept*sparse_l
    committed_d_m=(old_h+dense_accept*dense_h)/committed_d_l
    committed_s_m=(old_h+sparse_accept*sparse_h)/committed_s_l
    rr=committed_s_l/committed_d_l
    committed_kl=float((.5*(rr-1-rr.log()+committed_s_l*(committed_d_m-committed_s_m).square())).sum())
    return dict(raw_omission_energy=omit_energy,local_omission_energy_sum=local_energy,
                cauchy_schwarz_bound=bound,cancellation_ratio=ratio,
                rejection_energy=float((reject_h.square()+.25*reject_l.square()).sum()),
                raw_dense_to_sparse_accepted_energy=float(((omitted_h+reject_h).square()+.25*(omitted_l+reject_l).square()).sum()),
                accepted_dense_vs_sparse_energy=float((gap_h.square()+.25*gap_l.square()).sum()),
                raw_dense_proper=bool((raw_dense_l>0).all()),raw_sparse_proper=bool((raw_sparse_l>0).all()),
                raw_dense_to_sparse_kl=raw_kl,accepted_dense_to_sparse_kl=committed_kl,
                dense_rejected_coordinates=int((~dense_accept).sum()),
                acceptance_disagreement_coordinates=int((dense_accept!=sparse_accept).sum()),
                broadcast_h_conversion_l2=float(torch.linalg.vector_norm(snapshot.mean.double().cpu()*snapshot.precision.double().cpu()-old_h))),rows
