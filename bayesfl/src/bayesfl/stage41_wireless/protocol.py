"""Heterogeneous-count adaptation around the UNCHANGED Stage 41 commit."""
from __future__ import annotations
import torch
from ..stage41.protocol import State, Reply, encode_commit, finite
from ..stage41_sparse.protocol import decode
from .reports import Grant, upload_bytes


class WirelessState(State):
    @torch.no_grad()
    def commit_wireless(self, snapshot, packets, grant_wires, menu, layout_id):
        if not self.pvi or snapshot.version != self.version or self.d != menu.d or self.bn.numel() != menu.bn_floats:
            raise ValueError('Wrong PVI state/menu/version')
        k=len(self.sizes)
        if len(packets)!=k or {p.client_id for p in packets}!=set(range(k)) or set(grant_wires)!=set(range(k)):
            raise ValueError('Missing/duplicate packet or grant roster')
        if not torch.equal(self.eta,self.client_eta) or not torch.equal(self.lam,self.client_lam):
            raise RuntimeError('Divergent site mirrors')
        replies=[]; ids_by_client={}; counts=[]
        coverage=torch.zeros(self.d,dtype=torch.int32,device=self.bn.device)
        for p in sorted(packets,key=lambda p:p.client_id):
            cid=p.client_id
            grant=Grant.decode(grant_wires[cid],self.version,cid,menu,layout_id)
            v,c,ids,a,t=decode(p,self.d,grant.count,self.bn.device)
            if v!=self.version or c!=cid or self.client_versions[cid]!=v:
                raise ValueError('Stale packet')
            if p.bn.shape!=self.bn.shape or p.bn.dtype!=torch.float32 or p.bn.device!=self.bn.device:
                raise ValueError('Wrong BN layout/device/dtype')
            if len(p.wire)+p.bn.numel()*p.bn.element_size()!=upload_bytes(self.d,menu.bn_floats,grant.count):
                raise RuntimeError('Packet byte mismatch')
            a0=self.eta[cid].clone();t0=self.lam[cid].clone()
            a0[ids]=a;t0[ids]=t
            replies.append(Reply(v,cid,a0,t0,p.bn))
            ids_by_client[cid]=ids
            counts.append(grant.count);coverage[ids]+=1
        candidate_lam=self.prior_precision+torch.stack([r.second for r in replies]).sum(0,dtype=torch.float64)
        finite(candidate_lam)
        accepted=candidate_lam>self.prior_precision
        decision=encode_commit(self.version+1,accepted)
        # Validates frozen snapshot and all replies before changing ANY sites.
        row=super().commit(snapshot,replies,transport='multicast')
        up=sum(p.core_bytes for p in packets)
        pairs=8*sum(counts)
        row.update(core_up_bytes=up,selected_pair_bytes=pairs,selection_bitmap_bytes=up-pairs,
                   selected_coordinates_total=sum(counts),keep_fraction=sum(counts)/(k*self.d),
                   keep_min=min(counts)/self.d,keep_max=max(counts)/self.d,
                   selection_union_coordinates=int((coverage>0).sum()),
                   selection_union_fraction=float((coverage>0).double().mean()),
                   selection_mean_clients=float(coverage.double().mean()))
        row['core_bytes']=row['core_down_bytes']+up
        row['array_bytes']=row['core_bytes']+row['bn_down_bytes']+row['bn_up_bytes']
        row['modeled_total_bytes']=row['array_bytes']+row['control_bytes']
        return row,accepted,decision,ids_by_client
