"""Experimental 11-field radar input with matched, zero or permuted RMS codes."""
import torch


def prepare_rms_voxels(points, vox, *, rms_mode, shuffle_seeds=None, grid=(200,8,200),
                       max_points_per_voxel=10):
    if (vox.Z, vox.Y, vox.X) != grid or points.shape[-1]!=19 or rms_mode not in ('zero','matched','shuffled'):
        raise ValueError('Unexpected grid, radar schema or treatment')
    z,y,x = grid
    memory = vox.Ref2Mem(points[..., :3], z,y,x, assert_cube=False)
    valid = (points.isfinite().all(-1) & points[...,:3].abs().sum(-1).gt(0)
             & (memory > -.5).all(-1) & (memory < memory.new_tensor([x,y,z])-.5).all(-1))
    groups, locations, overflows = [], [], []
    for i in range(len(points)):
        mem = memory[i,valid[i]]
        rows = points[i,valid[i]]
        ix,iy,iz = mem.round().long().unbind(-1)
        keys, group = torch.unique(iz*(x*y)+iy*x+ix,sorted=True,return_inverse=True)
        if len(keys)>7000:
            raise ValueError('Too many occupied radar voxels')
        order = group.argsort(stable=True)
        ordered = group[order]
        sizes = torch.bincount(ordered,minlength=len(keys))
        slots = torch.arange(len(order),device=points.device)-(sizes.cumsum(0)-sizes)[ordered]
        keep = slots<max_points_per_voxel
        chosen = order[keep]
        rms = rows[chosen][:,[12,13,16,17]]
        if rms_mode=='zero':
            rms = torch.zeros_like(rms)
        elif rms_mode=='shuffled':
            generator = torch.Generator(device=points.device).manual_seed(shuffle_seeds[i])
            rms = rms[torch.randperm(len(chosen),device=points.device,generator=generator)]
        data = torch.cat((mem[chosen][:,[2,1,0]], rows[chosen,5:8], torch.ones_like(rows[chosen,:1]), rms),-1)
        grouped = points.new_zeros((len(keys),max_points_per_voxel,11))
        grouped[ordered[keep],slots[keep]] = data
        groups.append(grouped)
        locations.append(torch.stack((keys//(x*y),keys//x%y,keys%x),-1))
        overflows.append((~keep).sum())
    count = torch.tensor([len(group) for group in groups],device=points.device)
    k = max(1,max(map(len,groups)))
    features = points.new_zeros((len(points),k,max_points_per_voxel,11))
    coords = count.new_zeros((len(points),k,3))
    for i,(group,loc) in enumerate(zip(groups,locations)):
        features[i,:len(group)] = group
        coords[i,:len(loc)] = loc
    return features,coords,count,dict(truncated_points=torch.stack(overflows))
