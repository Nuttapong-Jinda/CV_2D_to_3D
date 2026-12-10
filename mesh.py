# fused point cloud -> closed surface mesh: point density on a voxel grid (1 voxel = 1 output pixel), solid where the density is
# at least <level> of its local maximum (so thin legs, which hold few points, survive) and above a floor (drops sparse floaters),
# holes filled, small bits dropped, marching cubes, then Taubin smoothing. The surface lands in the middle of the haze.
# Space carving from the 8 depth views was tried first and fails: the views disagree, a median of 1-3 other views call the
# cloud's own points free space, so carving cuts real parts (Pix3D, 4 photos: completeness 1.5 -> 4-7).
# Settings picked by eye and F@1%/legs on 4 Pix3D photos (2641, 47, 1474, 888; see the lab notebook).
#
# fix in this version: the mesh sat half a voxel (1/256 of the bounding-box diagonal) too far towards -x,-y,-z. A histogram bin i covers
# [lo+i*voxel, lo+(i+1)*voxel), so the density value at array index i belongs at its centre lo+(i+0.5)*voxel, but marching_cubes returns
# index units and the old conversion v*voxel+lo treated index i as lo+i*voxel. 0.5 voxel is about 0.4% of the diagonal, noticeable next
# to the 1% F@1% threshold when the mesh is compared with the cloud or the ground truth. The old self-check (radius only) could not see
# a shift of the whole shape; the new one checks the position too.
# (any mesh F@1% numbers measured before this fix were measured on the shifted mesh)

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter,maximum_filter,label,binary_fill_holes
from skimage.measure import marching_cubes

def taubin(v,f,iters=50,lam=0.5,mu=-0.53): # smooth without shrinking: a Laplacian step in, then a slightly larger one out
	i = np.concatenate([f[:,0],f[:,1],f[:,2],f[:,1],f[:,2],f[:,0]])
	j = np.concatenate([f[:,1],f[:,2],f[:,0],f[:,0],f[:,1],f[:,2]])
	A = sp.csr_matrix((np.ones(len(i)),(i,j)),shape=(len(v),len(v))); A.data[:] = 1
	W = sp.diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A
	for _ in range(iters):
		for s in (lam,mu): v = v+s*(W@v-v)
	return v

def fromCloud(cloud,voxel=1/128,sigma=1.0,level=0.4,local=5,floor=0.05,minPart=0.01,smooth=50):
	# returns verts [M,3] in the cloud's frame, faces [F,3]; empty arrays if there is nothing solid
	none = np.zeros([0,3]),np.zeros([0,3],int)
	if len(cloud)<10: return none
	lo = cloud.min(0)-4*voxel; n = np.ceil((cloud.max(0)+4*voxel-lo)/voxel).astype(int)
	H,_ = np.histogramdd(cloud,bins=n,range=[(l,l+k*voxel) for l,k in zip(lo,n)])
	d = gaussian_filter(H.astype(np.float32),sigma)
	ref = np.percentile(d[d>0.05*d.max()],90) # a typical surface density
	solid = binary_fill_holes((d>level*maximum_filter(d,size=local))&(d>floor*ref))
	parts,k = label(solid)
	if k>1:
		size = np.bincount(parts.ravel())[1:]
		solid = np.isin(parts,1+np.flatnonzero(size>=minPart*size.sum()))
	if not solid.any(): return none
	v,f,_,_ = marching_cubes(gaussian_filter(np.pad(solid.astype(np.float32),2),0.5),0.5) # padding closes the surface
	v = (v-2+0.5)*voxel+lo # -2: the padding; +0.5: array index i is the centre of histogram bin i, which starts at lo+i*voxel
	return (taubin(v,f,smooth) if smooth else v),f

def samplePoints(verts,faces,n,rng): # n points uniformly over the surface area
	if len(faces)==0: return np.zeros([0,3])
	T = verts[faces] # [F,3,3]
	area = np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)
	f = rng.choice(len(faces),n,p=area/area.sum())
	a,b = rng.random([2,n,1])
	flip = a+b>1; a,b = np.where(flip,1-a,a),np.where(flip,1-b,b)
	return T[f,0]+a*(T[f,1]-T[f,0])+b*(T[f,2]-T[f,0])

def writeOBJ(path,verts,faces):
	with open(path,"w") as f:
		f.writelines("v {0:.5f} {1:.5f} {2:.5f}\n".format(*v) for v in verts)
		f.writelines("f {0} {1} {2}\n".format(*(t+1)) for t in faces)

if __name__=="__main__": # self-check: a hazy sphere shell (radius 0.3, noise 1%) comes back as a sphere of the right size, in the right place
	rng = np.random.default_rng(0)
	for centre in (np.zeros(3),np.array([0.1,-0.05,0.2])): # the second one is off the origin, so a shifted mesh cannot hide in the symmetry
		P = rng.normal(size=[30000,3]); P = 0.3*P/np.linalg.norm(P,axis=1,keepdims=True)+rng.normal(scale=0.01,size=[30000,3])+centre
		verts,faces = fromCloud(P)
		S = samplePoints(verts,faces,20000,rng)
		r = np.linalg.norm(S-centre,axis=1)
		off = np.abs(S.mean(0)-centre).max()/(1/128) # in voxels; the old half-voxel shift gave about 0.5 here, the fixed version about 0.1
		assert abs(np.median(r)-0.3)<0.01 and r.std()<0.02,(np.median(r),r.std())
		assert off<0.3,"the mesh is {0:.2f} voxels away from the cloud".format(off)
		print("ok: sphere radius {0:.3f} (true 0.300), spread {1:.4f}, position error {2:.2f} voxel, {3} faces".format(np.median(r),r.std(),off,len(faces)))
