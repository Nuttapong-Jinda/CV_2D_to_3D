# convert evaluate.py output (.mat) to .ply so CloudCompare/MeshLab can open it
import argparse,os
import numpy as np
import scipy.io
from PIL import Image

def writePLY(fname,points):
	points = np.asarray(points,dtype="<f4").reshape(-1,3)
	header = "ply\nformat binary_little_endian 1.0\nelement vertex {0}\n" \
			 "property float x\nproperty float y\nproperty float z\nend_header\n".format(len(points))
	with open(fname,"wb") as file:
		file.write(header.encode("ascii"))
		file.write(points.tobytes())
	print("{0} ({1} points)".format(fname,len(points)))

if __name__=="__main__": # writePLY is also imported by export_examples.py
	parser = argparse.ArgumentParser()
	parser.add_argument("mat",								help="results_<group>/<load>/<CAD>.mat from evaluate.py")
	parser.add_argument("--view",		type=int,	default=0,	help="which of the 24 input views (0-23)")
	parser.add_argument("--category",				default="03001627",	help="category ID number (to find GT)")
	opt = parser.parse_args()

	result = scipy.io.loadmat(opt.mat)
	base = os.path.splitext(opt.mat)[0]
	pred = result["pointcloud"][opt.view,0].reshape(-1,3)
	pred = np.stack([pred[:,0],pred[:,2],-pred[:,1]],axis=1) # same axis swap as evaluate_dist.py, so it lines up with GT
	writePLY("{0}_view{1}.ply".format(base,opt.view),pred)
	Image.fromarray((result["image"][opt.view]*255).astype(np.uint8)).save("{0}_view{1}.png".format(base,opt.view))
	gtFile = "data/{0}_testGT/{1}.mat".format(opt.category,os.path.basename(base))
	if os.path.exists(gtFile):
		gt = scipy.io.loadmat(gtFile)
		writePLY("{0}_GT.ply".format(base),np.concatenate([gt["V"],gt["Vd"]],axis=0))
