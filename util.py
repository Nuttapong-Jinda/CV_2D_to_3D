import numpy as np
import imageio.v2 as imageio
from PIL import Image
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import os
import termcolor

# compute projection from source to target
def projection(Vs,Vt):
	VsN = tf.shape(Vs)[0]
	VtN = tf.shape(Vt)[0]
	Vt_rep = tf.tile(Vt[None,:,:],[VsN,1,1]) # [VsN,VtN,3]
	Vs_rep = tf.tile(Vs[:,None,:],[1,VtN,1]) # [VsN,VtN,3]
	diff = Vt_rep-Vs_rep
	dist = tf.sqrt(tf.reduce_sum(diff**2,axis=[2])) # [VsN,VtN]
	idx = tf.to_int32(tf.argmin(dist,axis=1))
	proj = tf.gather_nd(Vt_rep,tf.stack([tf.range(VsN),idx],axis=1))
	minDist = tf.gather_nd(dist,tf.stack([tf.range(VsN),idx],axis=1))
	return proj,minDist

def mkdir(path):
	if not os.path.exists(path): os.makedirs(path)
def imread(fname):
    return imageio.imread(fname) / 255.0
def imsave(fname, array):
    arr_uint8 = (np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    if arr_uint8.ndim == 3 and arr_uint8.shape[2] == 1:
        arr_uint8 = arr_uint8[:, :, 0]
        
    Image.fromarray(arr_uint8).save(fname)

# convert to colored strings
def toRed(content): return termcolor.colored(content,"red",attrs=["bold"])
def toGreen(content): return termcolor.colored(content,"green",attrs=["bold"])
def toBlue(content): return termcolor.colored(content,"blue",attrs=["bold"])
def toCyan(content): return termcolor.colored(content,"cyan",attrs=["bold"])
def toYellow(content): return termcolor.colored(content,"yellow",attrs=["bold"])
def toMagenta(content): return termcolor.colored(content,"magenta",attrs=["bold"])

# make image summary from image batch
def imageSummary(opt,tag,image,H,W):
	blockSize = opt.visBlockSize
	imageOne = tf.batch_to_space_nd(image[:blockSize**2], block_shape=[blockSize, blockSize], crops=[[0,0],[0,0]])
	imagePermute = tf.reshape(imageOne,[H,blockSize,W,blockSize,-1])
	imageTransp = tf.transpose(imagePermute,[1,0,3,2,4])
	imageBlocks = tf.reshape(imageTransp,[1,H*blockSize,W*blockSize,-1])
	summary = tf.summary.image(tag,imageBlocks)
	return summary

# restore model
def restoreModelFromIt(opt,sess,saver,it):
	saver.restore(sess,"models_{0}/{1}_it{2}.ckpt".format(opt.group,opt.model,it))
# restore model
def restoreModel(opt,sess,saver):
	saver.restore(sess,"models_{0}/{1}.ckpt".format(opt.group,opt.load))
def restorePartial(opt,sess): # restore what the checkpoint has; returns the names it lacks (a new head and its optimizer keep their init)
	path = "models_{0}/{1}.ckpt".format(opt.group,opt.load)
	have = { n for n,_ in tf.train.list_variables(path) }
	tf.train.Saver([v for v in tf.global_variables() if v.op.name in have]).restore(sess,path)
	return [v.op.name for v in tf.global_variables() if v.op.name not in have]
# save model
def saveModel(opt,sess,saver,it):
	# NaN weights don't show in the loss (NaN points fail the mask test and drop out), so check before saving
	assert all(np.isfinite(v).all() for v in sess.run(tf.trainable_variables())),"NaN/Inf weights at it.{0}, not saved".format(it)
	saver.save(sess,"models_{0}/{1}_it{2}.ckpt".format(opt.group,opt.model,it))

