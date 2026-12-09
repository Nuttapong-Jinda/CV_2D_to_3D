import numpy as np
import imageio, scipy.io
from scipy.spatial import cKDTree
import time,os,sys
import threading
import util

print(util.toYellow("======================================================="))
print(util.toYellow("train.py (train with joint 2D optimization with novel viewpoints)"))
print(util.toYellow("======================================================="))

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import data,graph,transform
import options

print(util.toMagenta("setting configurations..."))
opt = options.set(training=True)

# create directories for model output
util.mkdir("models_{0}".format(opt.group))

print(util.toMagenta("building graph..."))
tf.reset_default_graph()
if opt.seed is not None: tf.set_random_seed(opt.seed)
# build graph
with tf.device("/gpu:0"):
	# ------ define input data ------
	inputImage = tf.placeholder(tf.float32,shape=[opt.batchSize,opt.inH,opt.inW,opt.inC])
	renderTrans = tf.placeholder(tf.float32,shape=[opt.batchSize,opt.novelN,4])
	depthGT = tf.placeholder(tf.float32,shape=[opt.batchSize,opt.novelN,opt.H,opt.W,1])
	maskGT = tf.placeholder(tf.float32,shape=[opt.batchSize,opt.novelN,opt.H,opt.W,1])
	PH = [inputImage,renderTrans,depthGT,maskGT]
	# ------ build encoder-decoder ------
	encoder = graph.encoder if opt.arch=="original" else \
			  graph.encoder_resnet if opt.arch=="resnet" else None
	decoder = graph.decoder if opt.arch=="original" else \
			  graph.decoder_resnet if opt.arch=="resnet" else None
	latent = encoder(opt,inputImage)
	XYZ,maskLogit = decoder(opt,latent) # [B,H,W,3V],[B,H,W,V]
	mask = tf.cast(maskLogit>0, tf.float32)
	# ------ build transformer ------
	fuseTrans = tf.nn.l2_normalize(opt.fuseTrans,axis=1)
	XYZid,ML = transform.fuse3D(opt,XYZ,maskLogit,fuseTrans) # [B,1,VHW]
	newDepth,newMaskLogit,collision = transform.render2D(opt,XYZid,ML,renderTrans) # [B,N,H,W,1]
	# ------ define loss ------
	loss_depth = graph.masked_l1_loss(newDepth-depthGT,tf.equal(collision,1))/(opt.batchSize*opt.novelN)
	if opt.thinW==1: loss_mask = graph.cross_entropy_loss(newMaskLogit,maskGT)/(opt.batchSize*opt.novelN)
	else: # thin GT parts (gone after a thinK x thinK opening: legs) weigh thinW: the mask drops leg points on photos (P16 diagnosis)
		m = tf.reshape(maskGT,[-1,opt.H,opt.W,1]); k = [1,opt.thinK,opt.thinK,1]
		opened = tf.nn.max_pool(1-tf.nn.max_pool(1-m,k,[1,1,1,1],"SAME"),k,[1,1,1,1],"SAME") # erosion, then dilation
		thin = tf.reshape(m*(1-opened),tf.shape(maskGT))
		loss_mask = tf.reduce_sum((1+(opt.thinW-1)*thin)*tf.nn.sigmoid_cross_entropy_with_logits(logits=newMaskLogit,labels=maskGT))/(opt.batchSize*opt.novelN)
	loss = loss_mask+opt.lambdaDepth*loss_depth
	# 3D Chamfer loss against GT surface points (prepare_points.py): the novel-view losses above never reach points
	# hidden behind the nearest surface, nor parts where no point lands at all
	loss_CD,loss_unc = tf.constant(0.0),tf.constant(0.0)
	assert opt.lambdaCD>0 or not opt.uncHead,"--uncHead learns from the Chamfer distances (--lambdaCD)"
	if opt.lambdaCD>0:
		CD_N = 2048 # points per side; the distance matrix is [B,CD_N,CD_N]
		pointsGT = tf.placeholder(tf.float32,shape=[opt.batchSize,CD_N,3])
		PH.append(pointsGT)
		visible = tf.cast(ML[:,0]>0,tf.float32) # [B,VHW]
		idx = tf.math.top_k(tf.random.uniform(tf.shape(visible))+2*visible,CD_N).indices # random visible points first
		P = tf.gather(tf.transpose(XYZid,[0,2,1]),idx,batch_dims=1) # [B,CD_N,3]
		ml = tf.gather(ML[:,0],idx,batch_dims=1) # [B,CD_N]
		vis = tf.cast(ml>0,tf.float32) # 0 only when a chair has fewer than CD_N visible points
		D = tf.maximum(tf.reduce_sum(P**2,2)[:,:,None]+tf.reduce_sum(pointsGT**2,2)[:,None,:]
					   -2*tf.matmul(P,pointsGT,transpose_b=True),0) # squared distances
		distPred = tf.sqrt(tf.reduce_min(D,2)+1e-10) # pred -> GT (haze)
		distGT = tf.sqrt(tf.reduce_min(D+1e3*(1-vis)[:,:,None],1)+1e-10) # GT -> visible pred (missing parts)
		w = tf.sigmoid(ml)*vis # weighting by the mask also lowers the mask logit of far-off points
		if opt.cdNoMaskGrad: w = tf.stop_gradient(w) # ...which can hide thin parts (legs) instead of moving them onto the surface
		loss_CD = opt.weightAcc*tf.reduce_mean(tf.reduce_sum(w*distPred,1)/(tf.reduce_sum(w,1)+1e-8))+opt.weightComp*tf.reduce_mean(distGT)
		loss += opt.lambdaCD*loss_CD
		if opt.uncHead: # Laplace NLL of each sampled point's distance to the GT surface: exp(head) -> its expected distance (stop-gradient both sides)
			s = tf.gather(tf.reshape(tf.transpose(tf.get_collection("logDist")[0],[0,3,1,2]),[opt.batchSize,-1]),idx,batch_dims=1) # fuse3D's order
			loss_unc = tf.reduce_sum(vis*(tf.stop_gradient(distPred)*tf.exp(-s)+s))/tf.reduce_sum(vis)
	# 8-view consistency (no GT): a point lifted from view v must project inside every other view's mask (silhouette) and not in
	# front of that view's surface (free space); behind it is fine (occluded). The views disagree today, which fuses into haze.
	loss_cons = tf.constant(0.0)
	if opt.lambdaCons>0:
		CON_N,V,HW = 4096,opt.outViewN,opt.outH*opt.outW
		RtView = transform.transParamsToHomMatrix(fuseTrans,np.tile([0,0,-opt.renderDepth],[V,1]).astype(np.float32))
		toPixel = tf.matmul(tf.constant(opt.Khom2Dto3D,tf.float32)[None],RtView)[:,:3] # [V,3,4]: fused point -> (X,Y,depth), as evaluate_metrics.py
		cIdx = tf.math.top_k(tf.random.uniform(tf.shape(ML[:,0]))+2*tf.cast(ML[:,0]>0,tf.float32),CON_N).indices # random visible points
		cP = tf.gather(tf.transpose(XYZid,[0,2,1]),cIdx,batch_dims=1) # [B,N,3]
		cW = tf.sigmoid(tf.gather(ML[:,0],cIdx,batch_dims=1)) # [B,N]: a violating point may also be hidden via its own mask
		proj = tf.einsum("bnk,vjk->bnvj",tf.concat([cP,tf.ones_like(cP[...,:1])],-1),toPixel) # [B,N,V,3]
		X,Y,Z = tf.unstack(proj,axis=-1)
		bI = tf.broadcast_to(tf.range(opt.batchSize)[:,None,None],tf.shape(cIdx[:,:,None]+tf.range(V)))
		vI = tf.broadcast_to(tf.range(V)[None,None,:],tf.shape(bI))
		def at(img,x,y): # img [B,H,W,V] at integer pixels (clipped), one value per (point, view)
			return tf.gather_nd(img,tf.stack([bI,tf.clip_by_value(y,0,opt.outH-1),tf.clip_by_value(x,0,opt.outW-1),vI],-1))
		x0,y0 = tf.floor(X),tf.floor(Y); ax,ay = X-x0,Y-y0; x0,y0 = tf.cast(x0,tf.int32),tf.cast(y0,tf.int32)
		M = (1-ax)*(1-ay)*at(maskLogit,x0,y0)+ax*(1-ay)*at(maskLogit,x0+1,y0)+(1-ax)*ay*at(maskLogit,x0,y0+1)+ax*ay*at(maskLogit,x0+1,y0+1) # bilinear
		D = at(XYZ[...,2*V:],tf.cast(tf.round(X),tf.int32),tf.cast(tf.round(Y),tf.int32)) # nearest: no blending across the mask edge
		inside = tf.cast((X>=0)&(X<=opt.outW-1)&(Y>=0)&(Y<=opt.outH-1),tf.float32)
		other = tf.cast(tf.not_equal(vI,(cIdx//HW)[:,:,None]),tf.float32) # a view is not checked against itself
		sil = inside*tf.nn.softplus(-M)+(1-inside)*float(np.log1p(np.exp(4))) # off the image: as a mask logit of -4 (no gradient)
		free = tf.stop_gradient(tf.cast(M>0,tf.float32))*tf.nn.relu(D-opt.consTol-Z)/opt.consTol
		loss_cons = tf.reduce_sum(cW[:,:,None]*other*(sil+free))/(tf.reduce_sum(cW)*(V-1)+1e-8)
		loss += opt.lambdaCons*loss_cons
	# ------ optimizer ------
	lr_PH = tf.placeholder(tf.float32,shape=[])
	optim = tf.train.AdamOptimizer(learning_rate=lr_PH).minimize(loss)
	if opt.uncHead: optim = tf.group(optim,tf.train.AdamOptimizer(opt.lrUnc).minimize(loss_unc,var_list=[v for v in tf.trainable_variables() if "/uncert/" in v.name]))
	# ------ generate summaries ------
	summaryImage = [util.imageSummary(opt,"image_RGB",inputImage[:,:,:,:3],opt.inH,opt.inW),
					util.imageSummary(opt,"image_depth/pred",((1-newDepth)*tf.cast(tf.equal(collision,1), tf.float32))[:,0,:,:,0:1],opt.H,opt.W),
					util.imageSummary(opt,"image_depth/GT",(1-depthGT)[:,0,:,:,0:1],opt.H,opt.W),
					util.imageSummary(opt,"image_mask/new",tf.sigmoid(newMaskLogit[:,0,:,:,0:1]),opt.H,opt.W),
					util.imageSummary(opt,"image_mask",tf.sigmoid(maskLogit[:,:,:,0:1]),opt.outH,opt.outW),
					util.imageSummary(opt,"image_mask/GT",maskGT[:,0,:,:,0:1],opt.H,opt.W)]
	summaryImage = tf.summary.merge(summaryImage)
	summaryLoss = [tf.summary.scalar("loss_total",loss),
				   tf.summary.scalar("loss_mask",loss_mask),
				   tf.summary.scalar("loss_depth",loss_depth),
				   tf.summary.scalar("loss_CD",loss_CD),
				   tf.summary.scalar("loss_cons",loss_cons),
				   tf.summary.scalar("loss_unc",loss_unc)]
	summaryLoss = tf.summary.merge(summaryLoss)

# load data
print(util.toMagenta("loading dataset..."))
dataloader = data.Loader(opt)
dataloader.loadChunk(opt)

# prepare model saver/summary writer
saver = tf.train.Saver()
summaryWriter = tf.summary.FileWriter("summary_{0}/{1}".format(opt.group,opt.model))

def lrAt(opt,i):
	if not opt.lrCosine: return opt.lr*opt.lrDecay**(i//opt.lrStep)
	t = (i-opt.fromIt)/max(1,opt.toIt-opt.fromIt) # shortcut: restarts the curve on resume (fromIt>0), fine for unbroken runs
	return opt.lr*min(1,(i-opt.fromIt+1)/opt.lrWarmup if opt.lrWarmup else 1)*0.5*(1+np.cos(np.pi*t))
if opt.lrCosine: # self-check: warm-up rises to lr, then the curve falls to ~0
	assert 0<lrAt(opt,opt.fromIt)<=opt.lr and max(lrAt(opt,i) for i in range(opt.fromIt,opt.toIt))<=opt.lr and lrAt(opt,opt.toIt-1)<1e-3*opt.lr
print(util.toYellow("======= TRAINING START ======="))
timeStart = time.time()
# start session
tfConfig = tf.ConfigProto(allow_soft_placement=True)
tfConfig.gpu_options.allow_growth = True
with tf.Session(config=tfConfig) as sess:
	sess.run(tf.global_variables_initializer())
	if opt.fromIt!=0:
		util.restoreModelFromIt(opt,sess,saver,opt.fromIt)
		print(util.toMagenta("resuming from iteration {0}...".format(opt.fromIt)))
	elif opt.load:
		missing = util.restorePartial(opt,sess)
		assert all("uncert" in n or "_power" in n for n in missing),("not in the checkpoint: ",missing) # only a new head (and Adam's step counters)
		if missing: print(util.toMagenta("new, not in {0}: {1} variables".format(opt.load,len(missing))))
		print(util.toMagenta("loading pretrained ({0}) to fine-tune...".format(opt.load)))
		summaryWriter.add_graph(sess.graph)
	print(util.toMagenta("start training..."))

	chunkResumeN,chunkMaxN = opt.fromIt//opt.itPerChunk,opt.toIt//opt.itPerChunk
	# training loop
	for c in range(chunkResumeN,chunkMaxN):
		dataloader.shipChunk()
		dataloader.thread = threading.Thread(target=dataloader.loadChunk,args=[opt])
		dataloader.thread.start()
		for i in range(c*opt.itPerChunk,(c+1)*opt.itPerChunk):
			lr = lrAt(opt,i)
			# make training batch
			batch = data.makeBatch(opt,dataloader,PH)
			batch[lr_PH] = lr
			if opt.lambdaCD>0 and i==opt.fromIt: # self-check: the Chamfer loss matches a KD-tree computation
				p,m,cd = sess.run([P,ml,loss_CD],feed_dict=batch)
				ref = []
				for b,g in enumerate(batch[pointsGT]):
					v = m[b]>0; w = 1/(1+np.exp(-m[b][v]))
					ref.append(opt.weightAcc*(w*cKDTree(g).query(p[b][v])[0]).sum()/w.sum()+opt.weightComp*cKDTree(p[b][v]).query(g)[0].mean())
				assert np.isclose(cd,np.mean(ref),rtol=1e-3),"Chamfer loss {0} vs KD-tree {1}".format(cd,np.mean(ref))
				print(util.toMagenta("Chamfer self-check passed ({0:.4f})".format(cd)))
			if opt.lambdaCons>0 and i==opt.fromIt: # self-check: a point projected into its own view lands on its own pixel and depth
				pr,ci,xr,lcs,l0 = sess.run([proj,cIdx,XYZ,loss_cons,loss],feed_dict=batch)
				src,(y,x) = ci//HW,np.divmod(ci%HW,opt.outW)
				b = np.arange(opt.batchSize)[:,None]
				own = pr[b,np.arange(CON_N)[None],src] # [B,N,3]
				ref = np.stack([xr[b,y,x,src],xr[b,y,x,V+src],xr[b,y,x,2*V+src]],-1)
				err = np.abs(own-ref).max((0,1)); assert err[0]<0.05 and err[1]<0.05 and err[2]<2e-3,err # pixels (float32 at ~128), depth
				print(util.toMagenta("consistency self-check passed: loss_cons {0:.4f}, x lambda = {1:.1f} of total {2:.1f}".format(lcs,opt.lambdaCons*lcs,l0)))
			# run one step
			runList = [optim,loss,loss_depth,loss_mask,loss_CD,loss_cons,loss_unc]
			_,l,ld,lm,lc,lco,lu = sess.run(runList,feed_dict=batch)
			if (i+1)%20==0:
				print(("it. {0}/{1}, lr={2}, loss={4} ({5},{6}), time={3}"+(", CD={0:.4f}".format(lc) if opt.lambdaCD>0 else "")+(", cons={0:.4f}".format(lco) if opt.lambdaCons>0 else "")+(", unc={0:.3f}".format(lu) if opt.uncHead else ""))
					.format(util.toCyan("{0}".format(i+1)),
							opt.toIt,
							util.toYellow("{0:.0e}".format(lr)),
							util.toGreen("{0:.2f}".format(time.time()-timeStart)),
							util.toRed("{0:.2f}".format(l)),
							util.toRed("{0:.2f}".format(ld)),
							util.toRed("{0:.2f}".format(lm))))
			if (i+1)%100==0:
				summaryWriter.add_summary(sess.run(summaryLoss,feed_dict=batch),i+1)
			if (i+1)%500==0:
				summaryWriter.add_summary(sess.run(summaryImage,feed_dict=batch),i+1)
			if (i+1)%2000==0:
				util.saveModel(opt,sess,saver,i+1)
				print(util.toGreen("model saved: {0}/{1}, it.{2}".format(opt.group,opt.model,i+1)))
		dataloader.thread.join()

print(util.toYellow("======= TRAINING DONE ======="))
