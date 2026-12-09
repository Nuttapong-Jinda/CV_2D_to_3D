import numpy as np
import argparse,os
import scipy.linalg
import tensorflow as tf
import util

def set(training):

	# parse input arguments
	parser = argparse.ArgumentParser()
	parser.add_argument("--category",				default="03001627",	help="category ID number")
	parser.add_argument("--group",					default="0",		help="name for group")
	parser.add_argument("--model",					default="test",		help="name for model instance")
	parser.add_argument("--load",					default=None,		help="load trained model to fine-tune/evaluate")
	parser.add_argument("--std",		type=float,	default=0.1,		help="initialization standard deviation")
	parser.add_argument("--outViewN",	type=int,	default=8,			help="number of fixed views (output)")
	parser.add_argument("--inSize",					default="64x64",	help="resolution of encoder input")
	parser.add_argument("--outSize",				default="128x128",	help="resolution of decoder output")
	parser.add_argument("--predSize",				default="128x128",	help="resolution of prediction")
	parser.add_argument("--upscale",	type=int,	default=5,			help="upscaling factor for rendering")
	parser.add_argument("--novelN",		type=int,	default=5,			help="number of novel views simultaneously")
	parser.add_argument("--arch",					default=None)
	parser.add_argument("--seed",		type=int,	default=None,		help="random seed for weights and data order (default: unseeded)")
	parser.add_argument("--inputDepth",	action="store_true",			help="add depth and mask input channels (precomputed by depth_input.py)")
	parser.add_argument("--halve128",	action="store_true",			help="with --inSize=64x64: the 128 px inputs (R2N2 / Pix3D gray) halved, not the authors' 64 px renders (ablation: resolution only)")
	parser.add_argument("--uncHead",	action="store_true",			help="(resnet) extra head: each point's expected distance to the surface, learned by train.py (needs --lambdaCD) without changing the cloud; evaluate_metrics.py --filter=unc:<max distance>")
	if training: # training
		parser.add_argument("--batchSize",	type=int,	default=20,			help="batch size for training")
		parser.add_argument("--chunkSize",	type=int,	default=100,		help="data chunk size to load")
		parser.add_argument("--itPerChunk",	type=int,	default=50,			help="training iterations per chunk")
		parser.add_argument("--lr",			type=float,	default=1e-4,		help="base learning rate (AE)")
		parser.add_argument("--lrDecay",	type=float,	default=1.0,		help="learning rate decay multiplier")
		parser.add_argument("--lrStep",		type=int,	default=20000,		help="learning rate decay step size")
		parser.add_argument("--lrCosine",	action="store_true",			help="cosine decay from lr to 0 over fromIt..toIt of this run (instead of lrDecay/lrStep)")
		parser.add_argument("--lrWarmup",	type=int,	default=0,			help="with --lrCosine: linear warm-up over the first N iterations")
		parser.add_argument("--lambdaDepth",type=float,	default=1.0,		help="loss weight factor (depth)")
		parser.add_argument("--lambdaCD",	type=float,	default=0.0,		help="loss weight factor (3D Chamfer vs GT points from prepare_points.py, train.py only; 0 = off)")
		parser.add_argument("--weightAcc",	type=float,	default=1.0,		help="extra weight on the Chamfer pred->GT term (points off the surface, i.e. haze)")
		parser.add_argument("--weightComp",	type=float,	default=1.0,		help="extra weight on the Chamfer GT->pred term (missing parts, e.g. thin legs)")
		parser.add_argument("--augment",	action="store_true",			help="photo-like input augmentation (data.augment): colour, blur, noise, eroded edges; the chair does not move")
		parser.add_argument("--augmentStyle",type=float,	default=0.0,		help="with --augment: share of inputs given a look renders never have (data.style: line drawing, grayscale, washed out, light gradient)")
		parser.add_argument("--inputWide",	action="store_true",			help="half the encoder inputs from data/<cat>_inputRGB128wide (render_inputs.py: elevation -5..50 deg, perspective), half the R2N2 renders")
		parser.add_argument("--cdNoMaskGrad",action="store_true",			help="the Chamfer loss may move points but not hide them via the mask logit")
		parser.add_argument("--lambdaCons",	type=float,	default=0.0,		help="loss weight factor (8-view consistency, no GT: a point from one view must be inside the other views' masks and not in front of their surfaces; 0 = off)")
		parser.add_argument("--lrUnc",		type=float,	default=1e-3,		help="with --uncHead: learning rate of the head (its own optimizer: a new head at the finetune lr 1e-5 would barely move)")
		parser.add_argument("--thinW",		type=float,	default=1.0,		help="train.py: mask-loss weight of the GT mask's thin parts (legs); 1 = off")
		parser.add_argument("--thinK",		type=int,	default=7,			help="with --thinW: thin = GT mask pixels gone after a thinK x thinK opening (at predSize)")
		parser.add_argument("--consTol",	type=float,	default=0.02,		help="with --lambdaCons: depth tolerance in object units before a point counts as in front of another view's surface")
		parser.add_argument("--fromIt",		type=int,	default=0,			help="resume training from iteration number")
		parser.add_argument("--toIt",		type=int,	default=100000,		help="run training to iteration number")
	else: # evaluation
		parser.add_argument("--batchSize",	type=int,	default=1,		help="batch size for evaluation")
	opt = parser.parse_args()

	# these stay fixed
	opt.sampleN = 100
	opt.renderDepth = 1.0
	opt.BNepsilon = 1e-5
	opt.BNdecay = 0.999
	opt.inputViewN = 24
	# ------ below automatically set ------
	opt.training = training
	opt.inH,opt.inW = [int(x) for x in opt.inSize.split("x")]
	opt.inC = 5 if opt.inputDepth else 3 # RGB (+ depth, mask)
	opt.outH,opt.outW = [int(x) for x in opt.outSize.split("x")]
	opt.H,opt.W = [int(x) for x in opt.predSize.split("x")]
	opt.visBlockSize = int(np.floor(np.sqrt(opt.batchSize)))
	opt.Khom3Dto2D = np.array([[opt.W,0 ,0,opt.W/2],
							   [0,-opt.H,0,opt.H/2],
							   [0,0,-1,0],
							   [0,0, 0,1]],dtype=np.float32)
	opt.Khom2Dto3D = np.array([[opt.outW,0 ,0,opt.outW/2],
							   [0,-opt.outH,0,opt.outH/2],
							   [0,0,-1,0],
							   [0,0, 0,1]],dtype=np.float32)
	opt.fuseTrans = np.load("data/trans_fuse{0}.npy".format(opt.outViewN))

	print("({0}) {1}".format(
		util.toGreen("{0}".format(opt.group)),
		util.toGreen("{0}".format(opt.model))))
	print("------------------------------------------")
	print("batch size: {0}, category: {1}".format(
		util.toYellow("{0}".format(opt.batchSize)),
		util.toYellow("{0}".format(opt.category))))
	print("size: {0}x{1}(in), {2}x{3}(out), {4}x{5}(pred)".format(
		util.toYellow("{0}".format(opt.inH)),
		util.toYellow("{0}".format(opt.inW)),
		util.toYellow("{0}".format(opt.outH)),
		util.toYellow("{0}".format(opt.outW)),
		util.toYellow("{0}".format(opt.H)),
		util.toYellow("{0}".format(opt.W))))
	if training:
		print("learning rate: {0} (decay: {1}, step size: {2})".format(
			util.toYellow("{0:.2e}".format(opt.lr)),
			util.toYellow("{0}".format(opt.lrDecay)),
			util.toYellow("{0}".format(opt.lrStep))))
		print("depth loss weight: {0}".format(
			util.toYellow("{0}".format(opt.lambdaDepth))))
	print("viewN: {0}(out), upscale: {1}, novelN: {2}".format(
		util.toYellow("{0}".format(opt.outViewN)),
		util.toYellow("{0}".format(opt.upscale)),
		util.toYellow("{0}".format(opt.novelN))))
	print("------------------------------------------")
	if training:
		print(util.toMagenta("training model ({0}) {1}...".format(opt.group,opt.model)))

	return opt
