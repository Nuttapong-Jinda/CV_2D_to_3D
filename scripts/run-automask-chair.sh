# real-use benchmark with the object chosen automatically (run-automask-dev.sh picked gdino + keep the rembg cut-out inside its box):
# Pix3D chairs, our best model; gtbox (the Pix3D GT bbox) stands in for a box the user draws. Rerun to resume (finished steps are skipped)
# usage (Windows): MSYS_NO_PATHCONV=1 wsl -d Debian -- bash /mnt/d/CV_Proj/3D-point-cloud-generation/scripts/run-automask-chair.sh gdino gtbox
cd /mnt/d/CV_Proj/3D-point-cloud-generation
MM=birefnet-general-fp16
L=resn-128g100k-cd1e7-s1-ft_it10000
A="--group=p1 --arch=resnet --seed=1 --inSize=128x128"
show() { grep --line-buffered -vE "WARNING|deprecat|Instructions for updating|^$" | grep --line-buffered -E "^\{|IoU|saved|Error|Traceback|OOM|done|photos"; }
echo "$(date '+%F %T') code $(cat *.py | sha1sum | cut -c1-12), auto-mask chair benchmark $*" >> results_p1/run_log.txt
for D in "$@"; do
	[ -f data/pix3d_boxes/${D}_chair.json ] || env -u LD_LIBRARY_PATH ~/depth/bin/python -I prepare_boxes.py data/pix3d_download $D chair 2>&1 | show
done
source ~/pcg/bin/activate
export TF_CPP_MIN_LOG_LEVEL=2
for D in "$@"; do
	M=$MM-$D
	[ -f data/pix3d_masks/$M/iou_chair.npy ] || python prepare_masks.py data/pix3d_download $MM chair --boxes=data/pix3d_boxes/${D}_chair.json 2>&1 | show
	[ -f data/pix3d_chair/inputRGB128-$M.npy ] || python -I prepare_pix3d.py data/pix3d_download 128 data/pix3d_masks/$M 2>&1 | show
	[ -f results_p1/metrics_$L-$M-free_2894.npz ] || { python evaluate_metrics.py $A --load=$L --pix3d --masks=$M --savePred --note="rembg $MM cut-out kept inside the $D box" 2>&1 | show
		~/depth/bin/python -I score_aligned.py data/pix3d_download results_p1/pred_$L-${M}_2894.npz | grep -E "free|raw"; }
done
echo "$(date '+%F %T') done auto-mask chair benchmark" >> results_p1/run_log.txt
echo AUTOMASK_CHAIR_DONE
