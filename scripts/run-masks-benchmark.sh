# real-use benchmark (rerun to resume: masks and inputs are skipped once made, TripoSR resumes from its last 100 photos): Pix3D chairs cut out by rembg (birefnet-general-fp16) instead of the GT masks, our best model and TripoSR
# usage (Windows): MSYS_NO_PATHCONV=1 wsl -d Debian -- bash /mnt/d/CV_Proj/3D-point-cloud-generation/scripts/run-masks-benchmark.sh
cd /mnt/d/CV_Proj/3D-point-cloud-generation
source ~/pcg/bin/activate
export TF_CPP_MIN_LOG_LEVEL=2
MM=birefnet-general-fp16
L=resn-128g100k-cd1e7-s1-ft_it10000
A="--group=p1 --arch=resnet --seed=1 --inSize=128x128"
show() { grep --line-buffered -vE "WARNING|deprecat|Instructions for updating|^$" | grep --line-buffered -E "^\{|IoU|saved|Error|Traceback|OOM|done|resuming|^[0-9]+/2894"; }
echo "$(date '+%F %T') code $(cat *.py | sha1sum | cut -c1-12), rembg masks $MM benchmark" >> results_p1/run_log.txt
[ -f data/pix3d_masks/$MM/iou_chair.npy ] || python prepare_masks.py data/pix3d_download $MM chair 2>&1 | show
[ -f data/pix3d_chair/inputRGB128-$MM.npy ] || python -I prepare_pix3d.py data/pix3d_download 128 data/pix3d_masks/$MM 2>&1 | show
python evaluate_metrics.py $A --load=$L --pix3d --masks=$MM --savePred --note="rembg $MM masks instead of Pix3D GT masks" 2>&1 | show
~/depth/bin/python -I score_aligned.py data/pix3d_download results_p1/pred_$L-${MM}_2894.npz
echo OURS_DONE
env -u LD_LIBRARY_PATH ~/depth/bin/python -I eval_triposr.py ~/TripoSR data/pix3d_download --masks=data/pix3d_masks/$MM 2>&1 | show
# torch has its own cuDNN: the TF one on LD_LIBRARY_PATH (from activate) breaks it (CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED)
~/depth/bin/python -I score_aligned.py data/pix3d_download results_p1/pred_triposr-${MM}_2894.npz
echo "$(date '+%F %T') done rembg masks benchmark" >> results_p1/run_log.txt
echo MASKS_EVAL_DONE
