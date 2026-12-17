import socket

from .._base_.datasets.Trav import *

""" Settings for network, this would be different for each kind of model"""
C.use_wandb = True
C.device = 'cuda:0'  # First visible GPU
C.backbone = "DFormerTrav-Base"

# Override the checkpoint tree for a particular machine or run.
checkpoint_root = os.getenv("DFORMER_CHECKPOINT_ROOT")
if not checkpoint_root:
    if socket.gethostname() == "promaxgb10-aa7e":
        checkpoint_root = "/mnt/nas/checkpoints/DFormer/checkpoints"
        if not osp.isdir(checkpoint_root):
            raise FileNotFoundError(f"NAS checkpoint directory unavailable: {checkpoint_root}")
    else:
        checkpoint_root = osp.join(osp.dirname(__file__), "..", "..", "checkpoints")

trav_dir = osp.abspath(osp.join(osp.expanduser(checkpoint_root), "trained", "trav"))
C.pretrained_model = osp.join(
    trav_dir, "DFormerTrav-Base_20250807-222159", "epoch-20_miou_80.03.pt"
)
C.decoder = "ham"
C.num_classes = 2
C.decoder_embed_dim = 512
C.optimizer = "AdamW"

"""Train Config"""
C.lr = 6e-5
C.lr_power = 0.9
C.momentum = 0.9
C.weight_decay = 0.01
C.shots = 5
C.batch_size = 2  # 3 is totally fine for FSS if memory allows
C.epochs = 100
C.episodes_per_epoch = 100
C.num_workers = 8
C.train_scale_array = [0.5, 0.75, 1, 1.25, 1.5, 1.75]
C.warm_up_epoch = 5
C.fix_bias = True
C.bn_eps = 1e-3
C.bn_momentum = 0.1
C.drop_path_rate = 0.1
C.aux_rate = 0
C.temperature = 1
C.alpha = 0.5

"""Eval Config"""
C.eval_iter = 25
C.eval_iterations = 1000
C.eval_stride_rate = 2 / 3
C.eval_scale_array = [1]  # [0.75, 1, 1.25] #
C.eval_flip = True  # False #
C.eval_crop_size = [480, 640]  # [height weight]

"""Store Config"""
C.checkpoint_start_epoch = 250
C.checkpoint_step = 10

"""Path Config"""
C.log_dir = osp.join(trav_dir, C.backbone)
C.log_dir = C.log_dir+'_'+time.strftime('%Y%m%d-%H%M%S', time.localtime()).replace(' ','_')
C.tb_dir = osp.abspath(osp.join(C.log_dir, "tb"))
C.save_dir = 'output/inferred_masks'
C.log_dir_link = C.log_dir
C.checkpoint_dir = osp.abspath(
    osp.join(C.log_dir, "checkpoint")
)  #'/mnt/sda/repos/2023_RGBX/pretrained/'#osp.abspath(osp.join(C.log_dir, "checkpoint"))
if not os.path.exists(config.log_dir):
    os.makedirs(config.log_dir, exist_ok=True)
exp_time = time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())
C.log_file = C.log_dir + "/log_" + exp_time + ".log"
C.link_log_file = C.log_file + "/log_last.log"
C.val_log_file = C.log_dir + "/val_" + exp_time + ".log"
C.link_val_log_file = C.log_dir + "/val_last.log"
