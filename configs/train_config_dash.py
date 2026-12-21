from torch import optim

from datasets.coco import CocoDetection
from transforms import presets
from optimizer import param_dict

# Warm-start DAS-DETR from a converged Salience-DETR checkpoint: the shared backbone,
# neck, encoder and decoder keep their pretrained weights while the DASH-only modules
# are unfrozen progressively, stage by stage.
num_epochs = 12
batch_size = 2
num_workers = 4
pin_memory = True
print_freq = 50
starting_epoch = 0
max_norm = 0.1

output_dir = None
find_unused_parameters = False

# Progressive unfreezing: (starting_epoch, stage). Stages are defined by
# SalienceDETR.set_train_stage and are cumulative, each one adding modules to the
# previous set. Parameters frozen at construction time (the ResNet stem selected by
# `freeze_indices`) stay frozen in every stage.
#   dark_aware  - only the new DASH modules (light encoder, salience predictor,
#                 query refinement); everything inherited from the checkpoint is frozen
#   salience    - additionally the level-fusion weights `transformer.alpha`
#   heads       - additionally the encoder prediction heads, decoder and query embedding
#   no_backbone - everything except the backbone
#   all         - the full model
train_stage_schedule = [
    (0, "dark_aware"),
    (2, "salience"),
    (4, "heads"),
    (7, "no_backbone"),
    (11, "all"),
]

coco_path = "/home/hieutb/NVDat/Dataset/Blur"
train_transform = presets.detr
train_dataset = CocoDetection(
    img_folder=f"{coco_path}/train2017",
    ann_file=f"{coco_path}/annotations/instances_train2017.json",
    transforms=train_transform,
    train=True,
)
test_dataset = CocoDetection(
    img_folder=f"{coco_path}/val2017",
    ann_file=f"{coco_path}/annotations/instances_val2017.json",
    transforms=None,
)

model_path = "configs/salience_detr/das_detr_resnet18_800_1333.py"

# Point this at the trained Salience-DETR ".pth" weight to fine-tune from, for example:
# checkpoints/salience_detr_resnet18_800_1333/train/<run>/best_ap.pth
# NOTE: pointing it at a *directory* resumes a DASH-DETR run instead (optimizer state
# included), which is not what the schedule above is meant for.
resume_from_checkpoint = "/home/hieutb/NVDat/CV/DAS-DETR/checkpoints/salience_detr_resnet18_800_1333/train/2026-09-18-22_44_31/best_ap50.pth"

# Salience-DETR's mask predictor became the objectness branch of the dark-aware
# predictor, so its weights are reused instead of being randomly re-initialized.
checkpoint_key_remap = [(
    "transformer.enc_mask_predictor.",
    "transformer.enc_mask_predictor.objectness_branch.",
)]

# Lower than a from-scratch run, since most of the model is already converged.
learning_rate = 5e-5
optimizer = optim.AdamW(lr=learning_rate, weight_decay=1e-4, betas=(0.9, 0.999))
lr_scheduler = optim.lr_scheduler.MultiStepLR(milestones=[13], gamma=0.1)

# The randomly initialized DASH modules get a 10x learning rate to catch up with the
# pretrained weights; everything else keeps the base schedule.
param_dicts = param_dict.finetune_dash_from_salience(
    lr=learning_rate, new_module_lr_mult=10.0
)
