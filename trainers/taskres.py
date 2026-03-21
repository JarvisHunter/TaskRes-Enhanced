'''
Task Residual Tuning
by Tao Yu (yutao666@mail.ustc.edu.cn)
Oct 4, 2022
'''
import os
import os.path as osp
from re import template

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from trainers.imagenet_templates import IMAGENET_TEMPLATES, IMAGENET_TEMPLATES_SELECT


torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.allow_tf32 = True

_tokenizer = _Tokenizer()

CUSTOM_TEMPLATES = {
    "OxfordPets": "a photo of a {}, a type of pet.",
    "OxfordFlowers": "a photo of a {}, a type of flower.",
    "FGVCAircraft": "a photo of a {}, a type of aircraft.",
    "DescribableTextures": "{} texture.",
    "EuroSAT": "a centered satellite photo of {}.",
    "StanfordCars": "a photo of a {}.",
    "Food101": "a photo of {}, a type of food.",
    "SUN397": "a photo of a {}.",
    "Caltech101": "a photo of a {}.",
    "UCF101": "a photo of a person doing {}.",
    "ImageNet": "a photo of a {}.",
    "ImageNetSketch": "a photo of a {}.",
    "ImageNetV2": "a photo of a {}.",
    "ImageNetA": "a photo of a {}.",
    "ImageNetR": "a photo of a {}.",
}

def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict())

    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x

def uncertainty(logits, type, power):
    softmax_fun = nn.Softmax(dim=-1)
    logits = softmax_fun(logits)
    if type == 'entropy':
        entropy = -torch.sum(logits * torch.log2(logits), dim=-1, keepdim=True) / torch.log2(torch.tensor(logits.shape[-1]).float())
        return (entropy * power).exp()
    elif type == 'energy':
        max_values = logits.max(dim=-1, keepdim=True).values
        logits = logits - max_values
        tau = 2
        energy = tau * (torch.log(torch.sum(torch.exp(logits / tau), dim=-1, keepdim=True)) + max_values)
        return 1.0 / (energy ** power)
    elif type == 'max':
        max_values = logits.max(dim=-1, keepdim=True).values
        return 1.0 / (max_values ** power)
    elif type == 'max-min':
        diff = logits.max(dim=-1, keepdim=True).values - logits.min(dim=-1, keepdim=True).values
        return 1.0 / diff ** power
    elif type == 'var':
        variance = torch.std(logits, dim=-1, keepdim=True)
        return variance
    elif type == 'top5':
        top5 = logits.topk(5, dim=-1).values
        confidence = (top5[:, 0] - top5[:, -1]).unsqueeze(-1)
        return 1.0 / (confidence ** power)
    elif type == 'moment':
        mu = torch.mean(logits, dim=-1, keepdim=True)
        sigma = torch.std(logits, dim=-1, keepdim=True)
        normalized_logits = (logits - mu) / sigma
        moment_4 = torch.mean(normalized_logits ** 4, dim=-1, keepdim=True)
        return 1 / ((moment_4 / 250) ** power)
    elif type == 'none':
        return torch.tensor(1.0)
    else:
        raise RuntimeError('Invalid uncertainty type: {}'.format(type))


# MetaNet to extract instance bias
class MetaNet(nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        # LayerNorm on input reduces sensitivity to raw feature magnitude variance
        self.net = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, hidden_features),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_features, out_features)
        )
        # Initialize the final linear layer to near-zero so it starts unbiased
        nn.init.constant_(self.net[3].weight, 0.0)
        nn.init.constant_(self.net[3].bias, 0.0)

    def forward(self, x):
        return self.net(x)


# TaskRes(-Text)
class TaskResLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model, base_text_features):
        super().__init__()
        self.device = clip_model.dtype
        self.alpha = cfg.TRAINER.TaskRes.RESIDUAL_SCALE
        print(">> DCT scale factor: ", self.alpha)
        self.register_buffer("base_text_features", base_text_features)
        self.text_feature_residuals = nn.Parameter(torch.zeros_like(base_text_features))

    def forward(self, scale=1.0):
        if isinstance(scale, torch.Tensor):
            scale = scale.unsqueeze(-1).to(self.base_text_features.dtype)
        return self.base_text_features + (self.alpha * scale) * self.text_feature_residuals   # t + a * scale * x

# # TaskRes-Image
# class TaskResLearner(nn.Module):
#     def __init__(self, cfg, classnames, clip_model, base_text_features):
#         super().__init__()
#         self.device = clip_model.dtype
#         # feat_dim = base_text_features.size(-1)
#         self.alpha = cfg.TRAINER.TaskRes.RESIDUAL_SCALE
#         print(">> DCT scale factor: ", self.alpha)
#         self.register_buffer("base_text_features", base_text_features)
#         self.text_feature_residuals = nn.Parameter(torch.zeros_like(base_text_features[0:1]))

#     def forward(self):
#         # print(self.base_text_features.dtype, self.text_feature_residuals.dtype)
#         return self.base_text_features, self.alpha * self.text_feature_residuals

def _get_base_text_features(cfg, classnames, clip_model, text_encoder):
    device = next(text_encoder.parameters()).device
    if clip_model.dtype == torch.float16:
        text_encoder = text_encoder.cuda()
    
    dataset = cfg.DATASET.NAME

    if dataset == "ImageNet":
        TEMPLATES = IMAGENET_TEMPLATES_SELECT
    else:
        TEMPLATES = []
    TEMPLATES += [CUSTOM_TEMPLATES[dataset]]

    with torch.no_grad():
        text_embeddings = []
        for text in classnames:
            tokens = clip.tokenize([template.format(text) for template in TEMPLATES])  # tokenized prompts are indices
            embeddings = clip_model.token_embedding(tokens).type(clip_model.dtype)
            if clip_model.dtype == torch.float16:
                text_embeddings.append(text_encoder(embeddings.cuda(), tokens.cuda()))  # not support float16 on cpu
            else:
                text_embeddings.append(text_encoder(embeddings.cuda(), tokens.cuda()))
    text_embeddings = torch.stack(text_embeddings).mean(1)
    text_encoder = text_encoder.to(device)
    return text_embeddings.to(device)

def _get_enhanced_base_text_features(cfg, classnames, clip_model, text_encoder, pretraiend_model):
    device = next(text_encoder.parameters()).device
    if clip_model.dtype == torch.float16:
        text_encoder = text_encoder.cuda()

        pretrained_text_projection = torch.load(pretraiend_model)

        state_dict = text_encoder.state_dict()
        state_dict['text_projection'] = pretrained_text_projection['state_dict']['weight'].t()
        text_encoder.load_state_dict(state_dict)
        print(">> Pretrained text encoder loaded!")
        params = pretrained_text_projection['state_dict']['weight'].size(0) * \
            pretrained_text_projection['state_dict']['weight'].size(1)
        print(">> Text projection parameters: ", params)
        print(pretrained_text_projection['state_dict'].keys())
    
    dataset = cfg.DATASET.NAME
    if dataset == "ImageNet":
        TEMPLATES = IMAGENET_TEMPLATES_SELECT
    else:
        TEMPLATES = []
    TEMPLATES += [CUSTOM_TEMPLATES[dataset]]

    with torch.no_grad():
        text_embeddings = []
        for text in classnames:
            tokens = clip.tokenize([template.format(text) for template in TEMPLATES])  # tokenized prompts are indices
            embeddings = clip_model.token_embedding(tokens).type(clip_model.dtype)
            if clip_model.dtype == torch.float16:
                text_embeddings.append(text_encoder(embeddings.cuda(), tokens.cuda()))  # not support float16 on cpu
            else:
                text_embeddings.append(text_encoder(embeddings.cuda(), tokens.cuda()))
    text_embeddings = torch.stack(text_embeddings).mean(1)
    text_encoder = text_encoder.to(device)
    return text_embeddings.to(device)

# TaskRes by Tao Yu, Oct 4, 2022
class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.image_encoder = clip_model.visual
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype   # float16
        text_encoder = TextEncoder(clip_model)
        if cfg.TRAINER.TaskRes.ENHANCED_BASE == "none":
            print(">> Use regular base!")
            base_text_features = _get_base_text_features(cfg, classnames, clip_model, text_encoder)
        else:
            print(">> Use enhanced base!")
            base_text_features = _get_enhanced_base_text_features(
                cfg, classnames, clip_model, text_encoder, cfg.TRAINER.TaskRes.ENHANCED_BASE)

        self.prompt_learner = TaskResLearner(cfg, classnames, clip_model, base_text_features)
        self.uncertainty_type = getattr(cfg.TRAINER.TaskRes, 'UNCERTAINTY_TYPE', 'moment')
        self.uncertainty_power = getattr(cfg.TRAINER.TaskRes, 'UNCERTAINTY_POWER', 0.4)
        print(f">> Uncertainty type: {self.uncertainty_type}, power: {self.uncertainty_power}")

        # MetaNet hyperparams
        self.beta = getattr(cfg.TRAINER.TaskRes, 'BETA', 0.5)
        print(f">> MetaNet instance bias scale (beta): {self.beta}")

        # Decoupled learnable gate for instance bias — independent from uncertainty scale.
        # Initialized to 0 so the gate starts at sigmoid(0)=0.5, a neutral non-zero start.
        self.meta_net_gate = nn.Parameter(torch.zeros(1))
        
        # MetaNet takes image features (e.g., 512) and outputs instance bias per class
        embed_dim = clip_model.visual.output_dim
        num_classes = len(classnames)
        self.meta_net = MetaNet(embed_dim, embed_dim // 4, num_classes).to(self.dtype)

        # Flag to enable/disable MetaNet injection during forward pass.
        # Set to False in Stage 1 (residual-only training) and True in Stage 2.
        self.use_meta_net = True


    def forward(self, image):
        try:
            image_features_raw = self.image_encoder(image.type(self.dtype))
        except:
            image_features_raw = self.image_encoder(image.float())

        image_features = image_features_raw / image_features_raw.norm(dim=-1, keepdim=True)
        logit_scale = self.logit_scale.exp()

        # Compute base logits (no residual) to derive uncertainty scale
        with torch.no_grad():
            base_text_features = self.prompt_learner.base_text_features
            base_text_features_norm = base_text_features / base_text_features.norm(dim=-1, keepdim=True)
            logits_base = (logit_scale * image_features @ base_text_features_norm.t()).float()
            scale = uncertainty(logits_base, self.uncertainty_type, self.uncertainty_power)

        # TaskRes-Text: residual is weighted by uncertainty-derived scale
        text_features = self.prompt_learner(scale)

        # # TaskRes-Image
        # text_features, image_res = self.prompt_learner()
        # image_features += image_res

        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        if text_features.dim() == 3:
            # text_features is [batch_size, num_classes, feature_dim]
            logits = logit_scale * (image_features.unsqueeze(1) * text_features).sum(dim=-1)
        else:
            logits = logit_scale * image_features @ text_features.t()

        # Add MetaNet instance bias (only when use_meta_net is enabled — Stage 2+)
        if self.use_meta_net:
            # MetaNet input: LayerNorm inside MetaNet handles scale — raw features preserve magnitude context
            instance_bias = self.meta_net(image_features_raw)  # [batch_size, num_classes]

            # Soft/hybrid gate: uncertainty nudges the gate via log(scale), but doesn't dominate.
            # meta_net_gate (learned baseline) + log(scale) (per-image uncertainty signal).
            # Clamped to [-3, 3] to guard against log instability when scale → 0 or → ∞.
            if isinstance(scale, torch.Tensor):
                log_scale = scale.to(instance_bias.dtype).log().clamp(-3, 3)  # [B, 1]
            else:
                log_scale = torch.tensor(0.0, device=instance_bias.device, dtype=instance_bias.dtype)
            instance_gate = torch.sigmoid(self.meta_net_gate + log_scale)  # [B, 1] broadcast
            instance_bias = instance_bias * (self.beta * instance_gate)
            logits = logits + instance_bias

        return logits

@TRAINER_REGISTRY.register()
class TaskRes(TrainerX):
    """Context Optimization (TaskRes).

    Task Residual for Tuning Vision-Language Models
    https://arxiv.org/abs/2211.10277
    """

    def check_cfg(self, cfg):
        assert cfg.TRAINER.TaskRes.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        
        if cfg.TRAINER.TaskRes.PREC == "fp32" or cfg.TRAINER.TaskRes.PREC == "amp":
            # CLIP's default precision is fp16
            clip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        print("Turning off gradients in both the image and the text encoder")
        for name, param in self.model.named_parameters():
            if "prompt_learner" not in name and "meta_net" not in name and "meta_net_gate" not in name:
                param.requires_grad_(False)
            else:
                print("Trainable:", name)

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model.prompt_learner, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        self.model = self.model.float()

        # Read two-stage training config
        self.stage1_epochs = getattr(cfg.TRAINER.TaskRes, 'STAGE1_EPOCHS', 200)
        self.stage2_epochs = getattr(cfg.TRAINER.TaskRes, 'STAGE2_EPOCHS', 20)
        print(f">> Two-stage training: Stage 1 = {self.stage1_epochs} epochs (residual only), "
              f"Stage 2 = {self.stage2_epochs} epochs (with MetaNet)")

        base_lr = cfg.OPTIM.LR
        meta_lr_mult = getattr(cfg.TRAINER.TaskRes, 'META_LR_MULT', 5.0)

        # Stage 1 optimizer: only task residual parameters
        self.optim_stage1 = torch.optim.Adam(
            self.model.prompt_learner.parameters(),
            lr=base_lr,
            weight_decay=cfg.OPTIM.WEIGHT_DECAY,
        )
        self.sched_stage1 = build_lr_scheduler(self.optim_stage1, cfg.OPTIM)

        # Stage 2 optimizer: task residual + MetaNet (higher LR for MetaNet)
        meta_net_params = (
            list(self.model.meta_net.parameters()) +
            [self.model.meta_net_gate]
        )
        self.optim_stage2 = torch.optim.Adam(
            [
                {"params": self.model.prompt_learner.parameters(), "lr": base_lr},
                {"params": meta_net_params,                         "lr": base_lr * meta_lr_mult},
            ],
            weight_decay=cfg.OPTIM.WEIGHT_DECAY,
        )
        self.sched_stage2 = build_lr_scheduler(self.optim_stage2, cfg.OPTIM)

        # Default to stage1 optimizer so that Dassl's trainer machinery works
        self.optim = self.optim_stage1
        self.sched = self.sched_stage1
        self.register_model("prompt_learner", self.model.prompt_learner, self.optim, self.sched)
        self.register_model("meta_net", self.model.meta_net, self.optim_stage2, self.sched_stage2)

        self.scaler = GradScaler() if cfg.TRAINER.TaskRes.PREC == "amp" else None

        # Note that multi-gpu training could be slow because CLIP's size is
        # big, which slows down the copy operation in DataParallel
        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

    def _get_meta_model(self):
        """Return the unwrapped model (handles DataParallel)."""
        return self.model.module if hasattr(self.model, 'module') else self.model

    def _set_stage(self, stage):
        """Switch between Stage 1 (residual only) and Stage 2 (with MetaNet)."""
        meta_model = self._get_meta_model()
        if stage == 1:
            print("\n" + "="*60)
            print(">> STAGE 1: Training task residuals only (MetaNet frozen)")
            print("="*60)
            meta_model.use_meta_net = False
            # Freeze MetaNet parameters
            for param in meta_model.meta_net.parameters():
                param.requires_grad_(False)
            meta_model.meta_net_gate.requires_grad_(False)
            # Activate task residual parameters
            for param in meta_model.prompt_learner.parameters():
                param.requires_grad_(True)
            self.optim = self.optim_stage1
            self.sched = self.sched_stage1
        elif stage == 2:
            print("\n" + "="*60)
            print(">> STAGE 2: Training with MetaNet active")
            print("="*60)
            meta_model.use_meta_net = True
            # Unfreeze MetaNet parameters
            for param in meta_model.meta_net.parameters():
                param.requires_grad_(True)
            meta_model.meta_net_gate.requires_grad_(True)
            # Keep task residual parameters trainable
            for param in meta_model.prompt_learner.parameters():
                param.requires_grad_(True)
            self.optim = self.optim_stage2
            self.sched = self.sched_stage2

    def train(self):
        """Two-stage training: Stage 1 (residual only) then Stage 2 (with MetaNet)."""
        # ---- Stage 1: task residuals only ----
        self._set_stage(1)
        self.start_epoch = 0
        self.max_epoch = self.stage1_epochs
        self.before_train()
        for self.epoch in range(self.start_epoch, self.max_epoch):
            self.before_epoch()
            self.run_epoch()
            self.after_epoch()
            
        print("Finish Stage 1")
        # ---- Stage 2: enable MetaNet ----
        self._set_stage(2)
        # Reset epoch counter and run for stage2_epochs more epochs
        self.start_epoch = 0
        self.max_epoch = self.stage2_epochs
        for self.epoch in range(self.start_epoch, self.max_epoch):
            self.before_epoch()
            self.run_epoch()
            self.after_epoch()
            
        self.after_train() 

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

        meta_model = self._get_meta_model()
        use_meta = meta_model.use_meta_net

        # L2 regularization weight on MetaNet outputs (only relevant in Stage 2)
        meta_reg = getattr(self.cfg.TRAINER.TaskRes, 'META_REG', 1e-4)

        prec = self.cfg.TRAINER.TaskRes.PREC
        if prec == "amp":
            with autocast():
                output = self.model(image)
                loss = F.cross_entropy(output, label)
            if use_meta:
                with torch.no_grad():
                    try:
                        img_raw = self.model.image_encoder(image.float())
                    except AttributeError:
                        img_raw = meta_model.image_encoder(image.float())
                meta_out = meta_model.meta_net(img_raw)
                loss = loss + meta_reg * meta_out.pow(2).mean()
            self.optim.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            output = self.model(image)
            loss = F.cross_entropy(output, label)
            if use_meta:
                # L2 regularization: penalize large MetaNet outputs to avoid few-shot overfitting
                try:
                    img_raw = meta_model.image_encoder(image.type(meta_model.dtype))
                except Exception:
                    img_raw = meta_model.image_encoder(image.float())
                meta_out = meta_model.meta_net(img_raw)
                loss = loss + meta_reg * meta_out.pow(2).mean()
            self.model_backward_and_update(loss)

        loss_summary = {
            "loss": loss.item(),
            "acc": compute_accuracy(output, label)[0].item(),
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()

        # By default, the best model is loaded
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]

            if self.cfg.DATASET.NAME == 'ImageNetA' or self.cfg.DATASET.NAME == 'ImageNetR':
                if self.cfg.DATASET.NAME == 'ImageNetA':
                    from .imagenet_a_r_indexes_v2 import find_imagenet_a_indexes as find_indexes
                else:
                    from .imagenet_a_r_indexes_v2 import find_imagenet_r_indexes as find_indexes
                imageneta_indexes = find_indexes()
                state_dict['base_text_features'] = state_dict['base_text_features'][imageneta_indexes]
                state_dict['text_feature_residuals'] = state_dict['text_feature_residuals'][imageneta_indexes]

            epoch = checkpoint["epoch"]

            # Ignore fixed token vectors
            if "token_prefix" in state_dict:
                del state_dict["token_prefix"]

            if "token_suffix" in state_dict:
                del state_dict["token_suffix"]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            # set strict=False
            self._models[name].load_state_dict(state_dict, strict=False)
