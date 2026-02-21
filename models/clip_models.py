import sys
sys.path.append('/home/fahimul/Documents/Research/CVGL_D1/LAVIS')

import torch
import torch.nn as nn
import torchvision.models as models
# from transformers import CLIPModel
from transformers import CLIPVisionModelWithProjection, CLIPTextModelWithProjection
from attributes import Configuration as hypm
# from lavis.models.blip2_models.blip2_qformer import Blip2Qformer
from peft import LoraConfig, get_peft_model

# HuggingFace CLIP
def getClipVisionModel():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if(hypm.v_use_adapter):
        model_v = CLIPVisionModelWithProjection.from_pretrained(hypm.v_pretrain_weight).to(hypm.device)
        if(hypm.use_ptrain_adapter):
            model_v.load_adapter(hypm.v_adapter_id, is_trainable=True)
        else:
            config_lora = LoraConfig(
                r=16,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.1,
                bias="none",
                modules_to_save=["classifier"],
            )
            model_v.add_adapter(adapter_name="lora_adapter", adapter_config=config_lora)

    else:
        model_v = CLIPVisionModelWithProjection.from_pretrained(hypm.v_pretrain_weight).to(hypm.device)
        # print(f'Model Device:{model_v.device}')
        for param in model_v.parameters():
            param.requires_grad = False

    return model_v


# HuggingFace CLIP
def getClipTextModel():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if(hypm.v_use_adapter):
        model_t = CLIPTextModelWithProjection.from_pretrained(hypm.t_pretrain_weight).to(hypm.device)
        if(hypm.use_ptrain_adapter):
            model_t.load_adapter(hypm.t_adapter_id, is_trainable=True)
        else:
            config_lora = LoraConfig(
                r=16,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.1,
                bias="none",
                modules_to_save=["classifier"],
            )
            model_t.add_adapter(adapter_name="lora_adapter", adapter_config=config_lora)

    else:
        model_t = CLIPTextModelWithProjection.from_pretrained(hypm.t_pretrain_weight).to(hypm.device)
        # print(f'Model Device:{model_t.device}')
        for param in model_t.parameters():
            param.requires_grad = False

    return model_t

