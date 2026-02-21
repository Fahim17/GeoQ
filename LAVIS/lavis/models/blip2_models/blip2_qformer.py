"""
 Copyright (c) 2023, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""
import logging

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda.amp import autocast as autocast
from torch.nn import functional as F

from lavis.common.registry import registry
from lavis.models.base_model import all_gather_with_grad, concat_all_gather
from lavis.models.blip2_models.blip2 import (
    Blip2Base,
    compute_sim_matrix,
    disabled_train,
)
from lavis.models.blip_models.blip_outputs import BlipOutput, BlipOutputFeatures

# from models.clip_models import getClipVisionModel
from transformers import CLIPVisionModelWithProjection, CLIPTextModelWithProjection, AutoTokenizer
from peft import LoraConfig, get_peft_model

# -------------------------------Custom Code-------------------------------------------
# two images and text for input. angle added with query.
# class angle_embedder(nn.Module):
#     def __init__(self, input_dim=1408*2, hidden_dim=768, output_dim=768):
#         super().__init__()
#         self.linear1 = nn.Linear(input_dim, hidden_dim)
#         self.linear2 = nn.Linear(hidden_dim, hidden_dim)
#         self.linear3 = nn.Linear(hidden_dim, 2)
#         self.linear4 = nn.Linear(3, output_dim)
#         self.activation = nn.ReLU()


#     def forward(self, x1, x2):
#         x1 = x1[:, 0, :]
#         x2 = x2[:, 0, :]

#         x = torch.cat([x1, x2], dim=1)  # (B, 64, 1408)

#         x = self.activation(self.linear1(x))  # (B, 64, 768)
#         x = self.activation(self.linear2(x))  # (B, 64, 768)
#         x = self.linear3(x)

#         angles = torch.atan2(x[:, 0], x[:, 1]).unsqueeze(1)  # Shape: (8, 1)
#         x = torch.cat([x, angles], dim=1)  # Shape: (8, 3)
#         x = self.linear4(x)


#         return x.unsqueeze(dim=1) 
# --------------------------------------------------------------------------------
# angle input in bert instead of text input, two image input, 
class angle_embedder(nn.Module):
    def __init__(self, input_dim=1408*2, hidden_dim=768, output_dim=768):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.linear3 = nn.Linear(hidden_dim, 2)
        self.linear4 = nn.Linear(3, output_dim)
        self.activation = nn.ReLU()


    def forward(self, x1, x2):
        # x1 = x1[:, 0, :]
        # x2 = x2[:, 0, :]
  
        x = torch.cat([x1, x2], dim=2)  # (B, 64, 1408)


        x = self.activation(self.linear1(x))  # (B, 64, 768)
        x = self.activation(self.linear2(x))  # (B, 64, 768)
        sinxcosx = self.linear3(x)
        angles = torch.atan2(sinxcosx[:,:, 0], sinxcosx[:,:, 1]).unsqueeze(2)  # Shape: (8, 1)
        x = torch.cat([sinxcosx, angles], dim=2)  # Shape: (8, 3)
        x = self.linear4(x)

        return x, sinxcosx
# --------------------------------------------------------------------------------
# input for 2 images
#testing for without angle_embed
class EmbedBalancerQ(nn.Module):
    def __init__(self, input_dim=1408):
        super().__init__()
        # self.proj2 = nn.Linear(input_dim, 768)               # Project feature dim
        # self.proj1 = nn.Linear(257, 225)               # Project feature dim

        self.proj = nn.Linear(input_dim, 768)               # Project feature dim
        # self.pool = nn.Linear(257, 32, bias=False)     # Learnable sequence compression
        # self.dimreducer1 = nn.Linear(32, 1)
        # self.dimreducer2 = nn.Linear(1536, 768)
        # self.activation = nn.ReLU()



    def forward(self, x1):
        #---------------------------------------------------
        # x1 = self.proj(x1)              # (B, 257, 768)
        # x1 = x1.transpose(1, 2)         # (B, 768, 257)
        # x1 = self.pool(x1)              # (B, 768, 32)
        # x1 = x1.transpose(1, 2)         # (B, 32, 768)

        # x = torch.cat([x1, x2], dim=2)  # (B, 32, 1536)
        # x = x.transpose(1, 2)           # (B, 1536, 32)
        # x = self.dimreducer1(x)         # (B, 1536, 1)
        # x = x.transpose(1, 2)           # (B, 1, 1536)
        # x = torch.squeeze(x)            # (B, 1536)
        # x = self.dimreducer2(x)         # (B, 768)
        #---------------------------------------------------
        x = self.proj(x1)             # (B, 32, 768)
        #---------------------------------------------------
        # x = self.proj2(x1)              # (B, 257, 768)
        # x = x.transpose(1, 2)         # (B, 768, 257)
        # x = self.proj1(x)              # (B, 768, 225)
        # x = x.transpose(1, 2)         # (B, 225, 768)

        return x

# --------------------------------------------------------------------------------


@registry.register_model("blip2")
@registry.register_model("blip2_feature_extractor")
class Blip2Qformer(Blip2Base):
    """
    BLIP2 first-stage model with Q-former and ViT.
    Supported model types:
        - pretrained: pretrained model with vit-g
        - pretrain_vitL: pretrained model with vit-large
        - coco: fintuned model on coco
    Usage:
        >>> from lavis.models import load_model
        >>> model = load_model("blip2", "pretrain")
    """

    PRETRAINED_MODEL_CONFIG_DICT = {
        "pretrain": "configs/models/blip2/blip2_pretrain.yaml",
        "pretrain_vitL": "configs/models/blip2/blip2_pretrain_vitL.yaml",
        "coco": "configs/models/blip2/blip2_coco.yaml",
    }

    def __init__(
        self,
        vit_model="clip_L",
        img_size=224,
        drop_path_rate=0,
        use_grad_checkpoint=False,
        vit_precision="fp16",
        freeze_vit=True,
        num_query_token=32,
        cross_attention_freq=2,
        embed_dim=256,
        max_txt_len=32,
    ):
        super().__init__()

        self.tokenizer = self.init_tokenizer()

        self.visual_encoder, self.ln_vision = self.init_vision_encoder(
            vit_model, img_size, drop_path_rate, use_grad_checkpoint, vit_precision
        )
        #------------------Modified code by Fahim-----V1------------------------
        print('Custom Qformer............D1')

        # self.visual_encoder = CLIPVisionModelWithProjection.from_pretrained('openai/clip-vit-large-patch14')
        # self.h_proj = nn.Linear(1024, 1408)
        # self.visual_encoder.num_features = 1408

        # self.text_encoder_f = CLIPTextModelWithProjection.from_pretrained('openai/clip-vit-large-patch14')
        # self.text_tokenizer_f = AutoTokenizer.from_pretrained('openai/clip-vit-large-patch14')
        # self.t_proj = nn.Linear(768, 256)

        

        # # self.visual_encoder.visual_projection = nn.Identity()
        # print(self.visual_encoder)
        #-------------------------------------------V2------------------------
        # vis_enc = CLIPVisionModelWithProjection.from_pretrained('openai/clip-vit-large-patch14')
        # vis_enc.load_adapter("ybelkada/opt-350m-lora")
        # self.visual_encoder = vis_enc
        # self.h_proj = nn.Linear(1024, 1408)
        # self.visual_encoder.num_features = 1408
 
        #---------------------------------------------------------------------
        config_lora = LoraConfig(
            r=16,
            lora_alpha=16,
            target_modules=["qkv",],
            lora_dropout=0.1,
            bias="none",
            modules_to_save=["classifier"],
        )
        self.visual_encoder = get_peft_model(self.visual_encoder, config_lora)
        
        # self.angle_embedder = angle_embedder()
        self.embedBlnc = EmbedBalancerQ()#testing for without angle_embed

        #---------------------------------------------------------------------



        # if freeze_vit:
        #     for name, param in self.visual_encoder.named_parameters():
        #         param.requires_grad = False
        #     self.visual_encoder = self.visual_encoder.eval()
        #     self.visual_encoder.train = disabled_train
        #     logging.info("freeze vision encoder")
        self.Qformer, self.query_tokens = self.init_Qformer(
            num_query_token, self.visual_encoder.num_features, cross_attention_freq
        )
        self.Qformer.resize_token_embeddings(len(self.tokenizer))
        state_dict = self.Qformer.state_dict()
        for name, param in self.Qformer.named_parameters():
            if "_query" in name:
                key_orig = name.replace("_query", "")
                param.data.copy_(state_dict[key_orig])

        self.vision_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.text_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)

        self.itm_head = nn.Linear(self.Qformer.config.hidden_size, 2)

        self.temp = nn.Parameter(0.07 * torch.ones([]))

        self.max_txt_len = max_txt_len

    def forward(self, samples):
        image = samples["image"]
        text = samples["text_input"]
        #---------------------------Custom Code for image2-------------------------------
        image2 = samples.get("image2") #all ready processed by img encoder outside of q-former
        #--------------------------------------------------------------------------------
        #---------------------------------------------------------------------
        image_embeds = self.ln_vision(self.visual_encoder(image)) #[1, 257, 1408]
        #------------------Modified code by Fahim-----------------------------
        # image_embeds = self.ln_vision(self.visual_encoder(image.float()).last_hidden_state)
        # image_embeds = self.visual_encoder(image).last_hidden_state
        # print(f'this is testing : {image_embeds.shape}')
        #---------------------------------------------------------------------
        #---------------------------------Custom Code angle_predictor--------------------
        image2_embeds_frozen = self.ln_vision(image2)
        # angle_embeds = self.angle_embedder(x1=image2_embeds_frozen, x2=image2_embeds_frozen)
        # print(angle_embeds.shape)
        #---------------------------------------------------------------------

        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            image.device
        )

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1) #[1, 32, 768]
 

        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            use_cache=True,
            return_dict=True,
        )

        image_feats = F.normalize(
            self.vision_proj(query_output.last_hidden_state), dim=-1
        )  #[b, 32, 256]
        #---------------------------------------------------------------------
        text_tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(image.device)
        text_output = self.Qformer.bert(
            text_tokens.input_ids,
            attention_mask=text_tokens.attention_mask,
            return_dict=True,
        )
        text_feat = F.normalize(
            self.text_proj(text_output.last_hidden_state[:, 0, :]), dim=-1
        ) #[b, 256]

        #------------------Modified code by Fahim-----------------------------
        # text_tokens = self.text_tokenizer_f(text, padding=True, truncation=True, return_tensors="pt", max_length=77).to(image.device)
        # text_output = self.text_encoder_f(**text_tokens)
        # text_feat = text_output.text_embeds
        # text_feat = self.t_proj(text_feat)
        # print(text_feat.shape)

        #---------------------------------------------------------------------


        ###============== Image-text Contrastive ===================###
        image_feats_all = concat_all_gather(
            image_feats
        )  # [batch_size*num_gpu, num_query_tokens, embed_dim]
        text_feat_all = concat_all_gather(text_feat)  # [batch_size*num_gpu, embed_dim]

        sim_q2t = torch.matmul(
            image_feats.unsqueeze(1), text_feat_all.unsqueeze(-1)
        ).squeeze()
        # [batch_size, batch_size*num_gpu, num_query_tokens]

        # image-text similarity: aggregate across all query tokens
        sim_i2t, _ = sim_q2t.max(-1)
        sim_i2t = sim_i2t / self.temp

        # text-query similarity: [batch_size, batch_size*num_gpu, num_query_tokens]
        sim_t2q = torch.matmul(
            text_feat.unsqueeze(1).unsqueeze(1), image_feats_all.permute(0, 2, 1)
        ).squeeze()

        # text-image similarity: aggregate across all query tokens
        sim_t2i, _ = sim_t2q.max(-1)
        sim_t2i = sim_t2i / self.temp  # [batch_size, batch_size*num_gpu]

        #---------------------------------------------------------------------
        # rank = dist.get_rank()
        #------------------Modified code by Fahim-----------------------------
        if dist.is_available() and dist.is_initialized():
            rank = 0
        else:
            rank = 0 
        #---------------------------------------------------------------------
        bs = image.size(0)
        targets = torch.linspace(rank * bs, rank * bs + bs - 1, bs, dtype=int).to(
            image.device
        )

        if "image_id" in samples.keys(): #coco retrieval finetuning
            image_ids = samples["image_id"].view(-1,1)
            image_ids_all = concat_all_gather(image_ids)
            pos_idx = torch.eq(image_ids, image_ids_all.t()).float()       
            sim_targets = pos_idx / pos_idx.sum(1,keepdim=True)   
            sim_targets = 0.9 * sim_targets + 0.1 * torch.ones_like(sim_targets) / sim_targets.size(1)

            loss_t2i = -torch.sum(F.log_softmax(sim_t2i, dim=1)*sim_targets,dim=1).mean()
            loss_i2t = -torch.sum(F.log_softmax(sim_i2t, dim=1)*sim_targets,dim=1).mean()     
            loss_itc = (loss_t2i+loss_i2t)/2  
        else:                     
            loss_itc = (
                F.cross_entropy(sim_i2t, targets, label_smoothing=0.1)
                + F.cross_entropy(sim_t2i, targets, label_smoothing=0.1)
            ) / 2

        ###============== Image-text Matching ===================###
        text_input_ids_world = concat_all_gather(text_tokens.input_ids)
        text_attention_mask_world = concat_all_gather(text_tokens.attention_mask)
        image_embeds_world = all_gather_with_grad(image_embeds)
        with torch.no_grad():
            if "image_id" in samples.keys():
                mask = torch.eq(image_ids, image_ids_all.t())
                sim_t2i.masked_fill_(mask, -10000)
                sim_i2t.masked_fill_(mask, -10000)
            else:    
                sim_t2i[:, rank * bs : rank * bs + bs].fill_diagonal_(-10000)
                sim_i2t[:, rank * bs : rank * bs + bs].fill_diagonal_(-10000)            
                
            weights_t2i = F.softmax(sim_t2i, dim=1)
            weights_i2t = F.softmax(sim_i2t, dim=1)

        # select a negative image for each text
        image_embeds_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_t2i[b], 1).item()
            image_embeds_neg.append(image_embeds_world[neg_idx])
        image_embeds_neg = torch.stack(image_embeds_neg, dim=0)

        # select a negative text for each image
        text_ids_neg = []
        text_atts_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_i2t[b], 1).item()
            text_ids_neg.append(text_input_ids_world[neg_idx])
            text_atts_neg.append(text_attention_mask_world[neg_idx])

        text_ids_neg = torch.stack(text_ids_neg, dim=0)
        text_atts_neg = torch.stack(text_atts_neg, dim=0)

        text_ids_all = torch.cat(
            [text_tokens.input_ids, text_tokens.input_ids, text_ids_neg], dim=0
        )  # pos, pos, neg
        text_atts_all = torch.cat(
            [text_tokens.attention_mask, text_tokens.attention_mask, text_atts_neg],
            dim=0,
        )

        query_tokens_itm = self.query_tokens.expand(text_ids_all.shape[0], -1, -1)
        query_atts_itm = torch.ones(query_tokens_itm.size()[:-1], dtype=torch.long).to(
            image.device
        )
        attention_mask_all = torch.cat([query_atts_itm, text_atts_all], dim=1)

        image_embeds_all = torch.cat(
            [image_embeds, image_embeds_neg, image_embeds], dim=0
        )  # pos, neg, pos
        image_atts_all = torch.ones(image_embeds_all.size()[:-1], dtype=torch.long).to(
            image.device
        )

        output_itm = self.Qformer.bert(
            text_ids_all,
            query_embeds=query_tokens_itm,
            attention_mask=attention_mask_all,
            encoder_hidden_states=image_embeds_all,
            encoder_attention_mask=image_atts_all,
            return_dict=True,
        )

        vl_embeddings = output_itm.last_hidden_state[:, : query_tokens_itm.size(1), :]
        vl_output = self.itm_head(vl_embeddings)
        logits = vl_output.mean(dim=1)

        itm_labels = torch.cat(
            [torch.ones(bs, dtype=torch.long), torch.zeros(2 * bs, dtype=torch.long)],
            dim=0,
        ).to(image.device)
        loss_itm = F.cross_entropy(logits, itm_labels)

        ##================= Image Captioning ========================##
        decoder_input_ids = text_tokens.input_ids.clone()
        decoder_input_ids[:, 0] = self.tokenizer.bos_token_id
        labels = decoder_input_ids.masked_fill(
            decoder_input_ids == self.tokenizer.pad_token_id, -100
        )

        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(
            image.device
        )
        attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)
        lm_output = self.Qformer(
            decoder_input_ids,
            attention_mask=attention_mask,
            past_key_values=query_output.past_key_values,
            return_dict=True,
            labels=labels,
        )

        loss_lm = lm_output.loss

        return BlipOutput(
            loss=loss_itc + loss_itm + loss_lm,
            loss_itc=loss_itc,
            loss_itm=loss_itm,
            loss_lm=loss_lm,
        )

    @torch.no_grad()
    def generate(
        self,
        samples,
        use_nucleus_sampling=False,
        num_beams=3,
        max_length=30,
        min_length=10,
        top_p=0.9,
        repetition_penalty=1.0,
    ):
        """
        Args:
            samples (dict): A dictionary containing the following keys:
                - image (torch.Tensor): A tensor of shape (batch_size, 3, H, W)
            use_nucleus_sampling (bool): Whether to use nucleus sampling. If False, use top-k sampling.
            num_beams (int): Number of beams for beam search. 1 means no beam search.
            max_length (int): The maximum length of the sequence to be generated.
            min_length (int): The minimum length of the sequence to be generated.
            top_p (float): The cumulative probability for nucleus sampling.
            repetition_penalty (float): The parameter for repetition penalty. 1.0 means no penalty.
            num_captions (int): Number of captions to be generated for each image.
        Returns:
            captions (list): A list of strings of length batch_size * num_captions.
        """
        image = samples["image"]
        image_embeds = self.ln_vision(self.visual_encoder(image))

        if not use_nucleus_sampling:
            image_embeds = image_embeds.repeat_interleave(num_beams, dim=0)
        else:
            num_beams = 1
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            image.device
        )

        model_kwargs = {
            "encoder_hidden_states": image_embeds,
            "encoder_attention_mask": image_atts,
        }

        input_ids = (
            torch.LongTensor(image.size(0), 1)
            .fill_(self.tokenizer.bos_token_id)
            .to(image.device)
        )
        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)

        outputs = self.Qformer.generate(
            input_ids=input_ids,
            query_embeds=query_tokens,
            max_length=max_length,
            min_length=min_length,
            num_beams=num_beams,
            do_sample=use_nucleus_sampling,
            top_p=top_p,
            eos_token_id=self.tokenizer.sep_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            **model_kwargs
        )
        captions = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return captions

    def forward_image(self, image):
        image_embeds = self.ln_vision(self.visual_encoder(image))
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            image.device
        )

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)

        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        return query_output.last_hidden_state, image_embeds

    def forward_text(self, text_tokens):
        text_output = self.Qformer.bert(
            text_tokens.input_ids,
            attention_mask=text_tokens.attention_mask,
            return_dict=True,
        )
        return text_output.last_hidden_state[:, 0, :]

    def compute_itm(self, image_inputs, text_ids, text_atts):
        image_atts = torch.ones(image_inputs.size()[:-1], dtype=torch.long).to(
            image_inputs.device
        )
        query_tokens = self.query_tokens.expand(image_inputs.shape[0], -1, -1)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(
            image_inputs.device
        )
        attention_mask = torch.cat([query_atts, text_atts], dim=1)
        output_itm = self.Qformer.bert(
            text_ids,
            query_embeds=query_tokens,
            attention_mask=attention_mask,
            encoder_hidden_states=image_inputs,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        vl_embeddings = output_itm.last_hidden_state[:, : query_tokens.size(1), :]
        itm_logit = self.itm_head(vl_embeddings)
        itm_logit = itm_logit[:, :, 1].mean(dim=1)
        return itm_logit

    # @torch.no_grad()
    def extract_features(self, samples, mode="multimodal"):
        """
        Extract features for multimodal or unimodal samples.
        Args:
            samples (dict): A dictionary of samples, containing the following keys:
                - image (torch.Tensor): A tensor of shape (B, C, H, W) containing the image.
                    Raw images should be preprocessed before being passed to feature extractor.
                - text_input (list): A list of strings containing the text, length B.
            mode (str): The mode of feature extraction. Can be either "multimodal", "text" or "image".
                If "multimodal", return image features and multimodal features;
                if "text", return text features;
                if "image", return image features.
                Default: "multimodal".
        Returns:
            BlipOutputFeatures: A BlipOutputFeatures object containing the features.
                See lavis/models/blip_models/blip_outputs.py for more details.
        """
        image = samples.get("image")
        caption = samples.get("text_input")
        #---------------------------Custom Code for image2-------------------------------
        image2 = samples.get("image2") #all ready processed by img encoder outside of q-former
        #--------------------------------------------------------------------------------

        # assert mode is one of "image", "text", "multimodal"
        assert mode in [
            "image",
            "text",
            "multimodal",
        ], "mode must be one of 'image', 'text', 'multimodal'"

        # initalize output
        image_embeds, text_embeds, multimodal_embeds = None, None, None
        image_features, text_features = None, None

        if mode == "image":
            assert (
                image is not None
            ), "Image is not provided for mode 'image' or 'multimodal'"
            # return query features
            with self.maybe_autocast():
                image_embeds_frozen = self.ln_vision(self.visual_encoder(image))
            image_embeds_frozen = image_embeds_frozen.float()
            image_atts = torch.ones(
                image_embeds_frozen.size()[:-1], dtype=torch.long
            ).to(self.device)
            query_tokens = self.query_tokens.expand(
                image_embeds_frozen.shape[0], -1, -1
            )

            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds_frozen,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )
            image_embeds = query_output.last_hidden_state
            image_features = F.normalize(self.vision_proj(image_embeds), dim=-1)

        elif mode == "text":
            assert (
                caption is not None
            ), "text input is None for mode 'text' or 'multimodal'"

            # return text features
            text = self.tokenizer(caption, return_tensors="pt", padding=True).to(
                self.device
            )

            text_output = self.Qformer.bert(
                text.input_ids,
                attention_mask=text.attention_mask,
                return_dict=True,
            )
            text_embeds = text_output.last_hidden_state
            text_features = self.text_proj(text_embeds)
            text_features = F.normalize(text_features, dim=-1)

        elif mode == "multimodal":
            # return multimodel query features
            with self.maybe_autocast():
                 #---------------------------------------------------------------------
                image_embeds_frozen = self.ln_vision(self.visual_encoder(image))#.last_hidden_state #torch.Size([1, 257, 1408])
                #---------------------------------Custom Code------------------------------------
                # image_embeds_frozen = self.visual_encoder(image).last_hidden_state
                # image_embeds_frozen = self.h_proj(image_embeds_frozen)
                # print(f'last_hidden_layer:{image_embeds_frozen.shape}')
                #---------------------------------Custom Code angle_predictor--------------------
                # image2_embeds_frozen = self.ln_vision(image2)
                image2_embeds_frozen = self.ln_vision(self.visual_encoder(image2))

            # image2_embeds_frozen = image2_embeds_frozen.float()
            # angle_embeds, sinxcosx = self.angle_embedder(x1=image_embeds_frozen, x2=image2_embeds_frozen)

                image2_embeds_frozen = self.embedBlnc(x1=image2_embeds_frozen) #testing for without angle_embed #torch.Size([1, 257, 768])


            # print(angle_embeds)
            #---------------------------------------------------------------------
            image_embeds_frozen = image_embeds_frozen.float()
            image_atts = torch.ones(
                image_embeds_frozen.size()[:-1], dtype=torch.long
            ).to(self.device)
            query_tokens = self.query_tokens.expand( # [1, 32, 768]
                image_embeds_frozen.shape[0], -1, -1
            )
            # ----------------------Custom Code for image2------------------------
            # query_tokens = torch.cat([query_tokens, angle_embeds], dim=1)
            # -------------------------------------------------------------------- 
            query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to( # [1, 32]
                self.device
            )
            text = self.tokenizer(caption, return_tensors="pt", padding=True).to(
                self.device
            )
            #---------------------------------------------------------------------
            attention_mask = torch.cat([query_atts, text.attention_mask], dim=1)
            #-----------------------Custom Code for image2------------------------
            
            # attention_mask = torch.ones(
            #     image2.size()[:-1], dtype=torch.long
            # ).to(self.device)
            #-----------------------Custom Code for extra_embed concat with text------------------------
            # extr_embed_atts = torch.ones((query_tokens.shape[0],1), dtype=torch.long).to( # [1, 33]
            #     self.device
            # )
            # attention_mask = torch.cat([query_atts, text.attention_mask, extr_embed_atts], dim=1)

            #-----------------------Custom Code for extra_embed as input instead of text-------------------
            # attention_mask = torch.ones(
            #     angle_embeds.size()[:-1], dtype=torch.long
            # ).to(self.device)

            attention_mask = torch.ones(
                image2_embeds_frozen.size()[:-1], dtype=torch.long
            ).to(self.device)

            #---------------------------------------------------------------------

    
            output = self.Qformer.bert(
                text.input_ids,
                query_embeds=query_tokens,
                attention_mask=attention_mask,
                encoder_hidden_states=image_embeds_frozen,
                encoder_attention_mask=image_atts,
                return_dict=True,
                extra_embed = image2_embeds_frozen #Custom code
            )

            multimodal_embeds = output.last_hidden_state[:, : query_tokens.size(1), :]

        return BlipOutputFeatures(
            image_embeds=image_embeds,
            image_embeds_proj=image_features,
            text_embeds=text_embeds,
            text_embeds_proj=text_features,
            multimodal_embeds=multimodal_embeds,
        )

    @classmethod
    def from_config(cls, cfg):
        vit_model = cfg.get("vit_model", "eva_clip_g")
        img_size = cfg.get("image_size")
        num_query_token = cfg.get("num_query_token")
        cross_attention_freq = cfg.get("cross_attention_freq", 2)

        drop_path_rate = cfg.get("drop_path_rate", 0)
        use_grad_checkpoint = cfg.get("use_grad_checkpoint", False)
        vit_precision = cfg.get("vit_precision", "fp16")
        freeze_vit = cfg.get("freeze_vit", True)

        max_txt_len = cfg.get("max_txt_len", 32)

        model = cls(
            vit_model=vit_model,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_vit=freeze_vit,
            num_query_token=num_query_token,
            cross_attention_freq=cross_attention_freq,
            max_txt_len=max_txt_len,
        )
        model.load_checkpoint_from_config(cfg)

        return model

    def compute_sim_matrix(self, data_loader, task_cfg):
        """
        Compute similarity i2t, t2i matrix for the given data loader.
        """
        k_test = task_cfg.k_test

        return compute_sim_matrix(model=self, data_loader=data_loader, k_test=k_test)
