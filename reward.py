from torchmetrics.multimodal import CLIPScore
from torchmetrics.regression import MeanSquaredError
import numpy as np
import torch
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
import torch.nn.functional as F

try:
    import lpips
except ImportError:
    lpips = None

try:
    import ImageReward as image_reward
except ImportError:
    image_reward = None

try:
    from transformers import AutoModel, AutoProcessor
except ImportError:
    AutoModel = None
    AutoProcessor = None

class RewardFunction:
    def __init__(self, alpha1, alpha2, device, preference_model="auto"):
        self.device = device
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.preference_model_name = preference_model

        if lpips is None:
            raise ImportError(
                "AutoEdit+ requires the lpips package for perceptual background reward. "
                "Install it with `pip install lpips`, or restore the commented MSE reward below."
            )

        self.lpips_metric_calculator = lpips.LPIPS(net="alex").to(device)
        self.lpips_metric_calculator.eval()

        self.preference_backend = "clip"
        self.image_reward_model = None
        self.pickscore_model = None
        self.pickscore_processor = None

        if preference_model in ["auto", "image_reward"] and image_reward is not None:
            self.image_reward_model = image_reward.load("ImageReward-v1.0")
            self.image_reward_model.to(device)
            self.image_reward_model.eval()
            self.preference_backend = "image_reward"
        elif preference_model in ["auto", "pickscore"] and AutoModel is not None and AutoProcessor is not None:
            self.pickscore_processor = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
            self.pickscore_model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(device)
            self.preference_backend = "pickscore"
        else:
            self.clip_metric_calculator = CLIPScore(model_name_or_path="openai/clip-vit-large-patch14").to(device)
    
    @torch.no_grad()
    def calculate_clip_similarity(self, imgs, txts, masks=None):
        """
        Expect:
        img: np.array
        txts: list
        masks: np.array
        """
        clip_scores = []
        assert type(txts) is list
        for i, (img, txt) in enumerate(zip(imgs, txts)):
            if masks is not None:
                mask = masks[i]
                img = np.uint8(img * mask)
            img_tensor=torch.tensor(img).permute(2,0,1).to(self.device)
            score = self.clip_metric_calculator(img_tensor, txt)
            clip_scores.append(score.item())
        
        return torch.tensor(clip_scores)

    @torch.no_grad()
    def calculate_preference_score(self, imgs, txts):
        """
        AutoEdit+: preference-aligned edit reward.
        Prefer ImageReward/PickScore when available; CLIPScore is kept as a compatibility fallback.
        """
        assert type(txts) is list

        if self.preference_backend == "image_reward":
            scores = []
            from PIL import Image
            for img, txt in zip(imgs, txts):
                pil_img = Image.fromarray(np.uint8(img))
                scores.append(float(self.image_reward_model.score(txt, pil_img)))
            return torch.tensor(scores)

        if self.preference_backend == "pickscore":
            from PIL import Image
            pil_imgs = [Image.fromarray(np.uint8(img)) for img in imgs]
            image_inputs = self.pickscore_processor(
                images=pil_imgs,
                padding=True,
                return_tensors="pt"
            ).to(self.device)
            text_inputs = self.pickscore_processor(
                text=txts,
                padding=True,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)
            image_embs = self.pickscore_model.get_image_features(**image_inputs)
            text_embs = self.pickscore_model.get_text_features(**text_inputs)
            image_embs = image_embs / image_embs.norm(dim=-1, keepdim=True)
            text_embs = text_embs / text_embs.norm(dim=-1, keepdim=True)
            return (image_embs * text_embs).sum(dim=-1).detach().cpu()

        # AutoEdit original fallback: CLIP is retained only for environments without preference models.
        return self.calculate_clip_similarity(imgs, txts)
    
    @torch.no_grad()
    def calculate_mse(self, img_preds, img_gts, mask_preds=None, mask_gts=None):
        img_preds = img_preds.astype(np.float32)/255
        img_gts = img_gts.astype(np.float32)/255
        assert img_preds.shape == img_gts.shape, "Image shapes should be the same."
        if mask_preds.sum() == 0: return 0.

        if mask_preds is not None:
            mask_preds = np.array(mask_preds).astype(np.float32)
            img_preds = img_preds * mask_preds
        if mask_gts is not None:
            mask_gts = np.array(mask_gts).astype(np.float32)
            img_gts = img_gts * mask_gts
        
        mse_scores = []
        for img_pred, img_gt in zip(img_preds, img_gts):
            img_pred_tensor=torch.tensor(img_pred).permute(2,0,1).to(self.device)
            img_gt_tensor=torch.tensor(img_gt).permute(2,0,1).to(self.device)
            
            score =  ((img_pred_tensor - img_gt_tensor)**2).sum() / mask_preds.sum()
            mse_scores.append(score.item())
        
        return torch.tensor(mse_scores)

    @torch.no_grad()
    def calculate_lpips(self, img_preds, img_gts, mask_preds=None, mask_gts=None):
        img_preds = np.array(img_preds).astype(np.float32) / 255
        img_gts = np.array(img_gts).astype(np.float32) / 255
        assert img_preds.shape == img_gts.shape, "Image shapes should be the same."

        if mask_preds is not None:
            mask_preds = np.array(mask_preds).astype(np.float32)
            img_preds = img_preds * mask_preds
        if mask_gts is not None:
            mask_gts = np.array(mask_gts).astype(np.float32)
            img_gts = img_gts * mask_gts

        pred_tensor = torch.tensor(img_preds).permute(0, 3, 1, 2).to(self.device)
        gt_tensor = torch.tensor(img_gts).permute(0, 3, 1, 2).to(self.device)
        pred_tensor = F.interpolate(pred_tensor, size=(224, 224), mode="bilinear", align_corners=False)
        gt_tensor = F.interpolate(gt_tensor, size=(224, 224), mode="bilinear", align_corners=False)
        pred_tensor = pred_tensor * 2 - 1
        gt_tensor = gt_tensor * 2 - 1
        return self.lpips_metric_calculator(pred_tensor, gt_tensor).view(-1).detach().cpu()
    
    @torch.no_grad()
    def estimate_reward(self, img_gt, img_pred, edit_prompt, edit_mask):
        # AutoEdit original reward:
        # if (np.sum(1-edit_mask) == 0): negative_mse = 0
        # else:
        #     negative_mse = -self.calculate_mse(img_pred, img_gt, 1-edit_mask, 1-edit_mask)
        # clip_score = self.calculate_clip_similarity(img_pred, edit_prompt, edit_mask)
        # return self.alpha1*clip_score/10 + self.alpha2*negative_mse*10

        if (np.sum(1-edit_mask) == 0):
            perceptual_background_reward = torch.zeros(len(img_pred))
        else:
            perceptual_background_reward = -self.calculate_lpips(img_pred, img_gt, 1-edit_mask, 1-edit_mask)
        preference_edit_reward = self.calculate_preference_score(img_pred, edit_prompt)
        return self.alpha1 * preference_edit_reward + self.alpha2 * perceptual_background_reward

class RewardWithPSNR(RewardFunction):
    def __init__(self, alpha1, alpha2, device):
        self.device = device
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.clip_metric_calculator = CLIPScore(model_name_or_path="openai/clip-vit-large-patch14").to(device)
        self.psnr_metric_calculator = PeakSignalNoiseRatio(data_range=1.0).to(device)
    
    @torch.no_grad()
    def calculate_psnr(self, img_pred, img_gt, mask):
        """
        img_pred and img_gt are np.float32
        """
        img_pred = img_pred.astype(np.float32) / 255
        img_gt = img_gt.astype(np.float32) / 255

        if mask is not None:
            mask = np.array(mask).astype(np.float32)
            img_pred = img_pred * mask
            img_gt = img_gt * mask
        
        psnr_scores = []
        for i in range(len(img_pred)):
            img_pred_tensor = torch.tensor(img_pred[i]).permute(2,0,1).unsqueeze(0).to(self.device)
            img_gt_tensor = torch.tensor(img_gt[i]).permute(2,0,1).unsqueeze(0).to(self.device)
            psnr_scores.append(self.psnr_metric_calculator(img_pred_tensor, img_gt_tensor).cpu().item())
            if psnr_scores[-1] == float("inf"): psnr_scores[-1] = 0
        
        return torch.tensor(psnr_scores)
    
    @torch.no_grad()
    def estimate_reward(self, img_gt, img_pred, edit_prompt, edit_mask):
        if (np.sum(1-edit_mask) == 0): psnr_score = 0
        else:
            psnr_score = self.calculate_psnr(img_pred, img_gt, 1-edit_mask)
        
        clip_score = self.calculate_clip_similarity(img_pred, edit_prompt, edit_mask)
        print(clip_score, psnr_score)
        # clip_score = torch.clamp(clip_score, max=29.)
        # psnr_score = torch.clamp(psnr_score, max=28.)
        return self.alpha1 * clip_score / 10 + self.alpha2 * psnr_score / 10

class RewardWithSSIM(RewardFunction):
    def __init__(self, alpha1, alpha2, device):
        self.device = device
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.clip_metric_calculator = CLIPScore(model_name_or_path="openai/clip-vit-large-patch14").to(device)
        self.ssim_metric_calculator = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    
    @torch.no_grad()
    def calculate_ssim(self, img_preds, img_gts, mask_preds=None, mask_gts=None):
        img_preds = np.array(img_preds).astype(np.float32)/255
        img_gts = np.array(img_gts).astype(np.float32)/255
        assert img_preds.shape == img_gts.shape, "Image shapes should be the same."

        if mask_preds is not None:
            mask_preds = np.array(mask_preds).astype(np.float32)
            img_preds = img_preds * mask_preds
        if mask_gts is not None:
            mask_gts = np.array(mask_gts).astype(np.float32)
            img_gts = img_gts * mask_gts
        
        ssim_scores = []
        
        for img_pred, img_gt in zip(img_preds, img_gts):
            
            img_pred_tensor=torch.tensor(img_pred).permute(2,0,1).unsqueeze(0).to(self.device)
            img_gt_tensor=torch.tensor(img_gt).permute(2,0,1).unsqueeze(0).to(self.device)

            
            score =  self.ssim_metric_calculator(img_pred_tensor,img_gt_tensor)
            ssim_scores.append(score.cpu().item())
        
        return torch.tensor(ssim_scores)
    
    @torch.no_grad()
    def estimate_reward(self, img_gt, img_pred, edit_prompt, edit_mask):
        if (np.sum(1-edit_mask) == 0): ssim_score = 0
        else:
            ssim_score = self.calculate_ssim(img_pred, img_gt, 1-edit_mask, 1-edit_mask)
        
        clip_score = self.calculate_clip_similarity(img_pred, edit_prompt, edit_mask)
        return self.alpha1 * clip_score / 10 + self.alpha2 * ssim_score * 10
