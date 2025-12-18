import torch
import torch.nn.functional as F
import numpy as np


# ==========================================
# 节点 1: 智能裁切 (BananaSmartCrop)
# 功能：计算最佳比例，裁切原图与遮罩，并输出用于 API 的 1K 对齐图像
# ==========================================
class BananaSmartCrop:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "context_expand_factor": ("FLOAT", {
                    "default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01,
                    "display": "slider"
                }),
                "force_ratio": (["Auto", "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"],),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE", "IMAGE", "MASK", "STRING", "BOX")
    RETURN_NAMES = (
    "box_mask_preview", "cropped_image_ref", "scaled_1k_image", "cropped_mask", "chosen_ratio", "crop_box_xywh")

    FUNCTION = "calculate_crop"
    CATEGORY = "NanoBanana/Utils"

    def calculate_crop(self, image, mask, context_expand_factor, force_ratio):
        # 预定义支持的比例
        RATIOS = {
            "1:1": 1.0, "2:3": 2 / 3, "3:2": 3 / 2, "3:4": 3 / 4, "4:3": 4 / 3,
            "4:5": 4 / 5, "5:4": 5 / 4, "9:16": 9 / 16, "16:9": 16 / 9, "21:9": 21 / 9
        }

        # 确保 Mask 维度正确 [B, H, W] -> [1, H, W]
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)

        orig_h, orig_w = image.shape[1], image.shape[2]

        # 1. 计算遮罩的 Bounding Box
        rows, cols = torch.where(mask[0] > 0.5)
        if len(rows) == 0:
            print("BananaWarning: Empty mask detected. Using center crop.")
            min_y, max_y = orig_h // 4, orig_h * 3 // 4
            min_x, max_x = orig_w // 4, orig_w * 3 // 4
        else:
            min_y, max_y = rows.min().item(), rows.max().item()
            min_x, max_x = cols.min().item(), cols.max().item()

        # 2. 上下文扩展 (Expand Context)
        box_w = max_x - min_x
        box_h = max_y - min_y
        pad_w = int(box_w * context_expand_factor)
        pad_h = int(box_h * context_expand_factor)

        center_x = (min_x + max_x) // 2
        center_y = (min_y + max_y) // 2

        target_w = box_w + (pad_w * 2)
        target_h = box_h + (pad_h * 2)

        # 3. 匹配最佳长宽比
        current_ratio = target_w / max(1, target_h)
        chosen_ratio_name = "1:1"
        target_ratio_val = 1.0

        if force_ratio != "Auto":
            chosen_ratio_name = force_ratio
            target_ratio_val = RATIOS[force_ratio]
        else:
            closest_diff = float('inf')
            for name, val in RATIOS.items():
                diff = abs(val - current_ratio)
                if diff < closest_diff:
                    closest_diff = diff
                    chosen_ratio_name = name
                    target_ratio_val = val

        # 4. 根据比例调整裁切框尺寸 (Expand to fit ratio)
        if (target_w / target_h) > target_ratio_val:
            new_h = target_w / target_ratio_val
            new_w = target_w
        else:
            new_w = target_h * target_ratio_val
            new_h = target_h

        final_w = int(new_w)
        final_h = int(new_h)

        # 5. 计算最终坐标并处理边界 (Shift & Clamp)
        x1 = center_x - (final_w // 2)
        y1 = center_y - (final_h // 2)
        x2 = x1 + final_w
        y2 = y1 + final_h

        # 平移以适应边界 (Shift)
        if x1 < 0: x2 += abs(x1); x1 = 0
        if y1 < 0: y2 += abs(y1); y1 = 0
        if x2 > orig_w: x1 -= (x2 - orig_w); x2 = orig_w
        if y2 > orig_h: y1 -= (y2 - orig_h); y2 = orig_h

        # 强制截断 (Clamp)
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(orig_w, int(x2)), min(orig_h, int(y2))

        real_w = x2 - x1
        real_h = y2 - y1

        # 6. 生成输出数据

        # A. 全图遮罩预览
        box_mask_preview = torch.zeros((1, orig_h, orig_w), dtype=torch.float32)
        box_mask_preview[:, y1:y2, x1:x2] = 1.0

        # B. 基础裁切图 (作为 Reference)
        cropped_image_ref = image[:, y1:y2, x1:x2, :]

        # C. 裁切后的 Mask (用于发给 API)
        cropped_mask = mask[:, y1:y2, x1:x2]

        # D. Box 数据
        crop_box = [x1, y1, real_w, real_h]

        # E. 生成 1K 缩放图像 (Scaled 1K Image)
        # 目标：面积接近 1024x1024，且边长为 16 的倍数
        target_area = 1048576
        current_area = real_w * real_h

        if current_area > 0:
            scale_factor = (target_area / current_area) ** 0.5
            raw_new_w = real_w * scale_factor
            raw_new_h = real_h * scale_factor

            # Align to 16
            align = 16
            scaled_w = int(round(raw_new_w / align) * align)
            scaled_h = int(round(raw_new_h / align) * align)

            # Upscale/Downscale
            img_tensor = cropped_image_ref.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
            scaled_tensor = F.interpolate(
                img_tensor,
                size=(scaled_h, scaled_w),
                mode='bicubic',
                align_corners=False,
                antialias=True
            )
            scaled_1k_image = scaled_tensor.permute(0, 2, 3, 1)
        else:
            scaled_1k_image = cropped_image_ref

        return (box_mask_preview, cropped_image_ref, scaled_1k_image, cropped_mask, chosen_ratio_name, crop_box)


# ==========================================
# 节点 2: 尺寸适配 (BananaImageResizeFit) - v4.0 (No Stretch)
# 功能：长边对齐 -> 居中裁切/填充 (绝对不拉伸)
# ==========================================
class BananaImageResizeFit:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "source_image": ("IMAGE",),  # API 返回的图
                "reference_image": ("IMAGE",),  # SmartCrop 输出的 reference
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("resized_image",)
    FUNCTION = "resize_fit"
    CATEGORY = "NanoBanana/Utils"

    def resize_fit(self, source_image, reference_image):
        # source_image: [B, H_src, W_src, C]
        # reference_image: [B, H_tgt, W_tgt, C]

        target_h = reference_image.shape[1]
        target_w = reference_image.shape[2]

        src_h = source_image.shape[1]
        src_w = source_image.shape[2]

        # 1. 计算基于长边的缩放比例 (Resize by Long Side)
        target_long = max(target_w, target_h)
        src_long = max(src_w, src_h)

        scale = target_long / src_long

        # 2. 初始缩放
        new_w = int(round(src_w * scale))
        new_h = int(round(src_h * scale))

        img_tensor = source_image.permute(0, 3, 1, 2)  # [B, C, H, W]

        resized_tensor = F.interpolate(
            img_tensor,
            size=(new_h, new_w),
            mode='bicubic',
            align_corners=False,
            antialias=True
        )

        # 3. 居中裁切 或 填充 (Center Crop / Pad)
        # 我们创建一个标准的目标尺寸画布 (纯黑/零值)
        # 将缩放后的图“居中”放进去。
        # - 如果图比画布大，就只取中间部分 (Crop)。
        # - 如果图比画布小，就放在中间，四周留黑 (Pad，因为不能拉伸)。

        # 准备画布 [B, C, H, W]
        # 使用 resized_tensor 的数据类型和设备
        canvas = torch.zeros((img_tensor.shape[0], img_tensor.shape[1], target_h, target_w),
                             dtype=resized_tensor.dtype, device=resized_tensor.device)

        # 计算粘贴/裁切的坐标偏移
        # 这里的逻辑是：图像中心 对齐 画布中心

        # 源图 (Resized Source) 的读取范围
        src_x_start = max(0, (new_w - target_w) // 2)
        src_y_start = max(0, (new_h - target_h) // 2)
        src_x_end = min(new_w, src_x_start + target_w)
        src_y_end = min(new_h, src_y_start + target_h)

        # 画布 (Target Canvas) 的写入范围
        dst_x_start = max(0, (target_w - new_w) // 2)
        dst_y_start = max(0, (target_h - new_h) // 2)
        dst_x_end = min(target_w, dst_x_start + (src_x_end - src_x_start))
        dst_y_end = min(target_h, dst_y_start + (src_y_end - src_y_start))

        # 执行“搬运”
        canvas[:, :, dst_y_start:dst_y_end, dst_x_start:dst_x_end] = \
            resized_tensor[:, :, src_y_start:src_y_end, src_x_start:src_x_end]

        # 4. 恢复维度 [B, H, W, C]
        final_image = canvas.permute(0, 2, 3, 1)

        return (final_image,)


# ==========================================
# 节点 3: 智能回贴 (BananaUncropPaste) - v3.0 (Alpha Support)
# 功能：将局部图贴回原图 (支持透明通道混合 + 边缘羽化)
# ==========================================
class BananaUncropPaste:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "original_image": ("IMAGE",),  # 原始大图
                "resized_crop_image": ("IMAGE",),  # 经过 ResizeFit 节点处理后的图
                "crop_box_xywh": ("BOX",),  # SmartCrop 输出的 Box
                "feather": ("INT", {"default": 16, "min": 0, "max": 200, "step": 1}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "paste_back"
    CATEGORY = "NanoBanana/Utils"

    def paste_back(self, original_image, resized_crop_image, crop_box_xywh, feather):
        x, y, target_w, target_h = crop_box_xywh

        paste_image = resized_crop_image

        # 1. 尺寸安全检查 (Size Safety Check)
        if paste_image.shape[1] != target_h or paste_image.shape[2] != target_w:
            # print("BananaInfo: Auto-resizing paste image to match box dimensions.")
            img_tensor = paste_image.permute(0, 3, 1, 2)
            paste_image = F.interpolate(
                img_tensor,
                size=(target_h, target_w),
                mode='bicubic',
                align_corners=False
            ).permute(0, 2, 3, 1)

        # 2. 准备画布
        output_image = original_image.clone()

        # Batch 广播处理
        if output_image.shape[0] != paste_image.shape[0]:
            if paste_image.shape[0] == 1:
                paste_image = paste_image.repeat(output_image.shape[0], 1, 1, 1)
            else:
                paste_image = paste_image[0].unsqueeze(0)

        # ============================================================
        # 3. 核心修复：分离 RGB 和 Alpha (Handle Transparency)
        # ============================================================

        # 检查输入图像是否有 Alpha 通道
        if paste_image.shape[3] == 4:
            # [B, H, W, 3]
            src_rgb = paste_image[:, :, :, :3]
            # [B, H, W, 1] - 提取 Alpha 通道
            src_alpha = paste_image[:, :, :, 3:4]
        else:
            # RGB 图像，Alpha 默认为全 1 (不透明)
            src_rgb = paste_image
            src_alpha = torch.ones((paste_image.shape[0], target_h, target_w, 1),
                                   dtype=paste_image.dtype, device=paste_image.device)

        # ============================================================
        # 4. 生成几何羽化遮罩 (Geometric Feather Mask)
        # ============================================================
        mask_h, mask_w = target_h, target_w
        if feather > 0:
            Y = torch.linspace(0, mask_h - 1, mask_h).view(mask_h, 1).repeat(1, mask_w)
            X = torch.linspace(0, mask_w - 1, mask_w).view(1, mask_w).repeat(mask_h, 1)

            dist_top = Y
            dist_bottom = mask_h - 1 - Y
            dist_left = X
            dist_right = mask_w - 1 - X

            min_dist = torch.min(torch.min(dist_top, dist_bottom), torch.min(dist_left, dist_right))
            geom_mask = torch.clamp(min_dist / feather, 0.0, 1.0).unsqueeze(0).unsqueeze(-1)
        else:
            geom_mask = torch.ones((1, mask_h, mask_w, 1), dtype=paste_image.dtype)

        # 移动设备
        geom_mask = geom_mask.to(output_image.device)
        src_rgb = src_rgb.to(output_image.device)
        src_alpha = src_alpha.to(output_image.device)

        # ============================================================
        # 5. 合并遮罩 (Combine Alpha & Feather)
        # ============================================================
        # 最终混合遮罩 = 几何羽化 * 图像自带Alpha
        # 如果图像某个像素是透明的 (Alpha=0)，final_mask 就会是 0，从而显示背景
        final_mask = geom_mask * src_alpha

        # ============================================================
        # 6. 图像合成 (Compositing)
        # ============================================================
        # 提取背景切片
        bg_slice = output_image[:, y:y + target_h, x:x + target_w, :]

        # 处理背景通道不匹配问题
        if bg_slice.shape[3] == 4:
            # 背景是 RGBA
            bg_rgb = bg_slice[:, :, :, :3]
            bg_a = bg_slice[:, :, :, 3:4]

            # 混合 RGB 部分
            blended_rgb = src_rgb * final_mask + bg_rgb * (1.0 - final_mask)

            # 重新组合 RGBA (保留背景原有的 Alpha，或者设为 1，通常保留)
            blended_slice = torch.cat((blended_rgb, bg_a), dim=3)

        else:
            # 背景是 RGB
            blended_slice = src_rgb * final_mask + bg_slice * (1.0 - final_mask)

        # 贴回
        output_image[:, y:y + target_h, x:x + target_w, :] = blended_slice

        return (output_image,)