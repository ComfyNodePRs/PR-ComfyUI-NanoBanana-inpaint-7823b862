from .banana_nodes import BananaSmartCrop, BananaImageResizeFit, BananaUncropPaste

NODE_CLASS_MAPPINGS = {
    "BananaSmartCrop": BananaSmartCrop,
    "BananaImageResizeFit": BananaImageResizeFit,
    "BananaUncropPaste": BananaUncropPaste
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BananaSmartCrop": "🍌 Banana Smart Crop",
    "BananaImageResizeFit": "🍌 Banana Resize Fit",
    "BananaUncropPaste": "🍌 Banana Uncrop Paste"
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']