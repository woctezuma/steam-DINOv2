import numpy as np


def resolve_device(device=None):
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    return torch.device(device)


def get_features(
    app_id,
    preprocess,
    model,
    match_precomputed_pipeline=False,
    device=None,
):
    import torch
    from torchvision import transforms

    from src.image_utils import get_image

    target_device = resolve_device(device)
    model.to(target_device)
    model.eval()

    img = get_image(app_id, match_precomputed_pipeline)

    if isinstance(img, np.ndarray):
        img = transforms.ToPILImage()(img)

    img = preprocess(img)
    img = img[None, :]

    with torch.inference_mode():
        features = model(img.to(target_device)).cpu()

    return features.numpy()
