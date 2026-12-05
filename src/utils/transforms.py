from torchvision import transforms

INCEPTION_MEAN = [0.485, 0.456, 0.406]
INCEPTION_STD = [0.229, 0.224, 0.225]


def inception_transform(image_size: int = 299):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=INCEPTION_MEAN, std=INCEPTION_STD),
        ]
    )
