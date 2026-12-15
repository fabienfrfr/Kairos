"""Names of the modalities of the pretraining mixture, shared by the exploration and the reports."""

KEY = {
    "text": "TEXT", "image_caption": "IMAGE", "video_caption": "VIDEO", "lidar": "LIDAR",
    "audio_caption": "AUDIO", "control": "CONTROL",
}  # fmt: skip
ORDER = ["image_caption", "video_caption", "lidar", "audio_caption", "control"]
LABEL = {
    "image_caption": "Image",
    "video_caption": "Video",
    "lidar": "Lidar",
    "audio_caption": "Audio",
    "control": "Control",
}
