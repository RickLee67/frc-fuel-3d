"""Training for the robot detector.

The training set is 535 frames of the small views and 182 frames of the main view, picked from the broadcasts of 63
matches. An AI assistant looked at each frame and labeled every robot and its number. These frames are used to fine-tune
YOLO26n. There aren't many of them, so each one is randomly scaled, cropped, flipped, recolored and compressed many
times (compose.py). The frames of eight matches are never trained on and are only used for evaluation.

The YOLO code and weights are from Ultralytics, under AGPL-3.0. Follow that license if you share the model.
"""
