"""Belfort checker entry point for an evaluation checkpoint."""

import os

import torch

from classifier_eval import make_model

checkpoint = torch.load(os.environ["CLASSIFIER_CHECKPOINT"], map_location="cpu", weights_only=True)
model = make_model(checkpoint["kind"], checkpoint["dimensions"])
model.load_state_dict(checkpoint["state_dict"])
model.eval()
example_input = torch.zeros(1, checkpoint["dimensions"], dtype=torch.float32)
