# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

import os

import cv2
import numpy as np
from filelock import FileLock


def encode_video(video, fps, output_path, audio=None, audio_sample_rate=None, video_chunks_number=1):
    """Publish complete videos once, serializing writers of the same path."""
    output_path = os.fspath(output_path)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with FileLock(output_path + '.lock'):
        if os.path.exists(output_path):
            return

        from diffusers.utils.export_utils import encode_video as diffusers_encode_video

        if isinstance(video, list) and isinstance(video[0], np.ndarray):
            video = np.stack(video)
        directory, filename = os.path.split(output_path)
        partial_path = os.path.join(directory, f'.{filename}.partial{os.path.splitext(filename)[1]}')
        try:
            diffusers_encode_video(
                video, fps=fps, output_path=partial_path, audio=audio,
                audio_sample_rate=audio_sample_rate, video_chunks_number=video_chunks_number,
            )
            os.replace(partial_path, output_path)
        finally:
            if os.path.exists(partial_path):
                os.remove(partial_path)


def encode_image(image, output_path):
    """Publish complete PNGs once, serializing writers of the same path."""
    from anyflow.utils.dist_util import check_image

    output_path = os.fspath(output_path)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    width, height = image.size
    with FileLock(output_path + '.lock'):
        if check_image(output_path, height, width):
            return

        directory, filename = os.path.split(output_path)
        partial_path = os.path.join(directory, f'.{filename}.partial.png')
        try:
            image.save(partial_path, format='PNG')
            os.replace(partial_path, output_path)
        finally:
            if os.path.exists(partial_path):
                os.remove(partial_path)


def draw_rectangle(video, context_length):
    for frame_idx, frame in enumerate(video):
        if frame_idx < context_length:
            frame_uint8 = np.ascontiguousarray((frame * 255).astype(np.uint8))
            frame_with_rect_uint8 = cv2.rectangle(frame_uint8, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (255, 0, 0), 5)
            video[frame_idx] = frame_with_rect_uint8.astype(np.float32) / 255.0
        else:
            video[frame_idx] = frame
    return video
