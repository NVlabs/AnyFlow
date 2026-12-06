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
import random
import tempfile
from io import BytesIO
from typing import Optional

import numpy as np


class VideoLoader_Decord_Backend:
    def __init__(
        self,
        fp: str | BytesIO,
        name: Optional[str] = None,
        crop_range: Optional[tuple[float, float, float, float]] = None,
    ):
        import decord
        decord.bridge.set_bridge('torch')

        if isinstance(fp, str):
            self.video_reader = decord.VideoReader(fp)
            name = name or fp
            self.video_path = fp
        elif isinstance(fp, BytesIO):
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_video:
                temp_video.write(fp.read())
                temp_video.flush()
                self.temp_video_name = temp_video.name
                self.video_reader = decord.VideoReader(self.temp_video_name)
                name = name or self.temp_video_name
                self.video_path = self.temp_video_name
        else:
            raise ValueError(f'Type {type(fp)} is not supported')
        self.name = name

    def close(self):
        if hasattr(self, 'temp_video_name') and self.temp_video_name is not None:
            if os.path.exists(self.temp_video_name):
                os.remove(self.temp_video_name)
            self.temp_video_name = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def get_frame_count(self):
        return len(self.video_reader)

    def get_fps(self) -> Optional[float]:
        return self.video_reader.get_avg_fps()

    def get_clip(self, num_frames: int, target_fps=None, return_audio=False, audio_cfg=None, random_sample=False):
        original_fps = self.get_fps()
        total_frames = self.get_frame_count()

        if target_fps is None:
            target_fps = original_fps
        if return_audio and audio_cfg is None:
            raise ValueError('audio_cfg must be provided when return_audio=True.')

        frame_idxs = select_frame_indices(
            total_frames,
            original_fps,
            target_fps=target_fps
        )
        if len(frame_idxs) < num_frames:
            raise RuntimeError(f'{self.name} only has {len(frame_idxs)} frames at {target_fps} fps, expected {num_frames} frames.')

        if random_sample and len(frame_idxs) > num_frames:
            start_idx = random.randint(0, len(frame_idxs) - num_frames)
        else:
            start_idx = 0
        frame_idxs = frame_idxs[start_idx:start_idx + num_frames]
        frames = self.video_reader.get_batch(frame_idxs)
        if hasattr(frames, 'numpy'):
            frames = frames.numpy()
        else:
            frames = frames.asnumpy()

        if not return_audio:
            return frames

        start_time = frame_idxs[0] / original_fps if len(frame_idxs) > 0 else 0.0
        audio_values = self._load_audio(start_time, num_frames / target_fps, audio_cfg)
        return frames, audio_values

    def _load_audio(self, start_time: float, duration: float, audio_cfg):
        import av
        import torch
        from av.audio.resampler import AudioResampler

        target_samples = round(duration * audio_cfg['sampling_rate'])
        start_sample = round(start_time * audio_cfg['sampling_rate'])

        container = av.open(self.video_path)
        try:
            audio_stream = next((stream for stream in container.streams if stream.type == 'audio'), None)
            if audio_stream is None:
                raise RuntimeError('MP4 sample does not contain an audio stream.')

            resampler = AudioResampler(format='fltp', layout='stereo' if audio_cfg['channels'] == 2 else 'mono', rate=audio_cfg['sampling_rate'])
            chunks = []
            for packet in container.demux(audio_stream):
                for frame in packet.decode():
                    for resampled_frame in resampler.resample(frame):
                        chunks.append(torch.from_numpy(resampled_frame.to_ndarray().copy()))
            for resampled_frame in resampler.resample(None):
                chunks.append(torch.from_numpy(resampled_frame.to_ndarray().copy()))
        finally:
            container.close()

        if len(chunks) == 0:
            raise RuntimeError('MP4 sample audio stream decoded to zero frames.')
        else:
            audio_values = torch.cat(chunks, dim=-1).float()

        if audio_values.shape[0] != audio_cfg['channels']:
            if audio_values.shape[0] == 1 and audio_cfg['channels'] == 2:
                audio_values = audio_values.repeat(2, 1)
            else:
                audio_values = audio_values[:audio_cfg['channels']]

        end_sample = start_sample + target_samples
        if audio_values.shape[-1] < end_sample:
            audio_values = torch.nn.functional.pad(audio_values, (0, end_sample - audio_values.shape[-1]))
        return audio_values[:, start_sample:end_sample].contiguous()

def select_frame_indices(total_frames, original_fps, target_fps):

    accumulator_step = target_fps / original_fps
    accumulator = 0.0

    frame_idxs = [0]

    for i in range(1, total_frames):
        accumulator += accumulator_step

        if accumulator >= 1.0:
            frame_idxs.append(i)
            accumulator -= 1.0

    return frame_idxs
