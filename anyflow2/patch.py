"""Teach ComfyUI's MiniMax-H3 output layer to read AnyFlow 2.0's basis head.

The patch is installed once on the class and does nothing unless a workflow put a head in its transformer
options, so a ComfyUI that has these nodes installed samples a stock H3 exactly as before.

The head needs two things the stock layer already has: the modulated hidden state it is about to project, and
the step's place in the sampler's schedule. ``FinalLayer.forward`` receives ``sigma`` and ``sample_sigmas`` for
its own stacked-head path, so the interval is there to be read.
"""

import contextvars
import logging

from .basis import SHIFT_AUDIO, SHIFT_VIDEO

ACTIVE_STATE = contextvars.ContextVar("anyflow2_state", default=None)
_INSTALLED = False


def install():
    """Replace FinalLayer.forward with one that applies the basis head when a workflow asks for it."""
    global _INSTALLED
    if _INSTALLED:
        return
    from comfy.ldm.minimax.model import FinalLayer, _pdd_head

    original = FinalLayer.forward

    def forward(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        state = ACTIVE_STATE.get()
        if state is None:
            return original(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids)
        head, shift_v, shift_a = state

        n = self.pdd_steps
        if n != 1:
            raise ValueError(
                "AnyFlow 2.0 reads its own bases from a plain H3 head; this checkpoint already ships "
                f"{n} stacked heads"
            )
        shift, scale = self.adaln_proj(t_emb)
        out = []
        for stream, proj, seg in (("video", self.video_out, video_seg), ("audio", self.audio_out, audio_seg)):
            if proj is None:
                continue
            h = self._modulate(x, shift, scale, seg)
            out.append(head.apply(stream, h, proj(h), sigma, sample_sigmas,
                                  shift_video=shift_v, shift_audio=shift_a))
        return out

    FinalLayer.forward = forward
    _INSTALLED = True
    logging.info("AnyFlow2: MiniMax-H3 output layer can now read a basis head")


def wrapper(executor, *args, **kwargs):
    """Carries the workflow's head and stream shifts into the output layer for one model call."""
    options = kwargs.get("transformer_options")
    if options is None and len(args) > 3:
        options = args[3]
    options = options or {}
    head = options.get("anyflow2_head")
    state = None if head is None else (
        head,
        float(options.get("minimax_h3_sigma_shift_video", SHIFT_VIDEO)),
        float(options.get("minimax_h3_sigma_shift_audio", SHIFT_AUDIO)),
    )
    token = ACTIVE_STATE.set(state)
    try:
        return executor(*args, **kwargs)
    finally:
        ACTIVE_STATE.reset(token)
