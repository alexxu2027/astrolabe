"""Finding things in a photo from a text description, with Grounding DINO (Apache-2.0)."""

from __future__ import annotations

from .pins import MODELS

MODEL = "IDEA-Research/grounding-dino-base"


class Detector:
    """Finds the given phrases. Blur the photo's faces before calling it."""

    def __init__(self, phrases: list[str], half: bool = False):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.half = half and self.dev == "cuda"
        self.proc = AutoProcessor.from_pretrained(MODEL, revision=MODELS[MODEL])
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL, revision=MODELS[MODEL]).to(self.dev).eval()
        self.phrases = list(phrases)
        self.prompt = " . ".join(self.phrases) + " ."
        # Each phrase is a run of tokens between full stops; a box's score for a phrase is its best token.
        self.spans, cur = [], []
        toks = self.proc.tokenizer.convert_ids_to_tokens(self.proc.tokenizer(self.prompt)["input_ids"])
        for j, t in enumerate(toks):
            if t == ".":
                self.spans.append(cur)
                cur = []
            elif t not in ("[CLS]", "[SEP]"):
                cur.append(j)
        assert len(self.spans) == len(self.phrases), self.spans

    def __call__(self, im, lowest: float, overlap: float = 0.5) -> list[tuple]:
        """(phrase, certainty, x0, y0, x1, y1) for every box at or above `lowest`, surest first."""
        import torch
        from torchvision.ops import nms

        x = self.proc(images=im, text=self.prompt, return_tensors="pt").to(self.dev)
        with torch.no_grad(), torch.autocast(self.dev, dtype=torch.float16, enabled=self.half):
            out = self.model(**x)
        p = out.logits[0].float().sigmoid()
        score, what = torch.stack([p[:, k].max(1).values for k in self.spans], 1).max(1)
        c = out.pred_boxes[0].float() * torch.tensor([im.width, im.height] * 2, device=self.dev)
        box = torch.cat([c[:, :2] - c[:, 2:] / 2, c[:, :2] + c[:, 2:] / 2], 1)
        ok = score >= lowest
        score, what, box = score[ok], what[ok], box[ok]
        return [(self.phrases[what[k]], score[k].item(), *box[k].tolist()) for k in nms(box, score, overlap).tolist()]
