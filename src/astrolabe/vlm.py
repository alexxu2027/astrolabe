"""An open vision-language model as a witness: it is shown a photo and asked where it was taken.

Two questions, both answered with probabilities, not with one name:

- Country: every country's name is scored as the answer, so each one gets a probability. The
  names share their first pieces ("South Korea", "South Africa"), so they are laid out as a tree and the
  model is only run again where names split. The photo is read once.
- Place: several answers are drawn at random, each "place, country (latitude, longitude)". Where
  they agree, the map is sharp; where they scatter, it is wide.

The model runs on this PC. Its answers, and any text in a photo, are data: they are only ever
matched against country names and numbers.
"""

from __future__ import annotations

import copy
import re
import zlib

import numpy as np
from PIL import Image

from .countries import country_name

MODELS = {  # all Apache-2.0 on their own model pages (read 2026-12-24); weights are safetensors
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
}

ROWS = 12  # name splits run at once; each needs its own copy of the model's memory of the photo

PROMPTS = {
    "plain": "In which country was this photo taken? Answer with the name of the country only.",
    "clues": ("You are an expert at working out where photos were taken. Look at any writing and its language, the "
              "buildings, plants, landscape, road, vehicles, clothes and light. In which country was this photo taken? "
              "Answer with the name of the country only."),
}
PLACE = {
    "place": ("Where was this photo taken? Give your best guess even if you are unsure. Answer on one line, in exactly "
              "this form: town or place, country (latitude, longitude)"),
    "short": ("Where was this photo taken? Give your best guess even if you are unsure. Answer on one line, in exactly "
              "this form, with one decimal in the numbers: town, country (latitude, longitude)"),
}

# Other names the model may use for the same country. Their probabilities are added up.
OTHER_NAMES = {
    "US": ["USA", "United States of America"], "GB": ["UK", "England", "Scotland", "Wales", "Northern Ireland"],
    "CZ": ["Czechia"], "TR": ["Türkiye"], "NL": ["The Netherlands"], "CI": ["Côte d'Ivoire"], "CV": ["Cape Verde"],
    "MM": ["Burma"], "SZ": ["Swaziland"], "TL": ["East Timor"], "AE": ["UAE"], "BS": ["The Bahamas"],
    "GM": ["The Gambia"], "CD": ["DR Congo"], "CG": ["Congo"], "MK": ["Macedonia"], "RE": ["Reunion"], "CW": ["Curacao"],
    "BA": ["Bosnia"], "VA": ["Vatican City", "Vatican"], "KR": ["Korea"], "RU": ["Russian Federation"],
    "MO": ["Macau"], "FK": ["Falkland Islands"], "SH": ["Saint Helena"], "SJ": ["Svalbard"],
}


def names(codes) -> dict[str, list[str]]:
    return {c: list(dict.fromkeys([country_name(c), *OTHER_NAMES.get(c, [])])) for c in codes}


class Tree:
    """Token sequences laid out so that the model runs once per split, not once per name.

    A sequence's probability is the product over the splits it passes; where only one sequence is
    left, nothing remains to be decided and the rest of the name counts as certain.
    """

    def __init__(self, sequences: list[list[int]]):
        if len({tuple(s) for s in sequences}) != len(sequences):
            raise ValueError("two names have the same tokens")
        self.sequences = sequences
        after: dict[tuple, set[int]] = {}
        for s in sequences:
            for i in range(len(s)):
                after.setdefault(tuple(s[:i]), set()).add(s[i])
        self.splits = sorted((p for p, nxt in after.items() if len(nxt) > 1 or not p), key=lambda p: (len(p), p))
        self.steps = [[(self.splits.index(tuple(s[:i])), s[i]) for i in range(len(s)) if len(after[tuple(s[:i])]) > 1 or i == 0]
                      for s in sequences]

    def score(self, logp: np.ndarray) -> np.ndarray:
        """logp[k, token]: the model's log probabilities after split k. Returns one log probability per sequence."""
        return np.array([sum(logp[k, t] for k, t in steps) for steps in self.steps])


_LINE = re.compile(r"\(?\s*(-?\d{1,3}(?:\.\d+)?)\s*°?\s*([NSns])?\s*,\s*(-?\d{1,3}(?:\.\d+)?)\s*°?\s*([EWew])?\s*\)?")


def parse_place(text: str) -> tuple[str, float, float] | None:
    """(words before the position, latitude, longitude), or None if there is no usable position."""
    line = text.strip().split("\n")[0]
    for m in _LINE.finditer(line):
        lat, lon = float(m[1]), float(m[3])
        lat = -abs(lat) if (m[2] or "").upper() == "S" else lat
        lon = -abs(lon) if (m[4] or "").upper() == "W" else lon
        if abs(lat) <= 90 and abs(lon) <= 180 and (lat, lon) != (0.0, 0.0):
            return line[:m.start()].strip(" ,"), lat, lon
    return None


def fit_inside(im: Image.Image, max_pixels: int) -> Image.Image:
    im = im.convert("RGB")
    s = (max_pixels / (im.width * im.height)) ** 0.5
    return im if s >= 1 else im.resize((max(32, round(im.width * s)), max(32, round(im.height * s))), Image.LANCZOS)


class Witness:
    """The model, in 4 bits (nf4) or as published, on the graphics card."""

    def __init__(self, model_id: str, codes: list[str], four_bit: bool = True, max_pixels: int = 768 * 768,
                 cache_dir: str | None = None):
        import torch
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        kw = {"revision": MODELS[model_id], "cache_dir": cache_dir, "trust_remote_code": False}
        # The output layer stays as it is when it shares its weights with the word table, which isn't quantised.
        tied = AutoConfig.from_pretrained(model_id, **kw).tie_word_embeddings
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                               llm_int8_skip_modules=["visual", "lm_head"] if tied else ["visual"]) if four_bit else None
        self.torch, self.max_pixels, self.codes = torch, max_pixels, list(codes)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, use_safetensors=True, quantization_config=q, device_map={"": 0}, **kw).eval()
        if not tied:  # the word table is only looked up in, so it can stay in ordinary memory (2 GB for the 9B model)
            table = self.model.get_input_embeddings().to("cpu")
            table.register_forward_pre_hook(lambda m, x: (x[0].cpu(),))
            table.register_forward_hook(lambda m, x, y: y.to("cuda"))
            torch.cuda.empty_cache()
        self.processor = AutoProcessor.from_pretrained(model_id, **kw)
        self.tok = self.processor.tokenizer
        self.end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.owner, seqs = [], []
        for c, ns in names(self.codes).items():
            for n in ns:
                self.owner.append(self.codes.index(c))
                seqs.append([*self.tok.encode(n, add_special_tokens=False), self.end])
        self.tree = Tree(seqs)

    def _read(self, im: Image.Image | None, prompt: str):
        """Run the photo and the question once. Returns the log probabilities of the next token and the cache."""
        content = ([{"type": "image"}] if im is not None else []) + [{"type": "text", "text": prompt}]
        text = self.processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                                  tokenize=False, enable_thinking=False)
        x = self.processor(text=[text], images=None if im is None else [fit_inside(im, self.max_pixels)],
                           return_tensors="pt").to("cuda")
        if im is None:
            self.model.model.rope_deltas = None  # left over from the last photo
        out = self.model(**x, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1].float().log_softmax(-1), out.past_key_values

    def _copies(self, cache, n: int):
        cache = copy.deepcopy(cache)
        cache.reorder_cache(self.torch.zeros(n, dtype=self.torch.long, device="cuda"))
        return cache

    def countries(self, im: Image.Image | None, prompt: str) -> np.ndarray:
        """Log probability that the answer is each country, in the order of `codes` (not made to sum to 1)."""
        torch = self.torch
        with torch.inference_mode():
            first, cache = self._read(im, prompt)
            splits = self.tree.splits[1:]  # the first is the empty one
            logp = [first.cpu()]
            for k in range(0, len(splits), ROWS):  # they are sorted by length, so little is wasted on padding
                part = splits[k:k + ROWS]
                width = max(map(len, part))
                ids = torch.tensor([[*p, *[self.end] * (width - len(p))] for p in part], device="cuda")
                out = self.model(input_ids=ids, cache=self._copies(cache, len(part)), use_cache=True)
                last = torch.tensor([len(p) - 1 for p in part], device="cuda")
                logp.append(out.logits[torch.arange(len(part), device="cuda"), last].float().log_softmax(-1).cpu())
            s = self.tree.score(torch.cat(logp).numpy())
        total = np.full(len(self.codes), -np.inf)
        np.logaddexp.at(total, self.owner, s)
        return total

    def write(self, im: Image.Image, prompt: str, longest: int = 160) -> str:
        """The single likeliest answer, word by word. Stops when the last two lines are empty or repeat each other."""
        torch, out = self.torch, []
        with torch.inference_mode():
            logp, cache = self._read(im, prompt)
            for _ in range(longest):
                t = int(logp[0].argmax())
                if t == self.end:
                    break
                out.append(t)
                if "\n" in self.tok.decode([t]):
                    last = [(x.partition(":")[2] if ":" in x else x).strip() for x in self.tok.decode(out).rstrip().split("\n")[-2:]]
                    if len(last) == 2 and last[0] == last[1]:
                        break
                r = self.model(input_ids=torch.tensor([[t]], device="cuda"), cache=cache, use_cache=True)
                logp, cache = r.logits[:, -1], r.past_key_values
        return self.tok.decode(out).strip()

    def places(self, im: Image.Image, prompt: str, seed: str, n: int = 16, temperature: float = 0.7,
               top: float = 0.95, longest: int = 40, enough: float = 0.85) -> list[str]:
        """n answers drawn at random, from the likeliest words that together hold `top` of the probability.

        The same photo and seed give the same answers. Drawing stops once a share `enough` of them is finished; one
        that was cut off comes back empty, because half a number would point to the wrong place.
        """
        torch = self.torch
        g = torch.Generator("cuda").manual_seed(zlib.crc32(seed.encode()))
        with torch.inference_mode():
            logp, cache = self._read(im, prompt)
            cache, logp = self._copies(cache, n), logp.expand(n, -1)
            done, out = torch.zeros(n, dtype=torch.bool, device="cuda"), []
            for _ in range(longest):
                p, at = (logp / temperature).softmax(-1).topk(200)
                p = p * (p.cumsum(-1) - p < top)
                t = at.gather(1, torch.multinomial(p, 1, generator=g))[:, 0]
                t = torch.where(done, self.end, t)
                done |= t == self.end
                out.append(t)
                if float(done.float().mean()) >= enough:
                    break
                r = self.model(input_ids=t[:, None], cache=cache, use_cache=True)
                logp, cache = r.logits[:, -1].float(), r.past_key_values
        return [self.tok.decode([int(t) for t in row if t != self.end]).strip() if ok else ""
                for row, ok in zip(torch.stack(out, 1).cpu(), done.tolist())]


# ---------- from answers to a map ----------

def country_probs(logp, blank=None, temperature: float = 1.0, minus_blank: float = 0.0) -> np.ndarray:
    """Probabilities that sum to 1. `minus_blank` takes away (part of) what the model says without a photo."""
    s = np.asarray(logp, float)
    if minus_blank:
        s = s - minus_blank * np.asarray(blank, float)
    s = s / temperature
    s = np.exp(s - s.max(axis=-1, keepdims=True))
    return s / s.sum(axis=-1, keepdims=True)


def answer_map(probs: dict[str, float], drawn: list[str], country_cells: dict, base, background: float,
               place_share: float = 0.0, bandwidth_km: float = 100.0):
    """One photo's map: a share spread around the places drawn, the rest over whole countries.

    An answer without a usable position gives its part of the share back to the countries.
    """
    from .fusion import country_map
    from .hexmap import HexMap, from_points

    whole = country_map(probs, country_cells, background, base)
    spots = [p[1:] for p in map(parse_place, drawn) if p]
    share = place_share * len(spots) / max(len(drawn), 1)
    if not share:
        return whole
    lats, lons = zip(*spots)
    near = from_points(lats, lons, np.ones(len(spots)), res=base.res, bandwidth_km=bandwidth_km, background=background, base=base)
    cells, where = np.unique(np.concatenate([whole.cells, near.cells]), return_inverse=True)
    p = np.bincount(where, np.concatenate([whole.probs * (1 - share), near.probs * share]))
    order = np.argsort(-(p + background * base.values(cells)), kind="stable")
    return HexMap(res=base.res, cells=cells[order], probs=p[order], background=background, base=base)
