"""Stage 3: turn photos and sentences into vectors with CLIP."""
import numpy as np
import torch

from .vectors import mean_vector, softmax

JUNK_PROMPTS = {
    "logo": "a photo of a logo",
    "slide": "a photo of a presentation slide on a screen",
    "screenshot": "a screenshot",
    "accidental": "a blurry photo of the floor or ceiling",
    "objects": "a photo of papers, bottles and objects lying on a table",
}
# Useful, but not a "people" moment: kept in its own group, never called junk
VENUE_PROMPTS = {
    "empty chairs": "a photo of empty chairs in a hall",
    "empty seats": "a photo of empty seats in an auditorium",
    "empty stage": "a photo of a stage with nobody on it",
    "decor": "a photo of a decorated event venue or entrance",
    "banner": "a photo of an event banner or standee",
    "building": "a photo of a building or campus",
}
GOOD_PROMPTS = {
    "speaker": "a photo of a person speaking on stage with a microphone",
    "pitch": "a photo of a founder pitching a startup to judges",
    "audience": "a photo of an audience listening to a speaker in a hall",
    "judges": "a photo of judges or investors sitting at a table listening",
    "networking": "a photo of people networking and talking at an event",
    "group": "a group photo of people smiling at an event",
    "panel": "a photo of a panel discussion on stage",
    "award": "a photo of people receiving an award or certificate on stage",
    "stall": "a photo of people at stalls at an exhibition",
}
# A speaker in front of a slide matches "a presentation slide" very well, so the
# junk prompts alone would throw good photos away. This second question fixes it.
PEOPLE_PROMPTS = [
    "a photo of people at an event",
    "a photo of a person speaking",
    "a photo of people standing and talking",
]
NO_PEOPLE_PROMPTS = [
    "a photo of an empty room with nobody in it",
    "a photo of rows of empty chairs",
    "a photo of only a screen or a poster",
]
AESTHETIC_GOOD = "a sharp, well lit, well composed professional photo"
AESTHETIC_BAD = "a badly lit, badly framed, low quality photo"


class ClipModel:
    def __init__(self, name, pretrained, device=None):
        import open_clip
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            name, pretrained=pretrained)
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(name)

    @torch.no_grad()
    def embed_images(self, images):
        batch = torch.stack([self.preprocess(im) for im in images]).to(self.device)
        v = self.model.encode_image(batch)
        return (v / v.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def embed_texts(self, texts):
        v = self.model.encode_text(self.tokenizer(texts).to(self.device))
        return (v / v.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)


def zero_shot(image_vecs, model, scale=100.0):
    """Compare every photo with every prompt. No training needed.

    Returns arrays with one value per photo:
      no_people  chance that the photo is not about people (junk or venue)
      is_venue   True if it looks more like a venue photo than like junk
      label      name of the best matching prompt
      aesthetic  how much it looks like a well-taken photo
    `scale` is CLIP's own temperature: raw cosines are very close together
    (about 0.15 to 0.35), so they are stretched before the softmax.
    """
    prompts = JUNK_PROMPTS | VENUE_PROMPTS | GOOD_PROMPTS
    labels = list(prompts)
    probs = softmax(scale * image_vecs @ model.embed_texts(list(prompts.values())).T)
    j, v = len(JUNK_PROMPTS), len(JUNK_PROMPTS) + len(VENUE_PROMPTS)
    junk, venue = probs[:, :j].sum(axis=1), probs[:, j:v].sum(axis=1)

    # Both questions must agree: it matches junk or venue prompts AND people are
    # not the subject
    people_or_not = np.stack([mean_vector(model.embed_texts(PEOPLE_PROMPTS)),
                              mean_vector(model.embed_texts(NO_PEOPLE_PROMPTS))])
    people = softmax(scale * image_vecs @ people_or_not.T)[:, 0]
    no_people = np.minimum(junk + venue, 1 - people)

    pair = model.embed_texts([AESTHETIC_GOOD, AESTHETIC_BAD])
    aesthetic = softmax(scale * image_vecs @ pair.T)[:, 0]
    return no_people, venue > junk, [labels[i] for i in probs.argmax(axis=1)], aesthetic
