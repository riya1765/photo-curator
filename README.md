# Photo Curator

I'm part of the team that organises our college's entrepreneurship summit. After every event people keep
asking for photos in our groups. Marketing needs them for proposals, design needs them for brochures, and
someone ends up scrolling through hundreds of photos in a Drive folder. I built this to stop doing that.

## What it can do

- find all photos of one person from a single picture, with a city filter
- pick the best group photos (straight, centred, people standing properly)
- remove duplicates, blurry photos and junk, but keep venue photos separately
- learn my own folders like "Award" or "Pitches" from a few yes/no answers
- let a guest scan their face and see only their own photos

## Built with

Python, PyTorch, CLIP, OpenCV (YuNet and SFace for faces), NumPy, FastAPI, PostgreSQL, Docker.
The pages are plain HTML and JavaScript.

CLIP turns every photo into 512 numbers and SFace turns every face into 128 numbers. After that most of
the project is comparing numbers: close together means similar photos, or the same person.

## Results so far

I ran it on 1,233 photos from 6 cities, on my laptop without a GPU.

- 7,288 faces found
- one picture finds 93% of a person's other photos, with around 1.8 extra ones per search
- my own labels: 82% balanced accuracy on 4 labels, from 469 answers (guessing would be 50%)
- 106 duplicates

The 93% uses the app's own face groups as the correct answer. I still have to check it with more real people.

## Mistakes I made on the way

The first blur check rejected good photos because the hall was dark.

CLIP marked speakers as junk because of the slide behind them. Now it also checks if people are the subject.

The junk filter agreed with me on only 1 of 27 photos. Most of those were clear photos that I just didn't
like, which is not the same as junk.

The face scan was showing photos to people who weren't even in the album. It's much stricter now, and showed
nothing in all 80 tests I did after removing the person from the album.

When I asked for 25 group photos it filled the list with bad ones. Now it shows fewer.

## Running it

Python 3.10 or newer. There are no photos in this repo.

    pip install -r requirements.txt
    python -m pytest

You need three model files in a folder called `models`. Two are from
[OpenCV Zoo](https://github.com/opencv/opencv_zoo): `face_detection_yunet_2023mar.onnx` and
`face_recognition_sface_2021dec.onnx`. The third is `face_landmark.tflite`. It is inside the mediapipe 0.10.21
package (`pip download mediapipe==0.10.21 --no-deps`, then open the .whl like a zip).

Photos go in `photos/City/Event/`. Then:

    python main.py photos --out output
    python guest.py index photos
    python groups.py photos
    python guest.py serve photos

and open http://127.0.0.1:8200. If you add photos later, only the new ones are processed.

To blur faces on the pages, for screenshots, set `BLUR_FACES=1` before `guest.py serve`.

`studio.py` is for making labels, `feedback.py` counts the mistakes from real searches, and
`compare_prompts.py` tests different wordings for CLIP.

For a server, run `python make_web_copy.py photos`, copy the project over, and run
`bash deploy/setup.sh web`. I haven't put it on a public server yet.

## Privacy

These are real people's faces, so photos are never uploaded here. Guests have to do a live scan, the scan is
gone within 30 minutes, and searching for someone else needs a team code.

## Still to fix

Small or side faces get missed, one person sometimes ends up in two groups, and the closed eyes check is not
reliable with glasses.
