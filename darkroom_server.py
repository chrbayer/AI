#!/usr/bin/env python3
"""Photo editing for the phone — a page in front of llmctl's image API.

    GET  /darkroom                the page (darkroom.html), made for a phone, two columns on a desk
    GET  /darkroom/api/status     ComfyUI and the image API: up, down, starting, stopping
    POST /darkroom/api/comfy      {"action": "start"|"stop"}: llmctl starts or stops ComfyUI
    GET  /darkroom/api/actions    what the page offers, and which of it ComfyUI can do now
    GET  /darkroom/api/prompts    the library of prompts (darkroom_prompts.json) and the user's own, searched on the page
    POST /darkroom/api/prompts    {"title", "action", "text", "options"}: keep one of the user's own
    DELETE /darkroom/api/prompts/<id>
    POST /darkroom/api/jobs       multipart: image (or from=<job id>), action, quality, text, n; action=music: model, lyrics, style, …
    GET  /darkroom/api/jobs       the jobs of the history: the newest RECENT, the starred and the running
    GET  /darkroom/api/archive    all jobs, searched and filtered: q, action, kind, star, failed, since, until, offset, limit
    GET  /darkroom/api/jobs/<id>  one job
    GET  /darkroom/api/jobs/<id>/<input|result>[?thumb=1][&download=1]
    POST /darkroom/api/jobs/<id>/cancel   stop a job that waits or runs
    DELETE /darkroom/api/jobs/<id>
    GET  /darkroom/api/push       the server's key for pushManager.subscribe
    POST /darkroom/api/push       a browser's subscription: told when a job is done
    DELETE /darkroom/api/push/<id>

Unlike the image API it does not belong to the ComfyUI slot: it runs on its own
(`llmctl darkroom enable`, a user service with its own tunnel), so the page is
there with ComfyUI stopped and can start it. A job runs here, not in the
browser: the picture goes up once, the server sends it to the image API and
keeps the result, so a phone that locks its screen or loses the network finds
it done when it comes back. One job at a time, as ComfyUI works through them
anyway.
"""
import argparse
import base64
import importlib.util
import io
import json
import math
import os
import queue
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import wave
import zipfile
from pathlib import Path

import requests
from flask import Flask, Response, jsonify, request, send_file

from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps

try:
    import webpush                      # needs `cryptography`; without it, no notifications
except ImportError:
    webpush = None

app = Flask(__name__)
ARGS = argparse.Namespace()
PAGE = Path(__file__).with_name("darkroom.html")
PROMPTS = Path(__file__).with_name("darkroom_prompts.json")

# Qwen-Image Edit works at the picture's own size, and its time grows faster
# than the pixels: a weather change took 151 s at 1.6 MP, 62 s at 1.0 MP and
# 33 s at 0.7 MP (warm) — 1.0 MP as sharp as 1.6, 0.7 MP softer and its
# framing shifted. The ControlNet workflows scale to 1 MP themselves.
EDIT_PIXELS = 1_050_000
CHANGED = 28                         # of 255: more than a model shifts what it leaves alone

# What the page offers. model: (fast, best) — the image API's names; max_side /
# max_pixels: what the picture is brought down to first (SeedVR2 enlarges by 4,
# Qwen-Image edits at the picture's own size). text: whether the user writes
# something, and what it becomes.
ACTIONS = {
    "colorize": {
        "label": "Kolorieren", "hint": "Schwarzweiß wird Farbe",
        "model": ("qwen-image-21-colorize-turbo", "qwen-image-21-colorize"),
        "prompt": "The same photograph in natural colour, realistic skin tones, colour film",
        "text": "optional", "text_label": "Farben vorgeben (optional, englisch) — wirkt aufs ganze Bild",
        "text_placeholder": "z. B. blue sky, green trees",
        "max_side": 2048, "seconds": (30, 90),
    },
    # Naming no people, as Scharf machen learnt: the wedding couple and the farm
    # family kept their faces as well as with "Keep the people, their faces"; an
    # old room and the ice cave got nothing added, with either.
    "restore": {
        "label": "Restaurieren", "hint": "Kratzer, Flecken, Rauschen weg",
        "model": ("qwen-image-21-turbo", "qwen-image-21"),
        "prompt": ("Restore this old photograph: remove scratches, dust, stains, creases and noise, "
                   "sharpen it gently. Change nothing else: do not add, remove or redraw anything; "
                   "the composition and the colours stay exactly as they are."),
        "text": None, "max_pixels": EDIT_PIXELS, "seconds": (40, 120),
    },
    # A dim photo, shaken or someone moving. Tried on one (two girls dancing at
    # dusk, 887×1183): Restaurieren left the blur, Gesichter redrew the faces
    # but changed one, Vergrößern sharpened the texture and kept the blur —
    # this prompt on Qwen-Image Edit made both faces sharp and true — not every
    # time, so it offers variants to keep the best of. A hand that is only a
    # smear stays one: Übermalen for that.
    "sharpen": {
        "label": "Scharf machen", "hint": "Verwackelt, bewegt, verrauscht",
        "model": ("qwen-image-21-turbo", "qwen-image-21"),
        # Naming no people: the prompt that spoke of "the people's faces, hands and arms" drew
        # people into a photo of an ice cave that had none, into its bright spot — at three
        # seeds of three, also told "add no people"; this one drew none (Turbo and Heretic),
        # and still made a shaken person sharp and a snow leopard crisper.
        "prompt": "Sharpen this photo and reduce its noise. Change nothing else: do not add, remove or redraw anything.",
        "variants": True, "text": None, "max_pixels": EDIT_PIXELS, "seconds": (40, 120),
    },
    # A photo taken in the dark — a cave, a room at night, a park at dusk. Tried
    # on the ice cave and on a park, a street and a room made 5 stops darker
    # with noise: lifted by curves and CLAHE (OpenCV) they came out grey and flat,
    # smeared by the denoising; this asks Qwen-Image Edit, and they came back
    # bright with their colours, the waving man as he was, nothing added. Asked
    # only for "a good exposure", it lifted the cave a little and kept its gloom;
    # "a lot, as if in bright light" made it bright too.
    "brighten": {
        "label": "Aufhellen", "hint": "Zu dunkel, Nacht, Höhle, Innenraum",
        "model": ("qwen-image-21-turbo", "qwen-image-21"),
        "prompt": ("Brighten this dark photo a lot, as if it had been taken in bright light: lift the shadows and "
                   "the midtones so that everything in it is clearly visible, with natural contrast and colours. "
                   "Change nothing else: do not add, remove or redraw anything."),
        "variants": True, "text": None, "max_pixels": EDIT_PIXELS, "seconds": (40, 120),
    },
    # Hard shadows cast on a face, a page, people: blinds' stripes across a man,
    # face and wall; the photographer's head and arm on a book; a tree's long
    # shadow over a family on a lawn (generated pictures, seed 1). Turbo and
    # Edit took all three out, the faces kept and the head over the book left
    # dark — a thing, not a shadow; 50-54 s each.
    # But they lift the whole picture with it: a doll half in shade on a table
    # came back at mean brightness 146 instead of 99, its saturation 134 down
    # to 95, the man behind the blinds lost a quarter of his colour. Asking to
    # keep brightness and saturation made it brighter still (160) on all four
    # pictures and both models, so the prompt stays and keep_tones() puts the
    # tones back afterwards (1.107.2).
    "shadow": {
        "label": "Schatten entfernen", "hint": "Harte Schatten auf Gesicht, Seite, Leuten",
        "model": ("qwen-image-21-turbo", "qwen-image-21"),
        "prompt": ("Remove the shadows from this photo: the hard shadows cast on faces, people, objects and "
                   "surfaces disappear, as if the scene had been lit by soft, even light from all sides. Keep the "
                   "colours, textures and all details of the shadowed areas, and change nothing else: do not add, "
                   "remove or redraw anything."),
        "variants": True, "text": None, "max_pixels": EDIT_PIXELS, "seconds": (55, 120),
        "keep_tones": True,
    },
    # Through a pane of glass: the haze and the light spots go, and with
    # luck the reflected photographer too. Tried on a monkey at a zoo window,
    # two variants each: the haze went and the contrast came back on both;
    # Turbo (70 s) took the reflected hands out as well, Edit (78 s) kept them;
    # the hoodie's cords on the fur stayed on all four — Übermalen for those.
    # Entfernen, told what the reflection showed, dressed the monkey in the
    # red hoodie instead. It names nothing that may not be there: with "the
    # subject, its face" and "reflected people" gone, the reflected hand still
    # went and a room behind hazy glass came out clear, as before, with nothing added.
    "glass": {
        "label": "Spiegelung entfernen", "hint": "Durch eine Glasscheibe fotografiert",
        "model": ("qwen-image-21-turbo", "qwen-image-21"),
        "prompt": ("Remove the reflections of the glass pane this photo was taken through — whatever is mirrored "
                   "in it, the light spots — and the milky haze over the whole picture. Keep everything behind the "
                   "glass exactly as it is, now clear and with full contrast, as if photographed without glass; "
                   "add nothing."),
        "variants": True, "text": None, "max_pixels": EDIT_PIXELS, "seconds": (40, 120),
    },
    # Thorough: FLUX.2 klein's detailer, which redraws small faces (a group
    # photo) where Qwen-Image's repaints a smear.
    "detail": {
        "label": "Gesichter", "hint": "Gesichter und Hände nachzeichnen",
        "model": ("qwen-image-21-detailer", "flux2-klein-9b-detailer"),
        "prompt": "", "text": None, "max_pixels": 2_400_000, "seconds": (60, 90),
    },
    "upscale": {
        "label": "Vergrößern", "hint": "4× größer und schärfer",
        "model": ("seedvr2-7b-upscale", "seedvr2-7b-upscale"),
        # 4x of a 1024 side to 4096: 142-145 s each, the 7B's ~20 s setup included
        "prompt": "", "text": None, "max_side": 1024, "seconds": (145, 145),
    },
    "background": {
        "label": "Freistellen", "hint": "Hintergrund entfernen",
        "model": ("birefnet-background-removal", "birefnet-matting-background-removal"),
        "prompt": "", "text": None, "max_side": 2048, "png": True, "seconds": (10, 20),
    },
    # An instruction edit, not Inpaint: a mask in the shape of a person gets
    # another person painted into it; told to remove one, Qwen-Image Edit fills
    # in the beach behind (tried: 45 s, German words as well as English).
    "remove": {
        "label": "Entfernen", "hint": "Etwas aus dem Bild nehmen",
        "model": ("qwen-image-21-turbo", "qwen-image-21"),
        # "Entferne Teile einer Person mit Lampe am linken Bildrand" alone completed
        # the person, at two seeds of two; asked to leave nothing of it and fill in
        # what is behind, it was gone at both (in German and in English alike).
        "prompt": "Entferne {} vollständig aus dem Foto, so dass nichts davon übrig bleibt, und fülle die Stelle "
                  "mit dem, was dahinter ist. Alles andere bleibt genau so, wie es ist.",
        "prompt_en": "Remove {} completely from the photo, so that nothing of it is left, and fill the spot with "
                     "what is behind it. Everything else stays exactly as it is.",
        "variants": True, "text": "fill", "text_label": "Was soll weg?",
        "text_placeholder": "z. B. die Person, den Mülleimer, die Stromleitungen",
        # With a marking: the same instruction, told on the marked spot with
        # its surroundings, and only the spot taken over (run_marked). The thing
        # is named all the same — of four things marked with a finger (a man, a
        # dog, one of several poles, a far walker) all went cleanly when named;
        # unnamed, by a coloured hole, a red marking or a blurred spot,
        # at most three did, and a man or a dog came back as another one.
        "mask": "optional", "marked_side": 2048,
        "max_pixels": EDIT_PIXELS, "seconds": (45, 120),
    },
    # The model is the user's (EDIT_MODELS), and a second picture may come along.
    "edit": {
        "label": "Ändern", "hint": "In eigenen Worten, auch mit 2 Fotos",
        "model": ("qwen-image-21-turbo", "qwen-image-21"),
        "prompt": "", "variants": True, "text": "prompt", "text_label": "Was soll sich ändern?",
        "text_placeholder": "z. B. Mach den Himmel abendrot – oder mit 2 Fotos: "
                            "Setze die Person aus Bild 1 in die Szene aus Bild 2",
        "max_pixels": EDIT_PIXELS, "seconds": (45, 150), "models": True, "second": True,
    },
    # Outpaint: the picture is scaled to ~0.8 MP and padded; the prompt describes
    # the whole wider scene (its own, unless the user writes one).
    "expand": {
        "label": "Erweitern", "hint": "Mehr Rand ums Bild",
        "model": ("qwen-image-21-outpaint-turbo", "qwen-image-21-outpaint"),
        "prompt": "A wide panoramic photograph of the whole scene, continuing naturally beyond the frame",
        "variants": True, "text": "replace", "text_label": "Die ganze Szene beschreiben (optional)",
        "text_placeholder": "z. B. Ein Strand bei Sonnenuntergang mit Dünen",
        "max_side": 2048, "seconds": (30, 80), "sides": True,
    },
    # Inpaint inside a mask painted with a finger: transparent where to redraw.
    "paint": {
        "label": "Übermalen", "hint": "Stelle markieren, neu malen",
        "model": ("qwen-image-21-inpaint-crop-turbo", "qwen-image-21-inpaint-crop"),
        "prompt": "", "variants": True, "text": "prompt", "text_label": "Was soll an die markierte Stelle?",
        "text_placeholder": "z. B. ein roter Strohhut, eine Vase mit Sonnenblumen",
        # One word ("rot") left a grey hat grey, with Form behalten as well.
        "short_hint": (2, "Nenne das Ding ganz – „ein roter Hut“ statt nur „rot“ –, oder tippe ✨ Ausbauen."),
        "max_side": 2048, "seconds": (35, 90), "mask": True,
        # Form behalten: the photo's edges steer the repaint — a coat masked to be
        # red leather stays the same coat, buttons and folds, in red leather. Only
        # if all of it is marked: half a coat stayed black.
        "keep": ("qwen-image-21-canny-inpaint-turbo", "qwen-image-21-canny-inpaint"),
    },
    # Pulls one named thing out of the picture (Qwen-Image Layered Control at
    # 640 px): the first layer, the thing alone on transparency.
    "cutout": {
        "label": "Ausschneiden", "hint": "Ein Ding als PNG, ohne Rest",
        "model": ("qwen-image-layered-control", "qwen-image-layered-control"),
        "prompt": "", "text": "prompt", "text_label": "Was soll ausgeschnitten werden?",
        "text_placeholder": "z. B. die Gitarre, die Frau, das rote Auto",
        "max_side": 1024, "png": True, "layers": 2, "seconds": (120, 120),
    },
    # The ControlNet workflows: something new on the photo's pose, layout or
    # lines. Z-Image Turbo's came out crisper than Qwen-Image's Turbo; the
    # thorough one is Qwen-Image at 14 steps. Both want the new scene described
    # in full: "als Raumschiff-Quartier" alone left the living room as it was.
    "pose": {
        "label": "Pose übernehmen", "hint": "Jemand anderes, gleiche Haltung",
        "model": ("z-image-turbo-pose-control", "qwen-image-21-pose-control"),
        "prompt": "", "variants": True, "text": "prompt", "text_label": "Wer oder was soll so dastehen, und wo?",
        "text_placeholder": "z. B. eine Tänzerin im roten Kleid auf einer Bühne",
        "max_pixels": EDIT_PIXELS, "seconds": (45, 75),
    },
    # Depth on Qwen-Image Turbo: Z-Image's made an untidy garden neon-green
    # mush and a living room's windows black panels, Qwen-Image's a tended
    # garden and the bright windows kept (27 s).
    "restyle": {
        "label": "Neu gestalten", "hint": "Gleicher Raum, anderer Stil",
        "model": ("qwen-image-21-depth-control-turbo", "qwen-image-21-depth-control"),
        "prompt": "", "variants": True, "text": "prompt", "text_label": "Wie soll es jetzt aussehen?",
        "text_placeholder": "z. B. dasselbe Wohnzimmer als gemütliche Almhütte aus altem Holz, "
                            "Kamin, rote Teppiche – je genauer, desto besser",
        "short_hint": (5, "Kurze Angaben wirken oft kaum: „Als Almhütte“ machte ein Wohnzimmer nur dunkler. "
                          "Nenne Materialien, Farben und Licht – oder tippe ✨ Ausbauen."),
        "max_pixels": EDIT_PIXELS, "seconds": (30, 75),
    },
    # Qwen-Image Edit, which sees the photo: the ControlNet (Canny) saw only its
    # edges, so a blonde child in a grey hat came back red-haired in a yellow
    # one, the face a stranger's, and without colour words a pale line drawing.
    "art": {
        "label": "Als Kunstwerk", "hint": "Aquarell, Zeichnung, Comic …",
        "model": ("qwen-image-21-turbo", "qwen-image-21"),
        "prompt": "", "variants": True, "text": "optional", "text_label": "Sonst noch etwas? (optional)",
        "text_placeholder": "z. B. wie in einem Kinderbuch, der Hintergrund als Sommerwiese",
        "max_pixels": EDIT_PIXELS, "seconds": (65, 150), "styles": True,
    },
    # LTX-2.5: the picture comes to life as a clip with sound; with a second
    # picture the clip runs from the first to it (First-Last Frame). Fast takes
    # the first stage alone, at half the size. seconds: for 5 s of clip.
    "animate": {
        "label": "Animieren", "hint": "Kurzes Video mit Ton",
        "model": ("ltx-25-video", "ltx-25-video"), "video": True,
        "prompt": ("The scene comes to life with natural, gentle movement; the people move naturally "
                   "and keep their faces. The camera holds still."),
        "text": "replace", "text_label": "Was soll passieren? (optional)",
        "text_placeholder": "z. B. Sie lacht und winkt in die Kamera, die Wellen rollen heran",
        "max_side": 1536, "seconds": (90, 380), "end_seconds": (160, 900), "second": True,
        "second_label": "Endbild (optional) – das Video läuft dorthin",
    },
    # LTX-2.5 Talking: the picture speaks or sings along to a voice recorded on
    # the phone, the clip as long as the voice. seconds: for 5 s of voice.
    "talk": {
        "label": "Sprechen lassen", "hint": "Das Foto spricht deine Aufnahme oder deinen Text",
        "model": ("ltx-25-talking", "ltx-25-talking"), "video": True, "audio": True,
        "prompt": ("The person speaks the words clearly and naturally, lips moving exactly with the voice, "
                   "small natural head movements and facial expressions. The camera holds still."),
        "text": "replace", "text_label": "Wie soll es wirken? (optional)",
        "text_placeholder": "z. B. Sie erzählt fröhlich und lacht zwischendurch",
        "max_side": 1536, "seconds": (105, 380),
    },
    # Singen lassen: a song made from the user's lyrics (ACE-Step, through the
    # image API), sung by the picture in sections of SECTION s, each from the
    # photo (LTX makes 10 s a clip at most), joined, the song underneath. LTX
    # hears the voice alone (the Talking workflow's Gesang abtrennen): from the
    # whole song the singer kept her mouth shut. seconds: for 5 s of song —
    # 10 s took 210 s fast, 1444 s best (832×1088).
    "sing": {
        "label": "Singen lassen", "hint": "Das Foto singt ein Lied mit deinem Text",
        "model": ("ltx-25-talking", "ltx-25-talking"), "video": True, "audio": True, "song": True,
        "prompt": ("The person sings the song with feeling, lips moving exactly with the words, small natural "
                   "head movements and facial expressions. The camera holds still."),
        "text": "replace", "text_label": "Wie soll es wirken? (optional)",
        "text_placeholder": "z. B. Er singt mit geschlossenen Augen und wiegt den Kopf",
        "max_side": 1536, "seconds": (105, 720),
    },
}
# How the page groups the actions.
# Rezepte: several actions one after the other, each on the result of the one
# before — a job each, the later ones waiting for theirs ("after"), so each
# step has its card, its cancel and its time; a push only at the end.
RECIPES = {
    "recipe-old": {"label": "Altes Foto aufbereiten", "hint": "Restaurieren → Kolorieren → Vergrößern",
                   "steps": ["restore", "colorize", "upscale"]},
    "recipe-alive": {"label": "Altes Foto lebendig", "hint": "Restaurieren → Kolorieren → Animieren",
                     "steps": ["restore", "colorize", "animate"]},
    "recipe-print": {"label": "Zum Drucken", "hint": "Gesichter → Vergrößern", "steps": ["detail", "upscale"]},
    "recipe-blur": {"label": "Verwackeltes Foto retten", "hint": "Scharf machen → Vergrößern",
                    "steps": ["sharpen", "upscale"]},
}
GROUPS = [("Verbessern", ["colorize", "restore", "brighten", "shadow", "sharpen", "glass", "detail", "upscale"]),
          ("Verändern", ["background", "cutout", "remove", "paint", "edit", "expand"]),
          ("Neu erschaffen", ["pose", "restyle", "art"]),
          ("Video", ["animate", "talk", "sing"]),
          ("Rezepte", list(RECIPES))]
# Als Kunstwerk: the style, and the instruction it makes for Qwen-Image Edit.
# Colour styles keep the photo's colours; the pencil drawing is grey. They name
# no people: "Keep … the people and their features" painted three into an ice
# cave as a watercolour; "everything in it … add nothing" none, and a man waving
# came out as alike as before.
KEEP_ALL = "Keep the composition and everything in it with its colours; add nothing."
KEEP_LINES = "Keep the composition and everything in it; add nothing."
STYLES = {
    "watercolour": ("Aquarell", "a delicate watercolour painting, soft washes of colour on textured paper", KEEP_ALL),
    "pencil": ("Bleistift", "a detailed pencil drawing, graphite on white paper, fine hatching", KEEP_LINES),
    "oil": ("Ölgemälde", "an impressionist oil painting, visible brush strokes, rich colours", KEEP_ALL),
    "comic": ("Comic", "a colourful comic book illustration, bold ink outlines, flat vivid colours", KEEP_ALL),
    "anime": ("Anime", "a colourful anime illustration: cel shading, clean line art, anime key visual style", KEEP_ALL),
}
# Fehler suchen and Reparieren: the image API's /repair machinery for a
# generated picture. The vision model (flash) and Inpaint do not fit
# together: it is started for the check and stopped after, if it was not
# running before. Repaired on crops (Inpaint Crop): the box 2.5 times over,
# grown by MARGIN; boxes whose crops meet go in one run, the others one after
# the other, each on the last result.
REPAIR_MODEL = ("qwen-image-21-inpaint-crop-turbo", "qwen-image-21-inpaint-crop")
CROP_CONTEXT, MARGIN = 2.5, 16
# Sprechen lassen: the longest voice, in seconds.
VOICE_MAX = 10
# … or from a text: the image API speaks it in a voice of `llmctl voice`
# (Qwen3-TTS on the ComfyUI already running, ~5 s for a sentence). About 15
# characters a second: 150 fill the 10 s.
SPEAK_MAX = 150
DESCRIBE_MAX = 200                # a voice described for Sprechen lassen
# Singen lassen: how long a song may be, the sections it is sung in, and the
# styles and voices offered — ACE-Step's tags, as the page names them.
SONG_MAX = 60
SECTION = 10
# Each section but the last ends on the photo again (a guide at its last frame,
# this strong), as the next starts on it: no jump where they join. Going on
# from the last frame instead drifted — after 30 s another girl, mirrored glasses.
SECTION_END = 0.7
FPS = 24                             # LTX-2.5's clips
LYRICS_MAX = 1200
SONG_STYLES = {
    "kinderlied": ("Kinderlied", "cheerful children's song, acoustic guitar, hand claps, glockenspiel"),
    "pop": ("Pop", "upbeat modern pop, synths, catchy chorus"),
    "ballade": ("Ballade", "emotional pop ballad, piano, soft strings"),
    "schlager": ("Schlager", "German schlager, four-on-the-floor beat, accordion, sing-along chorus"),
    "rock": ("Rock", "energetic rock, electric guitars, drums"),
    "jazz": ("Jazz", "swinging jazz, upright bass, brushed drums, piano"),
}
SONG_VOICES = {"frau": ("Frauenstimme", "female vocals"), "mann": ("Männerstimme", "male vocals"),
               "kind": ("Kinderstimme", "child vocals")}
# Musik: a piece of its own, not a picture's. The models, as the page offers
# them; seconds: (loading and the rest, per second of music), measured 2026-12-26.
MUSIC_MODELS = {
    "song": {"label": "Lied", "hint": "Gesang, klar und schnell", "model": "ace-step-15-xl-turbo",
             "sings": True, "fine": True, "seconds": (5, 0.27)},
    "song2": {"label": "Lied, andere Machart", "hint": "YuE2, nur nichtkommerziell", "model": "yue2-text2music",
              "sings": True, "seconds": (10, 0.8)},
    "instrumental": {"label": "Instrumental", "hint": "Musik ohne Gesang, Loops, Geräusche",
                     "model": "stable-audio-3-medium", "seconds": (5, 0.1)},
}
MUSIC_LENGTHS = (10, 20, 30, 60, 90, 120, 180, 240)
MUSIC_LYRICS_MAX = 4000
MUSIC_STYLES = dict(SONG_STYLES, **{
    "folk": ("Folk", "warm acoustic folk, fingerpicked guitar, harmonica"),
    "hiphop": ("Hip-Hop", "modern hip-hop, deep bass, crisp drums, rhythmic delivery"),
    "dance": ("Dance", "energetic electronic dance music, four-on-the-floor, bright synths"),
    "metal": ("Metal", "heavy metal, distorted guitars, double bass drums"),
})
INSTRUMENTAL_STYLES = {
    "film": ("Filmmusik", "cinematic orchestral score, strings, brass, timpani"),
    "klavier": ("Klavier", "solo piano, intimate, expressive"),
    "gitarre": ("Akustikgitarre", "solo acoustic guitar, fingerpicked, warm"),
    "lofi": ("Lo-Fi", "lo-fi hip-hop, mellow electric piano, dusty drums, vinyl crackle"),
    "ambient": ("Ambient", "calm ambient, slow evolving pads, no drums"),
    "elektro": ("Elektronisch", "melodic electronic music, synth arpeggios, steady beat"),
    "jazz": ("Jazz", "swinging jazz trio, upright bass, brushed drums, piano"),
    "rock": ("Rock", "instrumental rock, electric guitars, bass, drums"),
}
MUSIC_LANGUAGES = {"de": "Deutsch", "en": "Englisch"}
# What Stable Audio is to make; a style only for music.
MUSIC_CATEGORIES = {"music": "Musikstück", "instrument": "Einzelnes Instrument", "sfx": "Geräusch"}
MUSIC_BPM = (40, 220)
MUSIC_KEYS = [f"{n} {m}" for n in ("C", "D", "E", "F", "G", "A", "B") for m in ("major", "minor")]
# Animieren with an end picture.
FIRST_LAST = "ltx-25-first-last-frame"
# Animieren and the video model of Erzeugen: how long a clip may be.
CLIP_SECONDS = (3, 5, 8)
# Ändern: which model. images: how many pictures its workflow takes.
EDIT_MODELS = {
    "qwen-image-21-turbo": {"label": "Qwen-Image Turbo", "hint": "schnell, 2 Fotos", "images": 2, "seconds": 60},
    "qwen-image-21": {"label": "Qwen-Image", "hint": "gründlicher, 2 Fotos", "images": 2, "seconds": 150},
    "flux2-klein-9b": {"label": "FLUX.2 klein", "hint": "lebendig, 1 Foto", "images": 1, "seconds": 65},
    "flux2-dev-turbo": {"label": "FLUX.2 dev Turbo", "hint": "beste Qualität, langsam", "images": 2, "seconds": 300},
}
# Erzeugen: the text-to-image workflows, as the README compares them.
GEN_MODELS = {
    "z-image-turbo": {"label": "Z-Image Turbo", "hint": "natürliche Fotos", "seconds": 30},
    "flux2-klein-9b": {"label": "FLUX.2 klein", "hint": "lebendig, warmes Licht", "seconds": 40},
    "qwen-image-21": {"label": "Qwen-Image", "hint": "Schrift im Bild", "seconds": 55},
    "z-image": {"label": "Z-Image", "hint": "mehr Abwechslung, Stile", "seconds": 110},
    "flux2-dev-turbo": {"label": "FLUX.2 dev Turbo", "hint": "fast wie dev", "seconds": 150},
    "flux2-dev": {"label": "FLUX.2 dev", "hint": "beste Qualität", "seconds": 300},
    # A clip from a prompt: Z-Image Turbo makes the first frame, LTX-2.5 animates
    # it. LTX from text alone drifts with a short prompt — two seeds of three made
    # a film still of a man instead of the tram asked for.
    "ltx-25-video": {"label": "LTX-2.5 Video", "hint": "Startbild, dann Clip mit Ton", "seconds": 430, "fast_seconds": 130,
                     "video": True, "frame_model": "z-image-turbo"},
}
# Erzeugen with a reference picture: the edit workflows, told to take over only
# the person or only the style, in the shape chosen instead of the picture's.
# Likeness by SFace (strangers 0.13-0.21, the same person from 0.36), three people
# in two scenes each: Qwen-Image 0.84 (worst 0.79), its Turbo 0.72 (0.70), FLUX.2
# dev Turbo 0.41 and klein 0.39, both with faces turned away. Qwen may take the
# pose over — a man waving in the reference waved on the mountain as well.
REF_MODELS = {
    "qwen-image-21-turbo": {"label": "Qwen-Image Turbo", "hint": "schnell, Gesicht ähnlich", "seconds": 35},
    "qwen-image-21": {"label": "Qwen-Image", "hint": "Gesicht am ähnlichsten", "seconds": 65},
    "flux2-klein-9b": {"label": "FLUX.2 klein", "hint": "freiere Haltung", "seconds": 35},
    "flux2-dev-turbo": {"label": "FLUX.2 dev Turbo", "hint": "freiere Haltung, langsam", "seconds": 225},
}
REF_KINDS = {
    "person": "Create a new photo of the person from the reference image, taken on another day. Keep the face, hair, age and "
              "build exactly, so that the person is recognisable at once. Do not keep the pose, the arms, the clothes, the "
              "framing or the surroundings of the reference: show the person in a new natural pose that fits this scene: ",
    "style": "Create a new picture in exactly the style of the reference image: the same technique, line, colours and "
             "texture. Take over nothing of what it shows. The new picture shows: ",
}
# Unzensiert: the same workflow with the uncensored encoder or NSFW finetune.
# What has none (Z-Image base, FLUX.2 dev Turbo) is not offered then.
UNCENSORED = {
    "z-image-turbo": "z-image-turbo-nsfw",
    "flux2-klein-9b": "flux2-klein-9b-nsfw",
    "flux2-dev": "flux2-dev-nsfw",
    "qwen-image-21": "qwen-image-21-heretic",
    "qwen-image-21-turbo": "qwen-image-21-heretic-turbo",
}
# About 1 MP in the usual shapes, in steps of 16.
ASPECTS = {"1:1": "1024x1024", "4:3": "1152x864", "3:4": "864x1152", "16:9": "1344x768", "9:16": "768x1344"}
# A clip: ~0.9 MP in steps of 64, as the image API makes them.
VIDEO_ASPECTS = {"1:1": "960x960", "4:3": "1088x832", "3:4": "832x1088", "16:9": "1280x704", "9:16": "704x1280"}
# Erweitern: pixels added to each side (of the ~0.8 MP picture), steps of 8.
SIDES = {
    "wide": {"left": 256, "right": 256, "top": 0, "bottom": 0},
    "tall": {"left": 0, "right": 0, "top": 256, "bottom": 256},
    "all": {"left": 192, "right": 192, "top": 192, "bottom": 192},
    "top": {"left": 0, "right": 0, "top": 384, "bottom": 0},
}
RECENT = 25                                    # the history's newest jobs; the archive has them all
ARCHIVE_PAGE = 60
TRASH_DAYS = 30                                # deleted jobs can be brought back that long
BULK_MAX = 1000
OWN_MAX = 200                                  # the user's own templates
OWN_TOPIC = "Eigene"
VARIANTS_MAX = 3                               # Varianten of an edit at once
# What ComfyUI should find free: Qwen-Image 2.1 with its text encoder takes
# 25-30 GB while it works. Below this the page asks before starting it — beside
# Flash-Next (~82 GiB) the machine would go into zram or worse.
FREE_NEEDED_GIB = 40

_jobs_lock = threading.Lock()
_queue = queue.Queue()
_comfy = {"state": None, "message": ""}       # state: starting / stopping while llmctl runs
_comfy_lock = threading.Lock()
_own_lock = threading.Lock()
_cancel = set()                                # running jobs asked to stop
_push_lock = threading.Lock()
_seen = {}                                     # push device id → when its page last asked, visible
SEEN_FOR = 12                                  # a page seen this recently is looked at: no push
_last_done = {"at": 0.0, "freed": True}


# ── German and English ───────────────────────────────────────
# The page asks in its language (X-Darkroom-Lang: de or en, else the browser's
# Accept-Language). Everything here is written in German; EN is what an English
# page gets instead. What a job keeps (label, model label, phase, error) stays
# German on disk and is translated on the way out, so the history follows the
# page's language; a push goes out in the language of the page that asked for it.
EN = {
    # the actions
    "Kolorieren": "Colorize", "Schwarzweiß wird Farbe": "Black and white becomes colour",
    "Farben vorgeben (optional, englisch) — wirkt aufs ganze Bild": "Name colours (optional) — applies to the whole picture",
    "z. B. blue sky, green trees": "e.g. blue sky, green trees",
    "Restaurieren": "Restore", "Kratzer, Flecken, Rauschen weg": "Scratches, stains, noise gone",
    "Scharf machen": "Sharpen", "Verwackelt, bewegt, verrauscht": "Shaken, moving, noisy",
    "Aufhellen": "Brighten", "Zu dunkel, Nacht, Höhle, Innenraum": "Too dark, night, cave, indoors",
    "Schatten entfernen": "Remove shadows", "Harte Schatten auf Gesicht, Seite, Leuten": "Hard shadows on faces, pages, people",
    "Spiegelung entfernen": "Remove reflections", "Durch eine Glasscheibe fotografiert": "Taken through a pane of glass",
    "Gesichter": "Faces", "Gesichter und Hände nachzeichnen": "Redraw faces and hands",
    "Vergrößern": "Upscale", "4× größer und schärfer": "4× bigger and sharper",
    "Freistellen": "Remove background", "Hintergrund entfernen": "Background gone, PNG",
    "Entfernen": "Erase", "Etwas aus dem Bild nehmen": "Take something out of the picture",
    "Was soll weg?": "What should go?",
    "z. B. die Person, den Mülleimer, die Stromleitungen": "e.g. the person, the bin, the power lines",
    "Ändern": "Edit", "In eigenen Worten, auch mit 2 Fotos": "In your own words, also with 2 photos",
    "Was soll sich ändern?": "What should change?",
    "z. B. Mach den Himmel abendrot – oder mit 2 Fotos: Setze die Person aus Bild 1 in die Szene aus Bild 2":
        "e.g. Make the sky an evening red – or with 2 photos: Put the person from picture 1 into the scene of picture 2",
    "Erweitern": "Expand", "Mehr Rand ums Bild": "More picture around the edges",
    "Die ganze Szene beschreiben (optional)": "Describe the whole scene (optional)",
    "z. B. Ein Strand bei Sonnenuntergang mit Dünen": "e.g. A beach at sunset with dunes",
    "Übermalen": "Paint over", "Stelle markieren, neu malen": "Mark a spot, paint it anew",
    "Was soll an die markierte Stelle?": "What should go in the marked spot?",
    "z. B. ein roter Strohhut, eine Vase mit Sonnenblumen": "e.g. a red straw hat, a vase of sunflowers",
    "Nenne das Ding ganz – „ein roter Hut“ statt nur „rot“ –, oder tippe ✨ Ausbauen.":
        "Name the whole thing – “a red hat”, not just “red” – or tap ✨ Expand.",
    "Ausschneiden": "Cut out", "Ein Ding als PNG, ohne Rest": "One thing as a PNG, nothing else",
    "Was soll ausgeschnitten werden?": "What should be cut out?",
    "z. B. die Gitarre, die Frau, das rote Auto": "e.g. the guitar, the woman, the red car",
    "Pose übernehmen": "Copy pose", "Jemand anderes, gleiche Haltung": "Someone else, the same pose",
    "Wer oder was soll so dastehen, und wo?": "Who or what should stand like this, and where?",
    "z. B. eine Tänzerin im roten Kleid auf einer Bühne": "e.g. a dancer in a red dress on a stage",
    "Neu gestalten": "Redesign", "Gleicher Raum, anderer Stil": "Same room, different style",
    "Wie soll es jetzt aussehen?": "How should it look now?",
    "z. B. dasselbe Wohnzimmer als gemütliche Almhütte aus altem Holz, Kamin, rote Teppiche – je genauer, desto besser":
        "e.g. the same living room as a cosy alpine cabin of old wood, fireplace, red rugs – the more exact, the better",
    "Kurze Angaben wirken oft kaum: „Als Almhütte“ machte ein Wohnzimmer nur dunkler. Nenne Materialien, Farben und Licht – oder tippe ✨ Ausbauen.":
        "A few words often do little: “as an alpine cabin” only made a living room darker. Name materials, colours and light – or tap ✨ Expand.",
    "Als Kunstwerk": "As artwork", "Aquarell, Zeichnung, Comic …": "Watercolour, drawing, comic …",
    "Sonst noch etwas? (optional)": "Anything else? (optional)",
    "z. B. wie in einem Kinderbuch, der Hintergrund als Sommerwiese": "e.g. like a children's book, the background a summer meadow",
    "Animieren": "Animate", "Kurzes Video mit Ton": "A short video with sound",
    "Was soll passieren? (optional)": "What should happen? (optional)",
    "z. B. Sie lacht und winkt in die Kamera, die Wellen rollen heran": "e.g. She laughs and waves at the camera, the waves roll in",
    "Endbild (optional) – das Video läuft dorthin": "End picture (optional) – the video runs towards it",
    "Sprechen lassen": "Make it talk", "Das Foto spricht deine Aufnahme oder deinen Text": "The photo speaks your recording or your text",
    "Wie soll es wirken? (optional)": "How should it come across? (optional)",
    "z. B. Sie erzählt fröhlich und lacht zwischendurch": "e.g. She tells it cheerfully, laughing now and then",
    # groups, styles, models
    "Verbessern": "Enhance", "Verändern": "Change", "Neu erschaffen": "Reimagine", "Video": "Video",
    "Aquarell": "Watercolour", "Bleistift": "Pencil", "Ölgemälde": "Oil painting", "Comic": "Comic", "Anime": "Anime",
    "schnell, 2 Fotos": "fast, 2 photos", "gründlicher, 2 Fotos": "more thorough, 2 photos",
    "lebendig, 1 Foto": "vivid, 1 photo", "schnell, Gesicht ähnlich": "fast, a good likeness", "Gesicht am ähnlichsten": "the best likeness", "freiere Haltung": "freer pose", "freiere Haltung, langsam": "freer pose, slow", "beste Qualität, langsam": "best quality, slow",
    "natürliche Fotos": "natural photos", "lebendig, warmes Licht": "vivid, warm light", "Schrift im Bild": "text in the picture",
    "mehr Abwechslung, Stile": "more variety, styles", "fast wie dev": "almost like dev", "beste Qualität": "best quality",
    "Startbild, dann Clip mit Ton": "first frame, then a clip with sound",
    "Eigene": "Mine", "Rezepte": "Recipes", "Altes Foto aufbereiten": "Do up an old photo",
    "Restaurieren → Kolorieren → Vergrößern": "Restore → Colorize → Upscale",
    "Altes Foto lebendig": "Bring an old photo to life", "Restaurieren → Kolorieren → Animieren": "Restore → Colorize → Animate",
    "Zum Drucken": "For printing", "Gesichter → Vergrößern": "Faces → Upscale",
    "Verwackeltes Foto retten": "Rescue a blurred photo", "Scharf machen → Vergrößern": "Sharpen → Upscale",
    "Der Schritt davor hat nicht geklappt": "The step before did not work", "ein freigestelltes Bild lässt sich nicht prüfen": "a cut-out picture cannot be checked", "keine Variante": "not a variant",
    "Die anderen Varianten laufen noch": "The other variants are still running",
    "Ausbauen ist hier nicht eingerichtet": "Expanding is not set up here",
    "Für diese Aktion gibt es kein Ausbauen": "This action has no expanding",
    "ungültiger Filter": "invalid filter",
    "Erst ein paar Wörter schreiben": "Write a few words first",
    "Erst ein Foto wählen oder ein paar Wörter schreiben": "Choose a photo or write a few words first",
    "Das Sprachmodell hat nichts geschrieben": "The language model wrote nothing",
    "Das Sprachmodell antwortet nicht": "The language model does not answer",
    "Die Hilfe ist nicht installiert (docs/help)": "The help is not installed (docs/help)",
    # what a job keeps
    "Erzeugt": "Created", "Fehlersuche": "Find flaws", "Repariert": "Repaired", "Form behalten": "Keep shape",
    "mit Endbild": "with end picture", "Abgebrochen": "Cancelled", "Aneinandergehängt": "Joined", "Flüssiger": "Smoother", "Größer": "Larger", "Ohne Personen": "Without people",
    "Das Video ist schon groß": "The video is large already",
    "Das Video kam zu kurz zurück": "The video came back too short", "Startbild …": "First picture …", "Regler": "Sliders", "Bitte erst einen Regler verschieben": "Please move a slider first", "Das hat nicht geklappt": "That did not work", "Das Video ist schon flüssig": "The video is smooth already", "Das Video ist nicht flüssiger geworden": "The video did not become smoother", "Eigenes Video": "Own video", "Eigene Musik": "Own music",
    "keine Datei": "no file", "das ist kein Video, das der Server lesen kann": "that is no video the server can read",
    "das ist weder Video noch Musik, die der Server lesen kann": "that is neither video nor music the server can read",
    "Die Datei lässt sich nicht lesen": "The file cannot be read", "die Datei ist zu groß": "the file is too large",
    "nichts zum Sichern dabei": "nothing there to save", "Wird abgebrochen …": "Cancelling …",
    "Wartet, bis ComfyUI läuft.": "Waits until ComfyUI runs.",
    "ComfyUI läuft nicht (mehr)": "ComfyUI is not running (any more)",
    "Vision-Modell startet (ComfyUI gibt dafür seinen Speicher frei) …":
        "Vision model starting (ComfyUI frees its memory for it) …",
    "Vision-Modell sucht Fehler …": "Vision model looking for flaws …", "Vision-Modell stoppt …": "Vision model stopping …",
    "das Ausgangsbild fehlt": "the source picture is missing",
    "das Vision-Modell ist nach 15 min nicht da": "the vision model is not up after 15 min",
    "das Vision-Modell ist nach 15 min nicht weg": "the vision model is not gone after 15 min",
    # refusals
    "das ist kein Bild, das der Server lesen kann": "that is not a picture the server can read",
    "die Markierung ist kein Bild": "the marking is not a picture", "es ist keine Stelle markiert": "no spot is marked",
    "Mit Musik": "With music", "nur Musik": "music only", "Musik leise": "music low", "Musik gleich laut": "music as loud",
    "das Video gibt es nicht (mehr)": "that video is gone", "das Musikstück gibt es nicht (mehr)": "that piece of music is gone",
    "unbekannte Mischung": "unknown mix", "Das Zusammenfügen hat nicht geklappt": "Putting them together did not work",
    "das Bild gibt es nicht (mehr)": "that picture is gone", "reparieren geht nach einer Fehlersuche": "repair comes after Find flaws",
    "ungültige Stellen": "invalid spots", "bitte mindestens eine Stelle wählen": "please choose at least one spot",
    "die Aufnahme lässt sich nicht lesen": "the recording cannot be read", "die Aufnahme ist zu kurz": "the recording is too short",
    "ungültige Länge": "invalid length", "dieses Ergebnis gibt es nicht mehr": "that result is gone",
    "der Text ist zu lang": "the text is too long", "unbekanntes Modell": "unknown model", "unbekannte Aktion": "unknown action",
    "Was soll auf dem Bild sein? – bitte beschreiben": "What should be in the picture? – please describe it",
    "kein Bild": "no picture", "bitte erst die Stelle markieren": "please mark the spot first",
    "bitte erst etwas aufnehmen oder eine Audiodatei wählen": "please record something or choose an audio file first",
    "Bitte erst einen Text eingeben": "Please enter a text first",
    "Bitte erst die Stimme beschreiben": "Please describe the voice first",
    "Bitte erst einen Liedtext eingeben": "Please enter lyrics first",
    "Wird zusammengesetzt …": "Putting it together …",
    "Singen lassen": "Make it sing", "Das Foto singt ein Lied mit deinem Text": "The photo sings a song with your lyrics",
    "z. B. Er singt mit geschlossenen Augen und wiegt den Kopf": "e.g. He sings with his eyes closed, swaying his head",
    "Kinderlied": "Children's song", "Ballade": "Ballad", "Frauenstimme": "Female voice", "Männerstimme": "Male voice",
    "Kinderstimme": "Child's voice",
    "ComfyUI läuft nicht – bitte erst starten": "ComfyUI is not running – please start it first",
    "ungültige Angabe": "invalid input", "Es läuft gerade eine Bearbeitung": "A job is running",
    "Der Text ist zu lang (höchstens 2000 Zeichen)": "The text is too long (2000 characters at most)",
    "Für diese Aktion gibt es keine Vorlagen": "This action has no templates",
    "Diese Vorlage gibt es nicht": "There is no such template", "läuft nicht mehr": "not running any more",
    "läuft gerade": "running right now", "ungültiges Abo": "invalid subscription",
    "Benachrichtigungen gehen hier nicht (Python-Paket cryptography fehlt)":
        "No notifications here (the Python package cryptography is missing)",
    "ComfyUI wird gerade schon gestartet": "ComfyUI is already starting", "ComfyUI wird gerade schon gestoppt": "ComfyUI is already stopping",
    "Musik": "Music", "Lied": "Song", "Lied, andere Machart": "Song, another make",
    "Gesang, klar und schnell": "Singing, clear and fast", "YuE2, nur nichtkommerziell": "YuE2, non-commercial only",
    "Musik ohne Gesang, Loops, Geräusche": "Music without singing, loops, sounds",
    "Filmmusik": "Film score", "Klavier": "Piano", "Akustikgitarre": "Acoustic guitar", "Elektronisch": "Electronic",
    "Deutsch": "German", "Englisch": "English",
    "Musikstück": "Piece of music", "Einzelnes Instrument": "Single instrument", "Geräusch": "Sound",
    "Bitte einen Stil wählen oder die Musik beschreiben": "Please choose a style or describe the music",
    "Bitte das Geräusch beschreiben": "Please describe the sound",
    # notifications
    "Keine Fehler gefunden": "No flaws found", "Zum Ansehen tippen": "Tap to see it",
}
# What has a number or a name in it: the German as a pattern, the English with
# its parts (translated as well, where they are German).
EN_PATTERNS = [
    (r"Bitte 2 bis (\d+) Videos wählen", "Please choose 2 to {0} videos"),
    (r"Zusammen höchstens (\d+) Minuten", "At most {0} minutes together"),
    (r"Höchstens (\d+) Minuten", "At most {0} minutes"),
    (r"Höchstens (\d+) Sekunden", "At most {0} seconds"),
    (r"(\d+) Bilder/s", "{0} fps"),
    (r"Stelle (\d+) von (\d+) …", "Spot {0} of {1} …"),
    (r"Abschnitt (\d+) von (\d+) …", "Section {0} of {1} …"),
    (r"Abschnitt (\d+): (.*)", "Section {0}: {1}"),
    (r"Höchstens (\d+) Zeichen Liedtext", "At most {0} characters of lyrics"),
    (r"Die Beschreibung höchstens (\d+) Zeichen", "At most {0} characters for the description"),
    (r"Das Lied hat nicht geklappt: (.*)", "The song did not work: {0}"),
    (r"(\d+) Stelle\(n\) gefunden", "{0} spot(s) found"),
    (r"Fertig: (.*)", "Done: {0}"),
    (r"Fehlgeschlagen: (.*)", "Failed: {0}"),
    (r"(.*) · (.*)", "{0} · {1}"),
    (r"Startbild: (.*)", "First frame: {0}"),
    (r"(.*) – bitte ausfüllen", "{0} – please fill in"),
    (r"(.*) nimmt nur ein Foto – für zwei Qwen-Image oder FLUX.2 dev wählen",
     "{0} takes one photo only – for two choose Qwen-Image or FLUX.2 dev"),
    (r"ein Video ist (.*) Sekunden lang", "a video is {0} seconds long"),
    (r"Höchstens (\d+) Zeichen – mehr passt nicht in (\d+) Sekunden", "At most {0} characters – no more fit into {1} seconds"),
    (r"Das Sprechen hat nicht geklappt: (.*)", "Speaking did not work: {0}"),
    (r"Schon (\d+) eigene Vorlagen – bitte erst welche löschen", "Already {0} templates of your own – please delete some first"),
    (r"Auf Slot (\d+) läuft keine ComfyUI mit Bild-API", "No ComfyUI with an image API on slot {0}"),
    (r"Auf Slot (\d+) läuft ein anderes Modell", "Another model runs on slot {0}"),
    (r"Nur (\d+) GiB Speicher frei, das Sprachmodell braucht etwa 30 GB",
     "Only {0} GiB of memory free; the language model needs about 30 GB"),
    (r"Das Sprachmodell ist nicht hochgekommen — llmctl logs (\d+)", "The language model did not come up — llmctl logs {0}"),
    (r"ComfyUI ist nicht hochgekommen — llmctl logs (\d+)", "ComfyUI did not come up — llmctl logs {0}"),
    (r"Nur (\d+) GiB Speicher frei, ComfyUI braucht .*", "Only {0} GiB of memory free; ComfyUI needs 25–30 GB to edit, over 40 GB for videos. "
                                         "Is a large language model running? Stop that first – or start anyway."),
    (r"ComfyUI läuft ohne Vision-Modell – .* --vision (\S+)",
     "ComfyUI runs without a vision model – stop it from the page and start it again, then it starts with --vision {0}"),
]
EN_PATTERNS = [(re.compile(rx + r"\Z", re.S), out) for rx, out in EN_PATTERNS]


def lang():
    """The language of the page that asks: "de" or "en"."""
    try:
        want = (request.args.get("lang") or request.headers.get("X-Darkroom-Lang")
                or request.accept_languages.best_match(["de", "en"]) or "de")
    except RuntimeError:                      # no request: a job, a push
        return "de"
    return "en" if want.startswith("en") else "de"


def tr(text, lng=None):
    """text for an English page; as it is for a German one."""
    if not text or not isinstance(text, str) or (lng or lang()) != "en":
        return text
    if text in EN:
        return EN[text]
    for rx, out in EN_PATTERNS:
        m = rx.match(text)
        if m:
            return out.format(*(tr(g, "en") for g in m.groups()))
    return text


class Refused(Exception):
    pass


# ── who asks ─────────────────────────────────────────────────
# Behind the server's Basic Auth, Apache passes the login on
# (RequestHeader set X-Remote-User "%{REMOTE_USER}s", which also overwrites
# one the browser sent). With it each login has its own history, templates and
# notifications; without it — the page at 127.0.0.1, or a vhost without the
# line — everything is everyone's, as before. Jobs and templates from before
# have no user and stay shared.
def current_user():
    try:
        u = (request.headers.get("X-Remote-User") or "").strip()
    except RuntimeError:                      # no request: the worker
        return None
    return u[:64] if u and u != "(null)" else None


def visible(item):
    """Whether the one asking may see a job, a template or a subscription."""
    u = current_user()
    return u is None or item.get("user") in (None, u)


def error(message, status=400):
    return jsonify({"error": tr(message)}), status


# ── jobs on disk ─────────────────────────────────────────────

def jobs_dir():
    return Path(ARGS.data) / "jobs"


def job_path(jid):
    if not jid or not all(c in "0123456789abcdef-" for c in jid):
        raise Refused("no such job")
    return jobs_dir() / jid


def read_job(jid):
    try:
        return json.loads((job_path(jid) / "job.json").read_text())
    except (OSError, ValueError):
        return None


def write_job(job):
    d = job_path(job["id"])
    tmp = d / "job.json.new"
    tmp.write_text(json.dumps(job, ensure_ascii=False))
    tmp.replace(d / "job.json")


def update_job(jid, **fields):
    with _jobs_lock:
        job = read_job(jid)
        if job is None:
            return None
        job.update(fields)
        write_job(job)
        return job


# Nothing is deleted but by hand, so the jobs only grow: each job.json is read
# again only when it changed, and a job's size on disk only once it has ended.
_job_cache = {}                                # job.json -> (mtime_ns, job, bytes or None)


def all_jobs():
    out, seen = [], set()
    for d in jobs_dir().glob("*/job.json"):
        try:
            m = d.stat().st_mtime_ns
            hit = _job_cache.get(d)
            if hit is None or hit[0] != m:
                hit = _job_cache[d] = (m, json.loads(d.read_text()), None)
        except (OSError, ValueError):
            continue
        seen.add(d)
        out.append(dict(hit[1]))
    for d in set(_job_cache) - seen:
        _job_cache.pop(d, None)
    return sorted(out, key=lambda j: j["created"], reverse=True)


def job_bytes(job):
    """What a job takes on disk; counted once it has ended."""
    d = job_path(job["id"]) / "job.json"
    hit = _job_cache.get(d)
    if hit is not None and hit[2] is not None:
        return hit[2]
    size = sum(f.stat().st_size for f in d.parent.iterdir() if f.is_file())
    if hit is not None and job["state"] in ("done", "failed"):
        _job_cache[d] = (hit[0], hit[1], size)
    return size


def public(job):
    """A job as the page sees it, with its place in the queue."""
    j = dict(job)
    if "choice" not in j:                 # before 1.104: the model as offered, not its uncensored one
        j["choice"] = next((k for k, v in UNCENSORED.items() if v == j.get("model")), j.get("model"))
    for k in ("label", "model_label", "phase", "error"):
        j[k] = tr(j.get(k))
    if j["state"] == "running":
        j["progress"] = progress(job)
    if j["state"] == "queued":
        jobs = all_jobs()
        waiting = sorted((x for x in jobs if x["state"] == "queued"), key=lambda x: x["created"])
        j["position"] = next((i + 1 for i, x in enumerate(waiting) if x["id"] == j["id"]), None)
        # What really comes first: running jobs and the older waiting ones. 0 —
        # every new job is queued until the worker claims it — means it is only
        # being picked up, nothing to wait for.
        j["ahead"] = sum(x["state"] == "running" for x in jobs) + (j["position"] or 1) - 1
    return j


# ── the picture ──────────────────────────────────────────────
def keep_tones(original, result):
    """The result with the original's brightness and colour where the model only
    shifted them: one gamma (darker only, black and white stay) and one
    saturation factor (up only, at most 1.3 and the original's), measured where the original was
    already lit and the model did not darken it — so lifted shadows and evened
    out highlights keep their change. Bounded on purpose: free tone curves
    fitted the same way came out too dark and orange."""
    result = result.convert("RGB")
    original = original.convert("RGB").resize(result.size, Image.LANCZOS)
    la = original.convert("L").filter(ImageFilter.GaussianBlur(6))
    lb = result.convert("L").filter(ImageFilter.GaussianBlur(6))

    def median(img, mask):
        hist, half, n = img.histogram(mask), sum(img.histogram(mask)) / 2, 0
        for v, c in enumerate(hist):
            n += c
            if n >= half:
                return v
        return 0

    hist, total, n = la.histogram(), la.width * la.height, 0
    p60 = next(v for v, c in enumerate(hist) if (n := n + c) >= 0.6 * total)
    lit = la.point(lambda v: 255 if p60 <= v and 20 < v < 247 else 0)
    darkened = ImageChops.subtract(la, lb).point(lambda v: 255 if v > 10 else 0)
    lit = ImageChops.subtract(lit, darkened).convert("1")
    if sum(lit.convert("L").histogram()[255:]) < 0.05 * total:
        return result
    ma, mb = median(la, lit), median(lb, lit)
    if not (0 < ma < mb < 255):
        return result                                     # not lifted: nothing to undo
    gamma = min(1.8, math.log(ma / 255) / math.log(mb / 255))
    out = result.point([round(255 * (v / 255) ** gamma) for v in range(256)] * 3)

    def chroma(img):            # how far from its own grey, as ImageEnhance.Color scales it
        grey = img.convert("L")
        r, g, b = (ImageChops.difference(c, grey) for c in img.split())
        return ImageChops.lighter(r, ImageChops.lighter(g, b))
    # Darker alone already saturates (HSV), so the factor also stops where the
    # original's saturation is reached.
    ca, co = median(chroma(original), lit), median(chroma(out), lit)
    sa, so = (median(img.convert("HSV").getchannel("S"), lit) for img in (original, out))
    if co > 0 and so > 0 and ca > co and sa > so:
        out = ImageEnhance.Color(out).enhance(min(1.3, ca / co, sa / so))
    return out



def fit(data, action, name="input", marked=False):
    """The upload as the workflow should get it: turned upright by its EXIF,
    brought down to the action's size, as PNG (or JPEG for a photo without
    transparency, to keep the upload to the image API small)."""
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:                                             # noqa: BLE001
        raise Refused("das ist kein Bild, das der Server lesen kann") from None
    im = ImageOps.exif_transpose(im)
    alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
    im = im.convert("RGBA" if alpha else "RGB")
    spec = ACTIONS[action]
    w, h = im.size
    scale = 1.0
    if marked and spec.get("marked_side"):         # only the spot goes to the model: the photo stays larger
        scale = min(scale, spec["marked_side"] / max(w, h))
    elif spec.get("max_side"):
        scale = min(scale, spec["max_side"] / max(w, h))
    if spec.get("max_pixels") and not marked:
        scale = min(scale, (spec["max_pixels"] / (w * h)) ** 0.5)
    if scale < 1.0:
        im = im.resize((max(16, round(w * scale)), max(16, round(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    if alpha:
        im.save(buf, "PNG")
        return buf.getvalue(), f"{name}.png", im.size
    im.save(buf, "JPEG", quality=95)
    return buf.getvalue(), f"{name}.jpg", im.size


def fit_mask(data, size):
    """The painted mask at the picture's size: transparent where to redraw.
    The page sends it at its own scale of the picture."""
    try:
        m = Image.open(io.BytesIO(data))
        m.load()
    except Exception:                                             # noqa: BLE001
        raise Refused("die Markierung ist kein Bild") from None
    alpha = m.convert("RGBA").split()[3].resize(tuple(size), Image.Resampling.NEAREST)
    if alpha.getextrema()[0] > 127:
        raise Refused("es ist keine Stelle markiert")
    out = Image.new("RGBA", tuple(size), (0, 0, 0, 255))
    out.putalpha(alpha.point(lambda v: 0 if v < 128 else 255))
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()


def only_marked(original, result, mask):
    """The result where the finger marked, the original everywhere else.

    A finger rarely covers a thing to its edge: what the model changed beyond
    the marking and joined to it — the sliver of a sleeve, a shadow — is taken
    over too, up to the marking's own size away. `mask` is transparent where marked."""
    original, result = original.convert("RGB"), result.convert("RGB")
    if result.size != original.size:
        result = result.resize(original.size, Image.Resampling.LANCZOS)
    mark = mask.convert("RGBA").split()[3].point(lambda v: 255 if v < 128 else 0)
    if mark.size != original.size:
        mark = mark.resize(original.size, Image.Resampling.NEAREST)
    w, h = original.size
    k = max(w, h) / 320                                # the shape is found small, the edge is soft anyway
    small = (max(1, round(w / k)), max(1, round(h / k)))
    grown = mark.resize(small, Image.Resampling.BOX).point(lambda v: 255 if v > 20 else 0).filter(ImageFilter.MaxFilter(3))
    diff = ImageChops.difference(original, result).resize(small, Image.Resampling.BOX)
    r, g, b = diff.split()
    changed = ImageChops.lighter(ImageChops.lighter(r, g), b).point(lambda v: 255 if v > CHANGED else 0)
    box = grown.getbbox()
    for _ in range(max(2, max(box[2] - box[0], box[3] - box[1])) if box else 0):
        nxt = ImageChops.lighter(grown, ImageChops.darker(grown.filter(ImageFilter.MaxFilter(3)), changed))
        if ImageChops.difference(nxt, grown).getbbox() is None:
            break
        grown = nxt
    soft = grown.filter(ImageFilter.MaxFilter(3)).resize(original.size, Image.Resampling.BICUBIC)
    return Image.composite(result, original, soft.filter(ImageFilter.GaussianBlur(k)))


def marked_box(mask, margin=0.6, least=320):
    """The square around the marking that the model gets to see, inside the
    picture: with `margin` of its size around it, `least` px to each side of the middle."""
    x0, y0, x1, y1 = mask.convert("RGBA").split()[3].point(lambda v: 255 if v < 128 else 0).getbbox()
    half = max(max(x1 - x0, y1 - y0) * (0.5 + margin), least)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (max(0, int(cx - half)), max(0, int(cy - half)),
            min(mask.width, math.ceil(cx + half)), min(mask.height, math.ceil(cy + half)))


def input_file(d, name="input"):
    for f in (f"{name}.jpg", f"{name}.png"):
        if (d / f).is_file():
            return d / f
    return None


def resolve(model, uncensored):
    """The image API's name for a model, its uncensored one when asked and there
    is one — colouring or enlarging has nothing to refuse. The page offers no
    model to generate or edit with that has none."""
    return UNCENSORED.get(model, model) if uncensored else model


# ── the worker ───────────────────────────────────────────────

def api_error(r):
    try:
        e = r.json().get("error")
        return e.get("message") if isinstance(e, dict) else str(e)
    except ValueError:
        return r.text[:300] or f"HTTP {r.status_code}"


def named(job):
    """The job's name on its request to the image API: progress() asks for it."""
    return {"X-Request-Id": job["id"]}


_progress = {}                                 # job → (asked at, answer): several pages ask at once


def progress(job):
    """How far a running job is — {"phase", "share", "step", "steps"} — or None: not known.
    A job in parts (a song's sections, a repair's spots) counts them in."""
    key = (job["id"], str(job.get("part")), job.get("phase"))
    at, p = _progress.get(key, (0, None))
    before = p
    if time.time() - at > 1:
        try:
            r = requests.get(f"{ARGS.api}/v1/progress/{job['id']}", timeout=2)
            p = r.json() if r.status_code == 200 else None
        except (requests.RequestException, ValueError):
            p = None
        if p is None and before:               # ComfyUI is done, the result on its way
            p = {"phase": "finishing", "share": 1.0}
        _progress.clear()                      # one job runs at a time
        _progress[key] = (time.time(), p)
    if job.get("part") and (p or job["part"][0] > 1):
        i, n = job["part"]
        p = p or {"phase": "steps", "share": 0}        # between two parts: the ones done count
        p = dict(p, share=round((i - 1 + p["share"]) / n, 3))
    return p


def edit_form(job):
    """The form fields an edit job sends: model, prompt, and pad where it pads."""
    spec = ACTIONS[job["action"]]
    form = {"model": job["model"], "response_format": "b64_json", "n": "1"}
    text = (job.get("text") or "").strip()
    if spec.get("styles"):
        _, look, keep = STYLES[job.get("style") or "watercolour"]
        form["prompt"] = f"Turn this photo into {look}. {keep}" + (" " + text if text else "")
    elif spec["text"] == "prompt":
        form["prompt"] = text
    elif spec["text"] == "optional":
        form["prompt"] = spec["prompt"] + (", " + text if text else "")
    elif spec["text"] == "fill":
        form["prompt"] = spec.get("prompt_" + job.get("lang", "de"), spec["prompt"]).format(text)
    elif spec["text"] == "replace":
        form["prompt"] = text or spec["prompt"]
    elif spec["prompt"]:
        form["prompt"] = spec["prompt"]
    if spec.get("sides"):
        form["pad"] = json.dumps(SIDES[job.get("sides") or "wide"])
    if spec.get("layers"):
        form["layers"] = str(spec["layers"])
    return form


def edit_files(d):
    """The pictures (image[] in order) and the mask, as requests wants them."""
    files = []
    for name in ("input", "input2"):
        src = input_file(d, name)
        if src is not None:
            files.append(("image[]", (src.name, src.read_bytes(),
                                      "image/png" if src.suffix == ".png" else "image/jpeg")))
    if not files:
        raise RuntimeError("das Ausgangsbild fehlt")
    if (d / "mask.png").is_file():
        files.append(("mask", ("mask.png", (d / "mask.png").read_bytes(), "image/png")))
    if (d / "voice.wav").is_file():
        files.append(("audio", ("voice.wav", (d / "voice.wav").read_bytes(), "audio/wav")))
    return files


class Cancelled(Exception):
    pass


def claim(jid):
    """The job from the queue, running now — unless it was cancelled meanwhile."""
    with _jobs_lock:
        job = read_job(jid)
        if job is None or job["state"] != "queued":
            return None
        job.update(state="running", started=time.time())
        if job.get("phase") == WAITS:
            job["phase"] = None
        write_job(job)
        return job


def check_cancel(jid):
    """Between the steps of a job: stop here if it was cancelled."""
    if jid in _cancel:
        raise Cancelled()


def run_job(jid):
    job = claim(jid)
    if job is None:
        return
    d = job_path(jid)
    try:
        model = job.get("model")
        if job.get("after"):
            take_step_input(job, d)
        if job.get("music"):
            return run_music(job, d)
        if job.get("video"):
            return run_clip(job, d)
        if job["action"] == "check":
            return run_check(job, d)
        if job["action"] == "repair":
            return run_repair(job, d)
        if job.get("marked"):
            png, seed = run_marked(job, d)
            (d / "result.png").write_bytes(png)
            update_job(jid, state="done", finished=time.time(), result_size=job["input_size"], seed=seed)
            app.logger.info("job %s %s, marked: %.0f s", jid, job["action"], time.time() - job["started"])
            return None
        if job["action"] == "generate" and job.get("ref"):
            r = requests.post(f"{ARGS.api}/v1/images/edits", timeout=ARGS.timeout, headers=named(job),
                              data={"model": model, "prompt": REF_KINDS[job["ref"]] + job["text"], "size": job["size"],
                                    "n": "1", "response_format": "b64_json"}, files=edit_files(d))
        elif job["action"] == "generate":
            r = requests.post(f"{ARGS.api}/v1/images/generations", timeout=ARGS.timeout, headers=named(job),
                              json={"model": model, "prompt": job["text"], "size": job["size"],
                                    "n": 1, "response_format": "b64_json"})
        else:
            r = requests.post(f"{ARGS.api}/v1/images/edits", timeout=ARGS.timeout, headers=named(job),
                              data=edit_form(job), files=edit_files(d))
        if r.status_code != 200:
            raise RuntimeError(api_error(r))
        png = base64.b64decode(r.json()["data"][0]["b64_json"])
        if ACTIONS.get(job["action"], {}).get("keep_tones") and input_file(d) is not None:
            (d / "result.raw.png").write_bytes(png)          # the model's own, kept
            buf = io.BytesIO()
            keep_tones(Image.open(input_file(d)), Image.open(io.BytesIO(png))).save(buf, "PNG")
            png = buf.getvalue()
        (d / "result.png").write_bytes(png)
        size = Image.open(io.BytesIO(png)).size
        update_job(jid, state="done", finished=time.time(), result_size=list(size),
                   seed=r.json().get("seed"))
        app.logger.info("job %s %s (%s): %.0f s", jid, job["action"], job["model"], time.time() - job["started"])
    except Exception as e:                                        # noqa: BLE001
        if jid in _cancel or isinstance(e, Cancelled):
            update_job(jid, state="failed", finished=time.time(), phase=None, error="Abgebrochen", cancelled=True)
        elif isinstance(e, requests.ConnectionError):
            update_job(jid, state="failed", finished=time.time(), error="ComfyUI läuft nicht (mehr)")
        else:
            update_job(jid, state="failed", finished=time.time(), error=str(e))
    finally:
        _cancel.discard(jid)
        _last_done.update(at=time.time(), freed=False)
        notify(jid)


def run_marked(job, d):
    """Entfernen with a marking: the instruction told on the spot with its
    surroundings, as large as the model likes it — one of several alike is
    then the one meant, and a small thing is seen well —, and only what
    was marked taken over. (png, seed)"""
    photo, mask = Image.open(input_file(d)), Image.open(d / "mask.png")
    photo.load()
    box = marked_box(mask)
    crop = photo.convert("RGB").crop(box)
    k = (EDIT_PIXELS / (crop.width * crop.height)) ** 0.5
    big = crop.resize([max(16, round(v * k / 16) * 16) for v in crop.size], Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    big.save(buf, "PNG")
    r = requests.post(f"{ARGS.api}/v1/images/edits", timeout=ARGS.timeout, headers=named(job), data=edit_form(job),
                      files=[("image[]", ("input.png", buf.getvalue(), "image/png"))])
    if r.status_code != 200:
        raise RuntimeError(api_error(r))
    (d / "result.raw.png").write_bytes(raw := base64.b64decode(r.json()["data"][0]["b64_json"]))
    out = photo.convert("RGB")
    out.paste(only_marked(crop, Image.open(io.BytesIO(raw)), mask.crop(box)), box[:2])
    if "A" in photo.getbands():
        out.putalpha(photo.getchannel("A"))
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue(), r.json().get("seed")


def run_clip(job, d):
    """A video job: the clip from the image API, and a still of it for the list."""
    if job["action"] == "smooth":
        return run_smooth(job, d)
    if job["action"] in VIDEO_EDITS:
        return run_video_edit(job, d)
    if ACTIONS.get(job["action"], {}).get("song"):
        return run_song(job, d)
    jid = job["id"]
    form = {"model": job["model"], "prompt": clip_prompt(job), "seconds": str(min(10, job["seconds"])),
            "quality": "full" if job.get("quality") == "best" else "fast"}
    if job["action"] == "generate" and input_file(d) is None:
        update_job(jid, phase="Startbild …")
        r = requests.post(f"{ARGS.api}/v1/images/generations", timeout=ARGS.timeout, headers=named(job),
                          json={"model": job["frame_model"], "prompt": job["text"], "size": job["size"],
                                "n": 1, "response_format": "b64_json"})
        if r.status_code != 200:
            raise RuntimeError("Startbild: " + api_error(r))
        (d / "input.png").write_bytes(base64.b64decode(r.json()["data"][0]["b64_json"]))
        check_cancel(jid)
        update_job(jid, phase=None)
    r = requests.post(f"{ARGS.api}/v1/video/clips", timeout=ARGS.timeout, headers=named(job), data=form, files=edit_files(d))
    if r.status_code != 200:
        raise RuntimeError(api_error(r))
    (d / "result.mp4").write_bytes(r.content)
    poster(d)
    size = [int(v) for v in r.headers.get("X-Size", "0x0").split("x")]
    update_job(jid, state="done", finished=time.time(), result_size=size, seed=r.headers.get("X-Seed"))
    app.logger.info("job %s %s (%s): %.0f s", jid, job["action"], job["model"], time.time() - job["started"])


def run_song(job, d):
    """Singen lassen: the song in sections of SECTION s, each sung from the photo
    (the same seed), each clip cut to exactly its frames, joined, and the song
    as it came underneath — so the lips stay on it to the last frame."""
    jid = job["id"]
    with wave.open(str(d / "voice.wav")) as w:
        rate, pcm = w.getframerate(), w.readframes(w.getnframes())
    # a rest under a second (the MP3's padding: 20 s of song read 20.04) is cut,
    # not sung as a section of its own
    n = max(1, math.ceil((len(pcm) / (2 * rate) - 1) / SECTION))
    length = min(len(pcm) / (2 * rate), n * SECTION)
    form = {"model": job["model"], "prompt": clip_prompt(job), "seed": str(int.from_bytes(os.urandom(4), "big") >> 1),
            "quality": "full" if job.get("quality") == "best" else "fast"}
    picture = [f for f in edit_files(d) if f[0] != "audio"]
    parts, size = [], [0, 0]
    for i in range(n):
        check_cancel(jid)
        update_job(jid, phase=f"Abschnitt {i + 1} von {n} …", part=[i + 1, n])
        a, b = i * SECTION, min(length, (i + 1) * SECTION)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
            w.writeframes(pcm[round(a * rate) * 2:round(b * rate) * 2])
        r = requests.post(f"{ARGS.api}/v1/video/clips", timeout=ARGS.timeout, headers=named(job),
                          data=dict(form, seconds=str(max(1, math.ceil(b - a - 1e-6))),
                                    **({"end_strength": str(SECTION_END)} if i + 1 < n else {})),
                          files=picture + [("audio", ("part.wav", buf.getvalue(), "audio/wav"))])
        if r.status_code != 200:
            raise RuntimeError(f"Abschnitt {i + 1}: " + api_error(r))
        (d / f"part{i + 1}.mp4").write_bytes(r.content)
        parts.append(round(b * FPS) - round(a * FPS))
        size = [int(v) for v in r.headers.get("X-Size", "0x0").split("x")]
    check_cancel(jid)
    update_job(jid, phase="Wird zusammengesetzt …")
    song = d / "song.audio" if (d / "song.audio").is_file() else d / "voice.wav"
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for i in range(n):
        cmd += ["-i", str(d / f"part{i + 1}.mp4")]
    cmd += ["-i", str(song)]
    trims = "".join(f"[{i}:v]trim=end_frame={f},setpts=PTS-STARTPTS[v{i}];" for i, f in enumerate(parts))
    cmd += ["-filter_complex", trims + "".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]",
            "-map", "[v]", "-map", f"{n}:a", "-t", f"{sum(parts) / FPS:.4f}",
            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(d / "result.mp4")]
    r = subprocess.run(cmd, capture_output=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg: " + r.stderr.decode(errors="replace")[-300:])
    for i in range(n):
        (d / f"part{i + 1}.mp4").unlink(missing_ok=True)
    poster(d)
    update_job(jid, state="done", finished=time.time(), phase=None, result_size=size, seed=form["seed"], sections=n)
    app.logger.info("job %s sing: %d section(s), %.0f s", jid, n, time.time() - job["started"])


# Musik dazu: what is heard — the music's level against the clip's own sound, in dB.
SCORE_MIXES = {"only": ("nur Musik", None), "under": ("Musik leise", -12), "equal": ("Musik gleich laut", 0)}
SCORE_LEVEL = -18                                  # mean dB of the music alone, about as loud as a song comes


def mean_volume(path, seconds):
    """The mean level of the first seconds in dB; None without a sound track, or in silence."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-t", f"{seconds:.3f}", "-i", str(path), "-map", "0:a:0?",
                        "-af", "volumedetect", "-f", "null", "-"], capture_output=True, timeout=120)
    m = re.search(rb"mean_volume: (-?[\d.]+) dB", r.stderr)
    return float(m[1]) if m and float(m[1]) > -60 else None


def score_job(f):
    """Musik dazu: a finished clip with a piece of music, as a new entry. The
    picture is taken over as it is, so it is done within the request — no wait
    behind ComfyUI's jobs. The piece is cut to the clip and faded out; a loop
    goes round as often as the clip needs."""
    clip, piece = (read_job(f.get(k) or "") for k in ("video", "music"))
    mix = f.get("mix") or "only"
    if clip is not None and clip.get("score"):     # other music: from the clip as it was, if it is still there
        clip = read_job(clip["parent"]) or clip
    for job, key, missing in ((clip, "video", "das Video gibt es nicht (mehr)"),
                              (piece, "music", "das Musikstück gibt es nicht (mehr)")):
        if job is None or not visible(job) or job["state"] != "done" or not job.get(key):
            raise Refused(missing)
    if mix not in SCORE_MIXES:
        raise Refused("unbekannte Mischung")
    src, p = job_path(clip["id"]) / "result.mp4", job_path(piece["id"])
    sound = p / "result.flac" if (p / "result.flac").is_file() else p / "result.mp3"
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration", "-of",
                        "csv=p=0", str(src)], capture_output=True, text=True, timeout=30)
    try:
        length = float(r.stdout.strip().splitlines()[0].rstrip(","))
    except (ValueError, IndexError):
        raise RuntimeError("ffprobe: " + (r.stderr.strip()[-200:] or "no length")) from None
    own = mean_volume(src, length) if mix != "only" else None      # a silent clip: the music alone
    gain = (SCORE_LEVEL if own is None else own + SCORE_MIXES[mix][1]) - (mean_volume(sound, length) or SCORE_LEVEL)
    loop = piece.get("loop") and not piece["loop"].get("failed")
    fade = min(1.5, length / 4)
    music = (f"[1:a]aresample=48000,aformat=channel_layouts=stereo,volume={gain:.2f}dB,"
             f"afade=t=out:st={length - fade:.3f}:d={fade:.3f},apad[m]")
    if own is None:
        graph = music + ";[m]alimiter=limit=0.95:level=0[a]"
    else:
        graph = (music + ";[0:a:0]aresample=48000,aformat=channel_layouts=stereo,apad[o];"
                 "[o][m]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95:level=0[a]")

    def make(d):
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), *(["-stream_loop", "-1"] if loop else []),
                            "-i", str(sound), "-filter_complex", graph, "-map", "0:v:0", "-map", "[a]", "-c:v", "copy",
                            "-c:a", "aac", "-b:a", "192k", "-t", f"{length:.4f}", "-map_metadata", "-1",
                            "-movflags", "+faststart", str(d / "result.mp4")], capture_output=True, timeout=300)
        if r.returncode != 0:
            raise RuntimeError("ffmpeg: " + r.stderr.decode(errors="replace").strip()[-300:])
        poster(d)
    first = next((x for x in (s.strip() for s in (piece["music"].get("lyrics") or "").splitlines())
                  if x and not x.startswith("[")), "")
    return made_now({"action": "score", "label": "Mit Musik",
                     "text": piece.get("text") or first or INSTRUMENTAL_STYLES.get(piece["music"].get("style"), ("",))[0],
                     "video": True, "png": False, "seconds": clip.get("seconds") or round(length),
                     "result_size": clip.get("result_size"), "model_label": SCORE_MIXES[mix][0], "parent": clip["id"],
                     "score": {"music": piece["id"], "mix": mix}}, make)


def made_now(fields, make):
    """A job done within the request: make(d) fills its directory and may return
    further fields; when it fails nothing is left behind."""
    started = time.time()
    jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = job_path(jid)
    d.mkdir(parents=True)
    try:
        job = dict(fields, **(make(d) or {}))
        job.update(id=jid, state="done", created=started, started=started, finished=time.time())
        if current_user():
            job["user"] = current_user()
        with _jobs_lock:
            write_job(job)
    except BaseException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    app.logger.info("job %s %s: %.1f s", jid, job["action"], time.time() - started)
    return job


# ── sliders: light and colour, no model ──────────────────────
# The page shows them live with the same sums (toned() in darkroom.html): change
# both. Each from -100 to 100; 0 everywhere is the picture as it was.
SLIDERS = {"light": "Helligkeit", "contrast": "Kontrast", "colour": "Sättigung", "warmth": "Wärme"}


def tone_tables(light, contrast, warmth):
    """For red, green and blue what each of the 256 levels becomes. Light bends
    the curve and contrast makes it steeper in the middle: black and white stay."""
    out = []
    for tint in (0.2, 0.0, -0.2):
        table = []
        for i in range(256):
            v = min(1.0, i / 255 * (1 + tint * warmth / 100)) ** (2 ** (-light / 100))
            c = contrast / 100
            v = v + c * (3 * v * v - 2 * v ** 3 - v) if c > 0 else v + c * 0.6 * (v - 0.5)
            table.append(int(255 * v + 0.5))
        out.append(table)
    return out


def adjust_job(f):
    """Regler: a picture's light and colour set by hand, as a new entry, at once.
    `again`: another setting of an earlier one, from the picture that one began with."""
    try:
        values = {k: min(100, max(-100, int(f.get(k) or 0))) for k in SLIDERS}
    except ValueError:
        raise Refused("ungültige Angabe") from None
    if not any(values.values()):
        raise Refused("Bitte erst einen Regler verschieben")
    before = read_job(f["again"]) if f.get("again") else None
    if before is not None:
        src = input_file(job_path(before["id"]))
        if not visible(before) or before["action"] != "adjust" or src is None:
            raise Refused("dieses Ergebnis gibt es nicht mehr")
        data, parent = src.read_bytes(), before.get("parent")
    else:
        data, parent = picture("image", "from")
    if data is None:
        raise Refused("kein Bild")
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:                                             # noqa: BLE001
        raise Refused("das ist kein Bild, das der Server lesen kann") from None
    im = ImageOps.exif_transpose(im)
    alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
    im = im.convert("RGBA" if alpha else "RGB")

    def make(d):
        im.save(d / "input.png")
        rgb = im.convert("RGB").point([v for t in tone_tables(values["light"], values["contrast"], values["warmth"]) for v in t])
        rgb = ImageEnhance.Color(rgb).enhance(1 + values["colour"] / 100)
        if alpha:
            rgb.putalpha(im.getchannel("A"))
        rgb.save(d / "result.png")
    return made_now({"action": "adjust", "label": "Regler", "text": "", "png": alpha, "adjust": values, "parent": parent,
                     "input_size": list(im.size), "result_size": list(im.size)}, make)


# ── clips: going on, joined, and one's own ───────────────────
JOIN_MAX = 20
JOIN_SECONDS = 600
OWN_VIDEO_MAX, OWN_MUSIC_MAX = 300, 600            # seconds of an uploaded video, of an uploaded piece
OWN_BYTES = 1 << 30
# What an upload may be: containers of sound and film. Not playlists and the
# like, which would have ffmpeg open other files of this machine.
OWN_FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mp3,wav,flac,ogg,aac,aiff,asf,amr"
OWN_READ = ["-protocol_whitelist", "file", "-format_whitelist", OWN_FORMATS]


def ffmpeg(*args, timeout=300):
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *map(str, args)], capture_output=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg: " + r.stderr.decode(errors="replace").strip()[-300:])


def probe(path, *options):
    """What ffprobe says of a file: {"video": its stream or None, "audio": …, "seconds": …}."""
    r = subprocess.run(["ffprobe", "-v", "error", *options, "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, timeout=60)
    try:
        info = json.loads(r.stdout or b"{}")
    except ValueError:
        info = {}
    streams = info.get("streams") or []
    film = next((s for s in streams if s.get("codec_type") == "video"
                 and not (s.get("disposition") or {}).get("attached_pic")), None)      # a cover is no film
    sound = next((s for s in streams if s.get("codec_type") == "audio"), None)

    def number(*values):
        for v in values:
            try:
                if float(v) > 0:
                    return float(v)
            except (TypeError, ValueError):
                continue
        return 0.0
    return {"video": film, "audio": sound,
            "seconds": number((film or {}).get("duration"), (info.get("format") or {}).get("duration"), (sound or {}).get("duration"))}


def rate_of(stream):
    """Frames a second, as ffmpeg takes it and as a number; a phone's changes, its average counts."""
    for k in ("avg_frame_rate", "r_frame_rate"):
        a, _, b = (stream.get(k) or "").partition("/")
        if a.isdigit() and int(a) and (not b or b.isdigit() and int(b)):
            n = int(a) / int(b or 1)
            if 5 <= n <= 60:
                return stream[k], n
    return str(FPS), float(FPS)


def last_frame(d):
    """A clip's last picture: what the next clip starts from."""
    cache = d / "last.png"
    if not cache.is_file():
        tmp = d / f"making-{uuid.uuid4().hex[:6]}.png"
        try:
            ffmpeg("-sseof", "-1", "-i", d / "result.mp4", "-map", "0:v:0", "-update", "1", tmp, timeout=60)
            tmp.replace(cache)
        finally:
            tmp.unlink(missing_ok=True)
    return cache


def join_job(f):
    """Aneinanderhängen: finished clips one after the other, as a new entry, in
    the first one's size and frame rate; another shape gets black bars. A clip
    that goes on from the one before it repeats that one's last picture: left out."""
    ids = [i for i in (f.get("videos") or "").split(",") if i]
    if not 2 <= len(ids) <= JOIN_MAX:
        raise Refused(f"Bitte 2 bis {JOIN_MAX} Videos wählen")
    clips = [read_job(i) for i in ids]
    if any(c is None or not visible(c) or c["state"] != "done" or not c.get("video") for c in clips):
        raise Refused("das Video gibt es nicht (mehr)")
    files = [job_path(c["id"]) / "result.mp4" for c in clips]
    seen = [probe(p) for p in files]
    if not all(s["video"] and s["seconds"] for s in seen):
        raise RuntimeError("a clip without a picture or length")
    if sum(s["seconds"] for s in seen) > JOIN_SECONDS:
        raise Refused(f"Zusammen höchstens {JOIN_SECONDS // 60} Minuten")
    w, h = (int(seen[0]["video"][k]) // 2 * 2 for k in ("width", "height"))
    rate, fps = rate_of(seen[0]["video"])
    args, graph, total = [], "", 0.0
    for i, (p, s) in enumerate(zip(files, seen)):
        args += ["-i", p]
        skip = 1 if i and clips[i].get("continues") == clips[i - 1]["id"] else 0
        n = max(1, round((s["seconds"] - skip / rate_of(s["video"])[1]) * fps))        # frames it gives
        length = n / fps
        total += length
        graph += (f"[{i}:v:0]trim=start_frame={skip},setpts=PTS-STARTPTS,fps={rate},"
                  f"scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
                  f"format=yuv420p,tpad=stop_mode=clone:stop=2,trim=end_frame={n},setpts=PTS-STARTPTS[v{i}];")
        sound = (f"[{i}:a:0]atrim=start={skip / rate_of(s['video'])[1]:.4f},asetpts=PTS-STARTPTS,aresample=48000,"
                 if s["audio"] else "anullsrc=r=48000:cl=stereo,")
        # to the frame's length, and faded for a moment: a hard cut in the sound clicks
        graph += (sound + f"aformat=sample_fmts=fltp:channel_layouts=stereo,apad,atrim=end={length:.4f},"
                  f"afade=t=in:d=0.02,afade=t=out:st={max(0, length - 0.02):.4f}:d=0.02[a{i}];")
    graph += "".join(f"[v{i}][a{i}]" for i in range(len(clips))) + f"concat=n={len(clips)}:v=1:a=1[v][a]"

    def make(d):
        ffmpeg(*args, "-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "18",
               "-preset", "medium", "-c:a", "aac", "-b:a", "192k", "-map_metadata", "-1", "-movflags", "+faststart",
               d / "result.mp4", timeout=900)
        poster(d)
    text = next((c["text"] for c in clips if c.get("text")), "")
    return made_now({"action": "join", "label": "Aneinandergehängt", "text": text, "video": True, "png": False,
                     "seconds": max(1, round(total)), "result_size": [w, h], "parent": clips[0]["id"],
                     "joined": [c["id"] for c in clips]}, make)


# Flüssiger: twice the pictures a second. Longest video, pictures a part has at
# most, and what a part may take of memory in ComfyUI.
SMOOTH, SMOOTH_SECONDS, SMOOTH_PART, SMOOTH_BYTES = "film-interpolation", 60, 240, 16e9


def smooth_job(f):
    clip = read_job(f.get("video") or "")
    if clip is None or not visible(clip) or clip["state"] != "done" or not clip.get("video"):
        raise Refused("das Video gibt es nicht (mehr)")
    src = job_path(clip["id"]) / "result.mp4"
    info = probe(src)
    if not info["video"]:
        raise RuntimeError("a clip without a picture")
    fps = rate_of(info["video"])[1]
    if fps > 35:
        raise Refused("Das Video ist schon flüssig")
    if info["seconds"] > SMOOTH_SECONDS + 1:
        raise Refused(f"Höchstens {SMOOTH_SECONDS} Sekunden")
    size = [int(info["video"]["width"]), int(info["video"]["height"])]
    # measured: 0.5 s a picture at 1280×704
    usual = 10 + info["seconds"] * fps * size[0] * size[1] / 901120 * 0.5
    return new_job({"action": "smooth", "label": "Flüssiger", "text": clip.get("text") or "", "video": True, "png": False,
                    "seconds": clip.get("seconds") or max(1, round(info["seconds"])), "result_size": size, "smooth": True,
                    "model_label": f"{round(2 * fps)} Bilder/s", "parent": clip["id"], "usual": round(usual)},
                   [("source.mp4", src)])


def run_smooth(job, d):
    """The video in parts of a few seconds, each beginning with the picture the
    one before ended on; put together, with the sound as it was."""
    jid, src = job["id"], d / "source.mp4"
    info = probe(src)
    film = info["video"]
    count = int(film.get("nb_frames") or 0) or round(info["seconds"] * rate_of(film)[1])
    part = max(24, min(SMOOTH_PART, int(SMOOTH_BYTES / (36 * film["width"] * film["height"]))))
    cuts = [(a, min(count - 1, a + part)) for a in range(0, count - 1, part)]
    files = []
    try:
        for i, (a, b) in enumerate(cuts):
            check_cancel(jid)
            if len(cuts) > 1:
                update_job(jid, phase=f"Abschnitt {i + 1} von {len(cuts)} …", part=[i + 1, len(cuts)])
            piece = d / f"part{i + 1}.mp4"
            files.append(piece)
            ffmpeg("-i", src, "-map", "0:v:0", "-vf", f"trim=start_frame={a}:end_frame={b + 1},setpts=PTS-STARTPTS",
                   "-c:v", "libx264", "-crf", "8", "-preset", "veryfast", piece)
            with piece.open("rb") as fh:
                r = requests.post(f"{ARGS.api}/v1/video/smooth", timeout=ARGS.timeout, headers=named(job),
                                  data={"multiplier": "2"}, files={"video": ("part.mp4", fh, "video/mp4")})
            if r.status_code != 200:
                raise RuntimeError(api_error(r))
            piece.write_bytes(r.content)
            if int((probe(piece)["video"] or {}).get("nb_frames") or 0) <= b - a + 1:
                raise RuntimeError("Das Video ist nicht flüssiger geworden")
        check_cancel(jid)
        # a part's last picture is the next one's first
        graph = "".join(f"[{i}:v:0]trim=end_frame={2 * (b - a) + (i + 1 == len(cuts))},setpts=PTS-STARTPTS[v{i}];"
                        for i, (a, b) in enumerate(cuts))
        graph += "".join(f"[v{i}]" for i in range(len(cuts))) + f"concat=n={len(cuts)}:v=1:a=0,format=yuv420p[v]"
        ffmpeg(*(x for p in files for x in ("-i", p)), "-i", src, "-filter_complex", graph, "-map", "[v]",
               "-map", f"{len(cuts)}:a:0?", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-c:a", "copy",
               "-map_metadata", "-1", "-movflags", "+faststart", d / "result.mp4", timeout=900)
    finally:
        for p in (*files, src):
            p.unlink(missing_ok=True)
    poster(d)
    update_job(jid, state="done", finished=time.time(), phase=None)
    app.logger.info("job %s smooth: %d part(s), %.0f s", jid, len(cuts), time.time() - job["started"])


# Größer and Ohne Personen: the video made again by LTX-2.5 with one of its own
# adapters. Of the image API's endpoint, the entry's name, the longest video in
# seconds, pixels a picture may have, pictures one pass takes, and what it
# costs, measured: M million pixels in all pictures of the result take
# a·M + b·M² seconds. "all": the most of them in one pass (8 s at 1280×704, 17 min).
VIDEO_EDITS = {
    "double": {"path": "upscale", "model": "ltx-25-video-upscale", "label": "Größer", "scale": 2,
               "seconds": 20, "pixels": 1_000_000, "part": 121, "cost": (1.3, 0)},
    "clean": {"path": "clean", "model": "ltx-25-video-clean", "label": "Ohne Personen", "scale": 1,
              "seconds": 10, "pixels": 1_000_000, "part": 10**6, "all": 173_000_000, "cost": (3.6, 0.012)},
}
EDIT_FADE = 8                                      # pictures two passes share, faded into each other


def video_edit_job(f):
    what = VIDEO_EDITS[f["action"]]
    clip = read_job(f.get("video") or "")
    if clip is None or not visible(clip) or clip["state"] != "done" or not clip.get("video"):
        raise Refused("das Video gibt es nicht (mehr)")
    src = job_path(clip["id"]) / "result.mp4"
    info = probe(src)
    if not info["video"]:
        raise RuntimeError("a clip without a picture")
    if info["seconds"] > what["seconds"] + 1:
        raise Refused(f"Höchstens {what['seconds']} Sekunden")
    w, h = int(info["video"]["width"]), int(info["video"]["height"])
    if w * h > what["pixels"] and what["scale"] > 1:
        raise Refused("Das Video ist schon groß")
    count = info["seconds"] * rate_of(info["video"])[1]
    most = min(what["pixels"], what.get("all", math.inf) / count)
    k = min(1, math.sqrt(most / (w * h)))                          # a phone's video comes back smaller
    size = [int(v * k * what["scale"]) // 2 * 2 for v in (w, h)]
    load, (a, b) = count * size[0] * size[1] / 1e6, what["cost"]
    return new_job({"action": f["action"], "label": what["label"], "text": clip.get("text") or "", "video": True, "png": False,
                    "seconds": clip.get("seconds") or max(1, round(info["seconds"])), "result_size": size,
                    "smooth": bool(clip.get("smooth")), "model": what["model"], "model_label": "LTX-2.5", "parent": clip["id"],
                    "usual": round(40 + a * load + b * load * load)},
                   [("source.mp4", src)])


def edit_cuts(count, part):
    """The passes over `count` pictures, (first, end): `part` at most each, two
    neighbours sharing EDIT_FADE, all about as long."""
    n = 1 if count <= part else -(-(count - EDIT_FADE) // (part - EDIT_FADE))
    each = (count + (n - 1) * EDIT_FADE) / n
    return [(round(i * (each - EDIT_FADE)), count if i + 1 == n else round(i * (each - EDIT_FADE) + each)) for i in range(n)]


def run_video_edit(job, d):
    """The video through LTX-2.5, in passes where it is long, faded into each
    other; in the size and length it had (or twice the size), with its own sound."""
    jid, src, what = job["id"], d / "source.mp4", VIDEO_EDITS[job["action"]]
    info = probe(src)
    film = info["video"]
    rate, fps = rate_of(film)
    count = int(film.get("nb_frames") or 0) or round(info["seconds"] * fps)
    w, h = (max(64, round(v / what["scale"] / 32) * 32) for v in job["result_size"])       # what the model takes
    cuts = edit_cuts(count, what["part"])
    files, seed = [], str(random.randrange(2**48))
    try:
        for i, (a, b) in enumerate(cuts):
            check_cancel(jid)
            if len(cuts) > 1:
                update_job(jid, phase=f"Abschnitt {i + 1} von {len(cuts)} …", part=[i + 1, len(cuts)])
            piece = d / f"part{i + 1}.mp4"
            files.append(piece)
            full = max(9, -(-(b - a - 1) // 8) * 8 + 1)                                # it counts 8n + 1
            ffmpeg("-i", src, "-map", "0:v:0", "-vf", f"trim=start_frame={a}:end_frame={b},setpts=N/({rate})/TB,scale={w}:{h}:flags=lanczos,"
                   f"setsar=1,tpad=stop_mode=clone:stop={full - (b - a)}", "-r", rate, "-frames:v", full, "-c:v", "libx264", "-crf", "8",
                   "-preset", "veryfast", "-pix_fmt", "yuv420p", piece)
            with piece.open("rb") as fh:
                r = requests.post(f"{ARGS.api}/v1/video/{what['path']}", timeout=ARGS.timeout, headers=named(job),
                                  data={"seed": seed}, files={"video": ("part.mp4", fh, "video/mp4")})
            if r.status_code != 200:
                raise RuntimeError(api_error(r))
            piece.write_bytes(r.content)
            if int((probe(piece)["video"] or {}).get("nb_frames") or 0) < b - a:
                raise RuntimeError("Das Video kam zu kurz zurück")
        check_cancel(jid)
        size = "{}:{}".format(*job["result_size"])
        graph = "".join(f"[{i}:v:0]trim=end_frame={b - a},settb=1/90000,setpts=N/({rate})/TB,fps={rate},scale={size}:flags=lanczos,setsar=1,"
                        f"format=yuv420p[v{i}];" for i, (a, b) in enumerate(cuts))
        last = "v0"
        for i, (a, _) in enumerate(cuts[1:], 1):
            graph += f"[{last}][v{i}]xfade=transition=fade:duration={EDIT_FADE / fps:.6f}:offset={a / fps:.6f}[x{i}];"
            last = f"x{i}"
        graph += f"[{last}]tpad=stop_mode=clone:stop=2,trim=end_frame={count}[v]"
        ffmpeg(*(x for p in files for x in ("-i", p)), "-i", src, "-filter_complex", graph, "-map", "[v]",
               "-map", f"{len(cuts)}:a:0?", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-c:a", "copy",
               "-map_metadata", "-1", "-movflags", "+faststart", d / "result.mp4", timeout=900)
    finally:
        for p in (*files, src):
            p.unlink(missing_ok=True)
    poster(d)
    update_job(jid, state="done", finished=time.time(), phase=None, seed=seed)
    app.logger.info("job %s %s: %d pass(es), %.0f s", jid, job["action"], len(cuts), time.time() - job["started"])


def own_job(f):
    """An uploaded video or piece of music, as an entry like any other: the video
    as H.264 for every browser, at most 1920 and 30 frames a second, the music as
    FLAC and MP3. No metadata: a phone writes the place into its videos."""
    up = request.files.get("file")
    if up is None:
        raise Refused("keine Datei")
    name = re.sub(r"\s+", " ", Path((up.filename or "").replace("\\", "/")).stem).strip()[:120]
    want = f.get("want")                               # music: also a video's sound

    def make(d):
        src = d / "upload"
        try:
            up.save(src)
            info = probe(src, *OWN_READ)
            film = info["video"] if want != "music" else None
            if not film and (want == "video" or not info["audio"]):
                raise Refused("das ist kein Video, das der Server lesen kann" if want == "video" else
                              "das ist weder Video noch Musik, die der Server lesen kann")
            longest = OWN_VIDEO_MAX if film else OWN_MUSIC_MAX
            if info["seconds"] > longest + 1:
                raise Refused(f"Höchstens {longest // 60} Minuten")
            if not film:
                ffmpeg(*OWN_READ, "-i", src, "-map", "0:a:0", "-ac", "2", "-ar", "48000", "-sample_fmt", "s16", "-t", longest,
                       "-map_metadata", "-1", "-c:a", "flac", d / "result.flac")
                seconds = probe(d / "result.flac")["seconds"]
                if seconds < 0.5:
                    raise Refused("die Aufnahme ist zu kurz")
                music_file(d, "mp3")
                return {"label": "Eigene Musik", "music": {"kind": "own"}, "formats": list(MUSIC_FORMATS), "seconds": max(1, round(seconds))}
            rate, fps = rate_of(film)
            # a phone's HDR as it is meant to look, not washed out; hable, the usual curve, made
            # white 60 % grey, mobius keeps it and the steps in what is brighter
            hdr = film.get("color_transfer") in ("smpte2084", "arib-std-b67")
            tone = ("zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=mobius:param=0.5:desat=0,"
                    "zscale=t=bt709:m=bt709:r=tv,") if hdr else ""
            ffmpeg(*OWN_READ, "-i", src, "-map", "0:v:0", "-map", "0:a:0?", "-t", longest, "-vf",
                   f"fps={rate if fps <= 30 else 30},scale='min(1920,iw)':'min(1920,ih)':force_original_aspect_ratio=decrease:"
                   f"force_divisible_by=2:flags=lanczos,{tone}setsar=1,format=yuv420p",
                   "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-c:a", "aac", "-b:a", "192k", "-ac", "2",
                   "-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart", d / "result.mp4", timeout=900)
            made = probe(d / "result.mp4")
            if not made["video"] or not made["seconds"]:
                raise RuntimeError("nothing came out")
            poster(d)
            return {"label": "Eigenes Video", "video": True, "seconds": max(1, round(made["seconds"])),
                    "result_size": [int(made["video"]["width"]), int(made["video"]["height"])]}
        finally:
            src.unlink(missing_ok=True)
    return made_now({"action": "own", "text": name, "png": False}, make)


def music_prompt(job):
    """What the music model reads: the style's tags, the voice, and the user's
    words in English, as these models are described to."""
    m = job["music"]
    sings = MUSIC_MODELS[m["kind"]].get("sings")
    styles = MUSIC_STYLES if sings else INSTRUMENTAL_STYLES
    own = job.get("text") or ""
    if own and job.get("lang") != "en":
        own = in_english(own, MUSIC_SYSTEM, "music.json")
    parts = ["solo instrument" if m.get("category") == "instrument" else "",
             styles[m["style"]][1] if m.get("style") in styles else "",
             SONG_VOICES[m["voice"]][1] if sings and m.get("voice") in SONG_VOICES else "", own]
    return ", ".join(p for p in parts if p)


# What a piece is saved as: the MP3 for listening, OGG for games (Android loops it
# without a gap, which MP3's padding leaves), FLAC to work on.
MUSIC_FORMATS = {
    "mp3": ("audio/mpeg", ["-c:a", "libmp3lame", "-q:a", "0"]),
    "ogg": ("audio/ogg", ["-map_metadata", "-1", "-c:a", "libvorbis", "-q:a", "7"]),
    "flac": ("audio/flac", None),
}


def music_file(d, fmt):
    """The piece in this format, made from the FLAC when first asked for; None: there is none."""
    path = d / f"result.{fmt}"
    if path.is_file() or not (d / "result.flac").is_file():
        return path if path.is_file() else None
    tmp = d / f"making-{uuid.uuid4().hex[:6]}.{fmt}"
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(d / "result.flac"), *MUSIC_FORMATS[fmt][1], str(tmp)],
                           capture_output=True, timeout=300)
        if r.returncode != 0:
            raise RuntimeError("ffmpeg: " + r.stderr.decode(errors="replace").strip()[-300:])
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def make_loop(job, d):
    """The piece cut to an endless loop (musicloop.py); as it is when it has no two places that match."""
    import musicloop
    raw = d / "whole.flac"
    (d / "result.flac").replace(raw)
    try:                                       # a sound has no beat to keep: a longer, softer blend
        found = musicloop.make(raw, d / "result.flac", job["seconds"], 1.5 if job["music"].get("category") == "sfx" else 0.3)
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as e:
        app.logger.warning("job %s: no loop: %s", job["id"], e)
        raw.replace(d / "result.flac")
        return {"failed": True}
    raw.unlink()
    if job["music"].get("category") == "sfx":  # rain has no beat, and is never alike
        found["rough"] = False
    return found


def run_music(job, d):
    """Musik: the piece through the image API, as FLAC; the MP3 from it."""
    m = job["music"]
    spec = MUSIC_MODELS[m["kind"]]
    prompt = music_prompt(job)
    check_cancel(job["id"])
    body = {"model": job["model"], "prompt": prompt, "duration": job["seconds"], "response_format": "flac"}
    if m.get("loop"):                          # up to twice as long: more places to choose a loop from
        n = job["seconds"]
        body["duration"] = min(300, max(n + 20, min(2 * n, n + 60)))
        body["prompt"] += ", steady energy from beginning to end, no intro, no ending"
    if spec.get("sings"):
        lyrics = m["lyrics"] if re.search(r"^\s*\[", m["lyrics"], re.M) else "[Verse]\n" + m["lyrics"]
        body.update(lyrics=lyrics, language=m["language"])
    else:
        body["reprompt"] = False               # broken in ComfyUI as it runs here, see set_music
    if spec.get("fine"):                      # as in song(): under 30 s the plan left the singing out
        body.update(plan=job["seconds"] >= 30, **{k: m[k] for k in ("bpm", "key") if m.get(k)})
    r = requests.post(f"{ARGS.api}/v1/audio/music", timeout=ARGS.timeout, headers=named(job), json=body)
    if r.status_code != 200:
        raise RuntimeError(api_error(r))
    check_cancel(job["id"])
    (d / "result.flac").write_bytes(r.content)
    extra = {"loop": make_loop(job, d)} if m.get("loop") else {}
    music_file(d, "mp3")
    update_job(job["id"], state="done", formats=list(MUSIC_FORMATS), **extra, finished=time.time(),
               prompt=body["prompt"], seed=r.headers.get("X-Seed"))
    app.logger.info("job %s music (%s): %d s in %.0f s", job["id"], job["model"], job["seconds"],
                    time.time() - job["started"])


def vision_state():
    """The image API's vision slot: (state, controllable, message)."""
    r = requests.get(f"{ARGS.api}/repair/status", timeout=10)
    v = r.json()["vision"]
    return v["state"], v["controllable"], v.get("message") or ""


def vision(action, jid):
    """Start or stop the vision slot through the image API and wait for it."""
    r = requests.post(f"{ARGS.api}/repair/vision", json={"action": action}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(api_error(r))
    want = "up" if action == "start" else "down"
    deadline = time.time() + 900
    while time.time() < deadline:
        if action == "start":
            check_cancel(jid)
        state, _, message = vision_state()
        if state == want:
            return
        if state in ("up", "down") and message:
            raise RuntimeError(message)
        time.sleep(3)
    raise RuntimeError(f"das Vision-Modell ist nach 15 min nicht {'da' if action == 'start' else 'weg'}")


def run_check(job, d):
    """Fehler suchen: the vision model's boxes for a generated picture."""
    jid = job["id"]
    state, controllable, _ = vision_state()
    started = False
    if state != "up":
        if not controllable:
            raise RuntimeError("ComfyUI läuft ohne Vision-Modell – über die Seite stoppen und neu starten, "
                               "dann startet es mit --vision " + str(getattr(ARGS, "vision_slot", 0) or "?"))
        update_job(jid, phase="Vision-Modell startet (ComfyUI gibt dafür seinen Speicher frei) …")
        stop_expander()                        # flash takes the room the expanding model holds
        started = True                         # stopped again below, also when cancelled while it starts
    try:
        if started:
            vision("start", jid)
        update_job(jid, phase="Vision-Modell sucht Fehler …")
        src = input_file(d)
        r = requests.post(f"{ARGS.api}/v1/images/check", timeout=ARGS.timeout,
                          data={"prompt": job.get("text") or ""},
                          files={"image": (src.name, src.read_bytes())})
        if r.status_code != 200:
            raise RuntimeError(api_error(r))
        found = r.json()
        check_cancel(jid)                      # flash cannot be stopped mid-answer: its answer is dropped
    finally:
        if started:
            update_job(jid, phase="Vision-Modell stoppt …")
            try:
                vision("stop", jid)
            except Exception as e:                                # noqa: BLE001
                app.logger.warning("vision stop: %s", e)
    shutil.copyfile(src, d / "result.png")
    update_job(jid, state="done", finished=time.time(), phase=None, result_size=found["size"],
               artifacts=found["artifacts"], remarks=found.get("remarks") or [])
    app.logger.info("job %s check: %d box(es) in %.0f s", jid, len(found["artifacts"]), time.time() - job["started"])


def crop_groups(boxes, margin=MARGIN):
    """Boxes whose crops (the box grown by margin, CROP_CONTEXT times over) meet,
    together — as the repair page groups them."""
    def reach(b):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        hw, hh = ((b[2] - b[0]) / 2 + margin) * CROP_CONTEXT, ((b[3] - b[1]) / 2 + margin) * CROP_CONTEXT
        return [cx - hw, cy - hh, cx + hw, cy + hh]
    groups = [([b], reach(b)) for b in boxes]
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                r, q = groups[i][1], groups[j][1]
                if r[0] < q[2] and q[0] < r[2] and r[1] < q[3] and q[1] < r[3]:
                    groups[i] = (groups[i][0] + groups[j][0],
                                 [min(r[0], q[0]), min(r[1], q[1]), max(r[2], q[2]), max(r[3], q[3])])
                    del groups[j]
                    merged = True
                    break
            if merged:
                break
    return [g for g, _ in groups]


def repair_prompt(base, boxes):
    clean = lambda t: re.sub(r"[.\s]+$", "", (t or "").strip())    # noqa: E731
    fixes = list(dict.fromkeys(clean(b[4]) for b in boxes if clean(b[4])))
    return ". ".join(x for x in (clean(base), "; ".join(fixes)) if x)


def run_repair(job, d):
    """Reparieren: the chosen boxes repainted, a run per group of crops."""
    jid = job["id"]
    image = input_file(d).read_bytes()
    groups = crop_groups(job["boxes"])
    seed = None
    for i, g in enumerate(groups):
        check_cancel(jid)
        if len(groups) > 1:
            update_job(jid, phase=f"Stelle {i + 1} von {len(groups)} …", part=[i + 1, len(groups)])
        r = requests.post(f"{ARGS.api}/v1/images/edits", timeout=ARGS.timeout, headers=named(job),
                          data={"model": job["model"], "prompt": repair_prompt(job.get("base"), g),
                                "boxes": json.dumps([[round(v) for v in b[:4]] for b in g]),
                                "margin": str(MARGIN), "n": "1", "response_format": "b64_json"},
                          files={"image": ("input.png", image, "image/png")})
        if r.status_code != 200:
            raise RuntimeError(api_error(r))
        image = base64.b64decode(r.json()["data"][0]["b64_json"])
        seed = r.json().get("seed")
    (d / "result.png").write_bytes(image)
    update_job(jid, state="done", finished=time.time(), phase=None, seed=seed, runs=len(groups),
               result_size=list(Image.open(io.BytesIO(image)).size))
    app.logger.info("job %s repair: %d box(es), %d run(s), %.0f s", jid, len(job["boxes"]), len(groups),
                    time.time() - job["started"])


# Animieren: told nothing of the sound, LTX lets the people babble words of no
# language (a short wish: all 6 seeds, voice nearly all of the sound). Naming a
# sound that is no voice keeps them quiet (5 of 6); forbidding speech does not,
# the words "voice" and "speech" call it up. Not where the wish wants a voice.
SOUND = " Audio: soft background music and the natural sounds of the scene."
# ✨ writes the sound itself, as such a line in English: then it is not added a second time
AUDIO_LINE = re.compile(r"\baudio\s*:", re.IGNORECASE)
TALKING = re.compile(r"\b(sprech|sprich|spricht|sagt|sage|rede|redet|ruft|rufen|singt|singen|sang|erzähl|flüster|"
                     r"speak|talk|say|sing|shout|whisper)", re.IGNORECASE)


# Talk and sing: the wish comes after the action's own prompt, never in its place.
# Tried with one photo, voice and seed: alone, "ganz gefühlvoll" — also with "Lips
# move exactly with the voice." after it, also spelled out by ✨ — kept the mouth
# shut through 5 s of speech; after the prompt it talked as without a wish. Its
# still camera goes when the wish names the camera.
# a camera that moves — "looks into the camera" is no reason to let it
CAMERA = re.compile(r"\b(zoom\w*|schwenk\w*|kamerafahrt|dolly|orbit\w*|pans?|panning|"
                    r"(kamera|camera)\s+(fährt|bewegt|schwenkt|zoomt|kreist|folgt|moves|pans|zooms|pushes|pulls|"
                    r"tracks|follows|circles|dollies))", re.IGNORECASE)
STILL = " The camera holds still."


def clip_prompt(job):
    spec = ACTIONS.get(job["action"])
    text = (job.get("text") or "").strip()
    prompt = text or (spec["prompt"] if spec else "")
    if job["action"] == "animate" and not TALKING.search(text) and not AUDIO_LINE.search(text):
        prompt = prompt.rstrip().rstrip(".") + "." + SOUND
    if job["action"] in ("talk", "sing") and text:
        base = spec["prompt"].replace(STILL, "") if CAMERA.search(text) else spec["prompt"]
        prompt = base + " " + text.rstrip().rstrip(".") + "."
    return prompt


def poster(d):
    """A still from the clip's first second, for the list and before it plays."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "0.5", "-i", str(d / "result.mp4"),
                        "-frames:v", "1", "-q:v", "3", str(d / "result.poster.jpg")],
                       capture_output=True, timeout=60)
    if r.returncode != 0:
        app.logger.warning("poster: %s", r.stderr.decode(errors="replace")[-200:])


_resumed = set()                               # taken over from before a restart
WAITS = "Wartet, bis ComfyUI läuft."


def resume_jobs():
    """What waited when the server last stopped waits again, in its order; the
    one that ran starts anew — once: a job that brought the server down twice
    is not tried a third time."""
    for job in sorted((j for j in all_jobs() if j["state"] in ("queued", "running")), key=lambda j: j["created"]):
        if job["state"] == "running":
            if job.get("phase") == "Wird abgebrochen …":
                update_job(job["id"], state="failed", finished=time.time(), error="Abgebrochen", cancelled=True)
                continue
            if job.get("restarted"):
                update_job(job["id"], state="failed", finished=time.time(),
                           error="vom Neustart des Servers unterbrochen")
                continue
            update_job(job["id"], state="queued", started=None, phase=None, restarted=True)
        _resumed.add(job["id"])
        _queue.put(job["id"])


def await_comfy(jid, pause=3):
    """After a restart of the whole computer ComfyUI may not run yet: a job
    from before waits for it instead of failing. (A new one is only sent with
    ComfyUI up.)"""
    while not all(api_status()):
        job = read_job(jid)
        if job is None or job["state"] != "queued":
            return
        if job.get("phase") != WAITS:
            with _jobs_lock:
                job = read_job(jid)
                if job is None or job["state"] != "queued":
                    return
                job["phase"] = WAITS
                write_job(job)
        time.sleep(pause)


def worker():
    while True:
        jid = _queue.get()
        try:
            if jid in _resumed:
                _resumed.discard(jid)
                await_comfy(jid)
            run_job(jid)
        except Exception:                                         # noqa: BLE001
            app.logger.exception("job %s", jid)


def janitor():
    """ComfyUI keeps its models in memory after a job; when nothing has run for
    a while, it lets them go, so an LLM started beside it finds the room."""
    looked = 0
    while True:
        if time.time() - looked > 3600:
            looked = time.time()
            try:
                empty_trash()
            except OSError as e:
                app.logger.warning("trash: %s", e)
        time.sleep(30)
        if (ARGS.free_after and not _last_done["freed"] and _queue.empty()
                and time.time() - _last_done["at"] > ARGS.free_after):
            try:
                requests.post(f"{ARGS.comfy}/free", json={"unload_models": True, "free_memory": True}, timeout=30)
                app.logger.info("ComfyUI: models unloaded after %d s idle", ARGS.free_after)
            except requests.RequestException:
                pass
            _last_done["freed"] = True
        if (getattr(ARGS, "expand_slot", 0) and time.time() - _expand["used"] > EXPAND_IDLE
                and (_expand["started"] or expander_state() is True)):
            stop_expander()


# ── ComfyUI itself ───────────────────────────────────────────

def api_status():
    """(image API up, ComfyUI up)."""
    try:
        r = requests.get(f"{ARGS.api}/repair/status", timeout=3)
        return True, bool(r.json().get("comfy", {}).get("up"))
    except (requests.RequestException, ValueError):
        return False, False


def mem_available_gib():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return None


def run_llmctl(action):
    try:
        if action == "start":
            cmd = [ARGS.llmctl, "start", ARGS.comfy_model, str(ARGS.comfy_slot), "--proxy"]
            if getattr(ARGS, "vision_slot", 0):  # for Fehler suchen: the image API starts it on request
                cmd += ["--vision", str(ARGS.vision_slot)]
        else:
            cmd = [ARGS.llmctl, "stop", str(ARGS.comfy_slot)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-4:])
        if r.returncode != 0:
            _comfy.update(state=None, message=tail or f"llmctl {action} failed")
            return
        if action == "start":
            deadline = time.time() + 300
            while time.time() < deadline and api_status() != (True, True):
                time.sleep(2)
            _comfy.update(state=None, message="" if api_status() == (True, True)
                          else "ComfyUI ist nicht hochgekommen — llmctl logs " + str(ARGS.comfy_slot))
        else:
            _comfy.update(state=None, message="")
    except Exception as e:                                        # noqa: BLE001
        _comfy.update(state=None, message=f"llmctl {action}: {e}")


# ── endpoints ────────────────────────────────────────────────

@app.get("/darkroom")
def page():
    return Response(PAGE.read_text(), mimetype="text/html", headers={"Cache-Control": "no-cache"})


@app.get("/darkroom/")
def page_slash():
    return page()


# The page was "Fotos" at /fotos until 1.86; bookmarks and home screens still go there.
@app.get("/fotos")
@app.get("/fotos/")
def old_page():
    return Response(status=301, headers={"Location": "/darkroom"})


@app.get("/darkroom/manifest.webmanifest")
def manifest():
    return jsonify({"name": "Darkroom", "short_name": "Darkroom", "start_url": "/darkroom", "scope": "/darkroom",
                    "display": "standalone", "background_color": "#161618", "theme_color": "#161618",
                    "icons": [{"src": "/darkroom/icon.svg", "sizes": "any", "type": "image/svg+xml"}],
                    # Android's share menu (installed as an app): photos → Darkroom
                    "share_target": {"action": "/darkroom/share", "method": "POST", "enctype": "multipart/form-data",
                                     "params": {"files": [{"name": "image", "accept": ["image/*"]}]}}})


# Teilen: photos shared from the phone's gallery come here (the manifest's
# share_target, Android; Apple has none for web apps), wait in an inbox for a
# day, and the page takes them as source pictures (#share=<ids>).
INBOX_KEEP = 86400


def inbox():
    return Path(ARGS.data) / "inbox"


@app.post("/darkroom/share")
def share():
    ids = []
    d = inbox()
    d.mkdir(parents=True, exist_ok=True)
    for f in [f for f in d.iterdir() if time.time() - f.stat().st_mtime > INBOX_KEEP]:
        f.unlink(missing_ok=True)
    for f in request.files.getlist("image")[:20]:
        data = f.read()
        try:
            im = Image.open(io.BytesIO(data))
            im.verify()
        except Exception:                                         # noqa: BLE001
            continue
        iid = uuid.uuid4().hex[:16]
        (d / iid).write_bytes(data)
        ids.append(iid)
    return Response(status=303, headers={"Location": "/darkroom" + ("#share=" + ",".join(ids) if ids else "")})


@app.get("/darkroom/api/inbox/<iid>")
def inbox_file(iid):
    if not re.fullmatch(r"[0-9a-f]{16}", iid) or not (inbox() / iid).is_file():
        return error("no such picture", 404)
    data = (inbox() / iid).read_bytes()
    kind = (Image.open(io.BytesIO(data)).format or "jpeg").lower()
    return Response(data, mimetype=f"image/{kind}", headers={"Cache-Control": "no-store"})


ICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<rect width="64" height="64" rx="14" fill="#2f6fdb"/>
<rect x="12" y="18" width="40" height="30" rx="5" fill="none" stroke="#fff" stroke-width="4"/>
<circle cx="32" cy="33" r="8" fill="none" stroke="#fff" stroke-width="4"/>
<rect x="24" y="12" width="16" height="8" rx="3" fill="#fff"/></svg>"""


@app.get("/darkroom/icon.svg")
def icon():
    return Response(ICON, mimetype="image/svg+xml", headers={"Cache-Control": "max-age=86400"})


@app.get("/darkroom/api/status")
def status():
    api, comfy = api_status()
    state = _comfy["state"] or ("up" if api and comfy else "starting" if api else "down")
    busy = [j for j in all_jobs() if j["state"] in ("queued", "running")]
    return jsonify({"comfy": state, "message": tr(_comfy["message"]), "busy": len(busy),
                    "slot": ARGS.comfy_slot, "version": getattr(ARGS, "version", "")})


@app.post("/darkroom/api/comfy")
def comfy():
    body = request.get_json(silent=True) or {}
    action = body.get("action")
    if action not in ("start", "stop"):
        return error("action is start or stop")
    free = mem_available_gib()
    if action == "start" and not body.get("force") and free is not None and free < FREE_NEEDED_GIB:
        return jsonify({"error": tr(f"Nur {free:.0f} GiB Speicher frei, ComfyUI braucht beim Bearbeiten "
                                 f"25–30 GB, für Videos über 40 GB. Läuft ein großes Sprachmodell? Erst das stoppen – "
                                 f"oder trotzdem starten."), "code": "memory"}), 409
    with _comfy_lock:
        if _comfy["state"]:
            return error(f"ComfyUI wird gerade schon {'gestartet' if _comfy['state'] == 'starting' else 'gestoppt'}", 409)
        if action == "stop" and any(j["state"] == "running" for j in all_jobs()):
            return error("Es läuft gerade eine Bearbeitung", 409)
        # Stop only what is ComfyUI with its image API — not whatever else holds the slot.
        if action == "stop" and not api_status()[0]:
            return error(f"Auf Slot {ARGS.comfy_slot} läuft keine ComfyUI mit Bild-API", 409)
        _comfy.update(state="starting" if action == "start" else "stopping", message="")
    threading.Thread(target=run_llmctl, args=(action,), daemon=True).start()
    return jsonify({"comfy": _comfy["state"]})


# ── Ausbauen: a short wish spelled out ───────────────────────
# "Als Almhütte" made a living room only darker; the image models want the
# look in full. A language model that sees the photo writes it, into the text
# field, where the user reads and changes it before anything runs. Tried on
# six wishes: Gemma-4 26B-A4B (gemma-moe) wrote old-wood walls, dark floor
# boards and loden for the cabin and a Hawaiian shirt for "Hawaii" on a
# marked shirt, up in 9 s, 3 s an answer; Qwen3-VL-8B made "rot" a black
# shirt, Qwen3.6-35B-A3B "Hawaii" a hibiscus flower on the chest. It runs on
# a slot of its own, started on the first request and stopped when idle.
EXPAND_SYSTEM = (
    "You turn a short wish for a photo edit into the full text an image model needs. Keep exactly what the wish "
    "asks for: its colours, things and style words mean what they say (German 'rot' is red, 'blau' blue, "
    "'Almhütte' an alpine cabin) and are never replaced by something else. Add only concrete detail that makes "
    "the wish visible: materials, colours, light, textures. Write in {lang}, one paragraph, at most 70 words, "
    "no preamble, no quotes.")
EXPAND_TASKS = {
    "restyle": "The room or place in the photo gets a new look; only its layout is kept, everything else comes "
               "from your text. Describe the whole scene as it should look: walls, floor, furniture, materials, "
               "colours, light.",
    "paint": "Only the area marked in translucent red is painted anew. Name the thing that fills it as a whole "
             "object, with its material and colour (for example 'a red T-shirt of light cotton') — never 'the "
             "area' or 'a surface'.",
    "edit": "The photo is changed by an instruction. Write the instruction, ending with what stays exactly the same.",
    "pose": "Someone or something new takes exactly the pose of the person in the photo, somewhere new; the "
            "photo's person and place are not kept. Describe who or what stands there and where, in full.",
    "expand": "The photo is continued beyond its edges. Describe the whole wider scene, the photo's part included.",
    "generate": "A picture is made from words alone. Describe the whole picture: subject, setting, light, style.",
    # with a reference picture: who the person is, or the style, comes from that
    "generate_person": "A picture is made of a person whose face, hair and age come from a reference picture that you do not "
                       "see. Never describe these, not even as man, woman or child: say 'the person'. Describe the rest: "
                       "pose and expression, clothes, setting, light.",
    "generate_style": "A picture is made in the style of a reference picture that you do not see. Never name a style, "
                      "technique, medium or mood of colour. Describe only what is to be seen: subject, setting, composition.",
    # LTX makes its sound from an English "Audio:" line only: an eagle's scream
    # described in German came out silent, with the line "Audio: … eagle scream,
    # rustle of flapping wings" loud wing beats (three seeds of three).
    "animate": "The photo comes to life as a clip of a few seconds with sound. Describe what happens in it: how "
               "the people, animals and things move, their faces; the camera holds still unless the wish says "
               "otherwise. Only what fits into a few seconds. End with one more line, always in English whatever "
               "the language of the rest, that begins with 'Audio:' and names what is heard: the sounds the wish "
               "asks for, else the natural sounds of the scene and soft background music; a voice only when the "
               "wish wants someone to speak or sing.",
    # The voice is the user's recording or typed words: only the performance is written.
    "talk": "The person in the photo speaks along to a voice recording; the words are given and not written "
            "here. Describe how they speak: expression, gaze, head and shoulders (hands only if the photo shows them), "
            "the mood. Never write what they say. The camera holds still unless the wish says otherwise. At most 50 words.",
    "sing": "The person in the photo sings a song along to its recording; the lyrics are given and not written "
            "here. Describe how they sing: expression, eyes, head and shoulders (hands only if the photo shows them), "
            "the mood. Never write lyrics. The camera holds still unless the wish says otherwise. At most 50 words.",
    # Qwen-Image Colorize reads a list of colours, applied to the whole picture.
    "colorize": "A black-and-white photo is coloured in. Name the main things in it with the colour each should "
                "get, as a comma-separated list ('blue sky, green trees, red wool coat'); keep every colour the "
                "wish names, choose natural ones for the rest. Only the list, at most 30 words.",
    # Kept to the manner: what else is named gets painted in, people above all.
    "art": "The photo is turned into {style}. Describe only how it is made, in that technique: line or brushwork, "
           "light, shades, surface, how the background is treated. The motif, its people and things stay as they "
           "are: do not list them and add none, unless the wish asks for it. At most 40 words.",
}
# Those that ✨ fills with no wish at all (from the photo), and those whose text
# the model reads only in English.
EXPAND_EMPTY = {"talk", "sing", "colorize", "animate", "restyle", "expand", "pose", "art"}
# Drawn by lot: left to choose, the model made it a lion, or always the last example named.
POSE_ROLES = ("a dancer on a stage", "a knight", "an astronaut", "a gardener", "a sailor", "a chef", "a diver",
              "a circus artist", "a mountaineer", "a detective of the 1920s", "a conductor", "a pirate")
# What to choose without a wish, where "what fits the photo" would leave it as it is.
EXPAND_NO_WISH = {
    "restyle": "There is no wish: choose one appealing new style or use for this place, clearly different from now.",
    "pose": "There is no wish: make it {role}, a human being, in a scene of their own that the pose suits.",
    "expand": "There is no wish: continue only what the photo shows at its edges; no new people or eye-catchers.",
    "animate": "There is no wish: choose one or two small, natural movements of what the photo shows.",
}
# Asked for in the task only, the Audio line came in German, as the system said.
EXPAND_SYSTEM_MORE = {"animate": " Exception: the last line, which begins with 'Audio:', is always in English."}
EXPAND_LANG = {"colorize": "English"}
# ✨ Text schreiben for Singen lassen: lyrics to fill the song, about the wish or the photo.
LYRICS_SYSTEM = (
    "You write the lyrics of a short {style} song that the person in the photo sings. Write in {lang}: about "
    "{lines} short lines that rhyme and are easy to sing, about the wish — or, without one, about the photo and "
    "who is in it. Mark the parts with [Verse] and [Chorus], each on a line of its own. Only the lyrics: no "
    "title, no preamble, no quotes, no explanation; never ask back.")
# … and for Musik: a song of its own, no photo, in the language it is sung in.
MUSIC_LYRICS_SYSTEM = (
    "You write the lyrics of a {style} song. Write in {lang}: exactly {lines} short lines in all — count them, the "
    "song is no longer — that rhyme and are easy to sing, about the wish, or, without one, about a cheerful, "
    "general theme. The parts: {parts}, each marked in square brackets on a line of its own; a repeated chorus is "
    "written out again. Only the lyrics: no title, no preamble, no quotes, no explanation; never ask back.")
# ✨ Text vorschlagen for Sprechen lassen: the words the photo says, short enough
# for the voice's VOICE_MAX seconds.
# Ausbauen for Musik's description; what the form says already (style, voice) is given along.
MUSIC_TEXT_SYSTEM = (
    "You spell out a short description of {what} for an audio model. Write in {lang}, one flowing description of 25 "
    "to 45 words: {tell}. Keep everything the wish says, from beginning to end, and add only what fits it: a "
    "calm wish stays calm to the end, whatever is usual in the genre. {never} Never name artists or "
    "existing works, nor BPM figures or keys. Only the description: no title, no preamble, no quotes, no "
    "explanation; never ask back.")
MUSIC_TEXT_KINDS = {                               # what it is, what to tell of it, what to leave out
    "song": ("a song", "mood, tempo in words, instruments, how it is sung", "Write no lyrics."),
    "music": ("an instrumental piece of music", "mood, tempo in words, instruments, how it develops",
              "There is no singing in it."),
    "instrument": ("a recording of one single instrument", "the instrument, its sound, the way it is played, the room",
                   "No other instrument and no singing."),
    "sfx": ("a sound recording", "what is heard, near and far, its character and how it changes, the room or place",
            "No music and no speech, unless the wish asks for it."),
}

SPEECH_SYSTEM = (
    "You write what the person in the photo says to the camera: a short spoken message in {lang}, at most "
    "{chars} characters, about {seconds} seconds spoken — about the wish, or, without one, a warm message that "
    "fits the photo and who is in it. Natural spoken language, one to three sentences. Only the words: no stage "
    "directions, no emojis, no quotes, no preamble; never ask back or explain.")

# A voice described in German is mostly not the voice asked for — "Alter Mann,
# tiefe Stimme" came out a high voice at 270 Hz, "Deep voice of an old man" at
# 87 Hz: Qwen3-TTS VoiceDesign reads English. So the description goes through
# the model first, once: kept in voices.json, the same words are the same voice.
VOICE_SYSTEM = (
    "Translate this description of a voice, in any language, into English for a voice designer, as one short "
    "sentence that begins with who speaks (e.g. \"An elderly man\"). Say only what it says: never add a pitch, "
    "pace, mood or anything else it does not mention. Only the sentence, at most 40 words; never ask back or "
    "explain.")


MUSIC_SYSTEM = (
    "Translate this description of a piece of music or of a sound, in any language, into English for an audio "
    "model: what is heard, genre, mood, instruments, tempo, voice, as far as it says — short phrases separated by "
    "commas. Never add anything it does not mention. Only the phrases, at most 60 words; never ask back or "
    "explain.")


def voice_in_english(description):
    """The description in English, as VoiceDesign understands it; as it is without the model."""
    return in_english(description, VOICE_SYSTEM, "voices.json")


def in_english(description, system, store):
    """A description translated by the language model as `system` says, kept in
    `store` so the same one stays the same; as it is without the model."""
    key = " ".join(description.lower().split())
    path = Path(ARGS.data) / store
    try:
        known = json.loads(path.read_text())
    except (OSError, ValueError):
        known = {}
    if key in known:
        return known[key]
    if not getattr(ARGS, "expand_slot", 0):
        return description
    try:
        ensure_expander()
        r = requests.post(f"{expander_url()}/v1/chat/completions", timeout=120, json={
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": description}],
            "max_tokens": 160, "temperature": 0})
        _expand["used"] = time.time()
        out = r.json()["choices"][0]["message"]["content"].strip().strip('"„“”').strip()
    except (Refused, requests.RequestException, ValueError, KeyError, IndexError) as e:
        app.logger.info("description not translated: %s", e)
        return description
    if not out:
        return description
    known[key] = out[:600]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(known, ensure_ascii=False, indent=1))
    tmp.replace(path)
    return known[key]


def clip_words(text, limit):
    """At most limit characters, ended at a sentence where one ends, else at a word."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(c) for c in ".!?")
    return cut[:end + 1] if end >= limit // 3 else cut[:cut.rfind(" ")].rstrip(",;:–- ") + "…"


EXPAND_IDLE = 1800                   # s without a request, then the model is stopped again
EXPAND_NEEDED_GIB = 32               # gemma-moe at Q8 with its mmproj
_expand = {"started": False, "used": 0.0, "warming": False}
_expand_lock = threading.Lock()


def expander_url():
    return f"http://127.0.0.1:{ARGS.expand_port}"


def expander_state():
    """None: nothing on the slot; True: our model; False: something else."""
    try:
        r = requests.get(f"{expander_url()}/v1/models", timeout=3)
        names = {m.get(k) for m in r.json().get("data", []) + r.json().get("models", []) for k in ("id", "name")}
        return ARGS.expand_model in names
    except (requests.RequestException, ValueError):
        return None


def ensure_expander():
    """The model up on its slot — started here if need be."""
    with _expand_lock:
        state = expander_state()
        if state is False:
            raise Refused(f"Auf Slot {ARGS.expand_slot} läuft ein anderes Modell")
        if state is None:
            free = mem_available_gib()
            if free is not None and free < EXPAND_NEEDED_GIB:
                raise Refused(f"Nur {free:.0f} GiB Speicher frei, das Sprachmodell braucht etwa 30 GB")
            r = subprocess.run([ARGS.llmctl, "start", ARGS.expand_model, str(ARGS.expand_slot), "--mmproj",
                                "--no-reasoning"], capture_output=True, text=True, timeout=300)
            if r.returncode != 0:
                raise Refused("llmctl: " + " ".join((r.stdout + r.stderr).strip().splitlines()[-2:]))
            deadline = time.time() + 240
            while expander_state() is not True:
                if time.time() > deadline:
                    raise Refused(f"Das Sprachmodell ist nicht hochgekommen — llmctl logs {ARGS.expand_slot}")
                time.sleep(1)
            _expand["started"] = True
        _expand["used"] = time.time()


def stop_expander():
    """Stop the model on its slot (for Fehler suchen's flash, or when idle) — also
    one an earlier run of this server started: it is ours if it runs there."""
    with _expand_lock:
        if not getattr(ARGS, "expand_slot", 0) or not (_expand["started"] or expander_state() is True):
            return
        subprocess.run([ARGS.llmctl, "stop", str(ARGS.expand_slot)], capture_output=True, timeout=120)
        _expand["started"] = False
        app.logger.info("expand: %s on slot %s stopped", ARGS.expand_model, ARGS.expand_slot)


def marked(data, mask_data):
    """The photo with the marked spot in translucent red, as the model is told; small, as JPEG."""
    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im).convert("RGB")
    if mask_data:
        alpha = Image.open(io.BytesIO(mask_data)).convert("RGBA").split()[3].resize(im.size)
        red = Image.new("RGB", im.size, (255, 0, 0))
        im = Image.composite(Image.blend(im, red, 0.45), im, alpha.point(lambda v: 255 if v < 128 else 0))
    im.thumbnail((768, 768))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


@app.post("/darkroom/api/song")
def song():
    """Singen lassen: the song from the lyrics, a style and a voice (ACE-Step XL
    through the image API, ~10 s), for the page to play and send on."""
    body = request.get_json(silent=True) or {}
    lyrics = (body.get("lyrics") or "").strip()
    if not lyrics:
        return error("Bitte erst einen Liedtext eingeben")
    if len(lyrics) > LYRICS_MAX:
        return error(f"Höchstens {LYRICS_MAX} Zeichen Liedtext")
    style = SONG_STYLES.get(body.get("style")) or next(iter(SONG_STYLES.values()))
    singer = SONG_VOICES.get(body.get("voice")) or next(iter(SONG_VOICES.values()))
    try:
        seconds = min(SONG_MAX, max(SECTION, int(body.get("seconds") or 20)))
    except (TypeError, ValueError):
        return error("ungültige Angabe")
    # [Verse] when none is marked: ACE-Step sings what stands under a section.
    # Under 30 s without its planning: planned, it left the singing out of half
    # the 20-s songs; from 30 s on, planned, it sang every one.
    if not re.search(r"^\s*\[", lyrics, re.M):
        lyrics = "[Verse]\n" + lyrics
    try:
        r = requests.post(f"{ARGS.api}/v1/audio/music", timeout=600,
                          json={"model": "ace-step-15-xl-turbo", "prompt": f"{style[1]}, {singer[1]}",
                                "lyrics": lyrics, "duration": seconds, "language": lang(), "plan": seconds >= 30})
    except requests.RequestException:
        return error("ComfyUI läuft nicht – bitte erst starten", 503)
    if r.status_code != 200:
        try:
            msg = r.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            msg = f"Fehler {r.status_code}"
        app.logger.info("song: %s", msg)
        return error("Das Lied hat nicht geklappt: " + msg, 502)
    return Response(r.content, mimetype="audio/mpeg")


@app.post("/darkroom/api/speak")
def speak():
    """Sprechen lassen from a text: the voice as WAV, for the page to play and send on.
    In one of llmctl's voices; or the recording sent along as "reference", cloned;
    or a voice from a "description" (designed once, then cloned)."""
    body = request.form if request.form or request.files else (request.get_json(silent=True) or {})
    text = (body.get("text") or "").strip()
    if not text:
        return error("Bitte erst einen Text eingeben")
    if len(text) > SPEAK_MAX:
        return error(f"Höchstens {SPEAK_MAX} Zeichen – mehr passt nicht in {VOICE_MAX} Sekunden")
    ask = {"input": text, "language": lang()}
    ref, description = request.files.get("reference"), (body.get("description") or "").strip()
    if ref:
        ask["reference_audio"] = base64.b64encode(ref.read()).decode()
    elif description:
        if len(description) > DESCRIBE_MAX:
            return error(f"Die Beschreibung höchstens {DESCRIBE_MAX} Zeichen")
        ask["voice_description"] = voice_in_english(description)
    elif body.get("voice") == "describe":
        return error("Bitte erst die Stimme beschreiben")
    else:
        ask["voice"] = body.get("voice") or ""
    try:
        r = requests.post(f"{ARGS.api}/v1/audio/speech", timeout=600, json=ask)
    except requests.RequestException:
        return error("ComfyUI läuft nicht – bitte erst starten", 503)
    if r.status_code != 200:
        try:
            msg = r.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            msg = f"Fehler {r.status_code}"
        app.logger.info("speak: %s", msg)
        return error("Das Sprechen hat nicht geklappt: " + msg, 502)
    return Response(r.content, mimetype="audio/wav")


@app.post("/darkroom/api/expand/warm")
def warm_expander():
    """Start the model in the background as the text field is entered, so that
    ✨ Ausbauen answers at once; quietly nothing when it cannot (memory, slot)."""
    if not getattr(ARGS, "expand_slot", 0):
        return error("Ausbauen ist hier nicht eingerichtet", 501)
    # up: it runs already — ✨ Ausbauen then does not say it is starting
    up = not _expand["warming"] and expander_state() is True
    if up:
        _expand["used"] = time.time()
    elif not _expand["warming"]:
        _expand["warming"] = True

        def warm():
            try:
                ensure_expander()
            except Exception as e:                                # noqa: BLE001
                app.logger.info("expand: not warmed: %s", e)
            finally:
                _expand["warming"] = False
        threading.Thread(target=warm, daemon=True).start()
    return jsonify({"ok": True, "up": up}), 202


@app.post("/darkroom/api/expand")
def expand_text():
    """A short wish as the full text the image model needs, in the page's language."""
    try:
        if not getattr(ARGS, "expand_slot", 0):
            return error("Ausbauen ist hier nicht eingerichtet", 501)
        f = request.form
        action, text = f.get("action", ""), (f.get("text") or "").strip()
        music = action == "music"                 # the lyrics for Musik
        lyrics, speech = action == "lyrics" or music, action == "speech"
        describe = action == "musictext"          # the description for Musik
        style = (MUSIC_STYLES if f.get("kind") == "song" else INSTRUMENTAL_STYLES).get(f.get("style"), ("", ""))[0]
        style = EN.get(style, style)              # its name: the tags ("upbeat", "energetic") won over a calm wish
        if describe and f.get("kind") not in MUSIC_TEXT_KINDS:
            raise Refused("Für diese Aktion gibt es kein Ausbauen")
        if action not in EXPAND_TASKS and not lyrics and not speech and not describe:
            raise Refused("Für diese Aktion gibt es kein Ausbauen")
        if not text and not lyrics and not speech and action not in EXPAND_EMPTY and not (describe and style):
            raise Refused("Erst ein paar Wörter schreiben")
        if len(text) > 2000:
            raise Refused("der Text ist zu lang")
        language = "German" if lang() == "de" else "English"
        data, _ = picture("image", "from") if action != "generate" and not music and not describe else (None, None)
        if not text and not data and action in EXPAND_EMPTY:
            raise Refused("Erst ein Foto wählen oder ein paar Wörter schreiben")
        # Lyrics and words to say need neither: without them a cheerful, general theme —
        # asked for the photo it lacked, the model asked back for it, into the text field.
        none = "There is no wish." if data else "There is no wish and no photo: choose a cheerful, general theme."
        if music:
            try:
                seconds = min(MUSIC_LENGTHS[-1], max(MUSIC_LENGTHS[0], int(f.get("seconds") or 60)))
            except ValueError:
                seconds = 60
            style = MUSIC_STYLES.get(f.get("style"), ("", "pop"))[1].split(",")[0]
            system = MUSIC_LYRICS_SYSTEM.format(
                style=style, lines=music_lines(seconds), parts=music_parts(music_lines(seconds)),
                lang=EN[MUSIC_LANGUAGES.get(f.get("language"), "Deutsch" if lang() == "de" else "Englisch")])
            content = [{"type": "text", "text": f"The wish: {text}" if text else "There is no wish."}]
        elif lyrics:
            try:
                seconds = min(SONG_MAX, max(SECTION, int(f.get("seconds") or 20)))
            except ValueError:
                seconds = 20
            style = SONG_STYLES.get(f.get("style"), ("", "pop"))[1].split(",")[0]
            # three lines a section; two in the songs made without ACE-Step's
            # planning (under 30 s), which sang four lines in 20 s, six only in part
            system = LYRICS_SYSTEM.format(style=style, lang=language,
                                          lines=round(seconds / SECTION * (3 if seconds >= 30 else 2)))
            content = [{"type": "text", "text": f"The wish: {text}" if text else none}]
        elif describe:
            what, tell, never = MUSIC_TEXT_KINDS[f["kind"]]
            system = MUSIC_TEXT_SYSTEM.format(lang=language, what=what, tell=tell, never=never)
            voice = SONG_VOICES.get(f.get("voice"), ("", ""))[1] if f["kind"] == "song" else ""
            content = [{"type": "text", "text": "\n".join(x for x in (
                f"The genre: {style}" if style else "", f"The voice: {voice}" if voice else "",
                f"The wish: {text}" if text else "There is no wish: choose what fits the genre.") if x)}]
        elif speech:
            system = SPEECH_SYSTEM.format(lang=language, chars=SPEAK_MAX, seconds=VOICE_MAX)
            content = [{"type": "text", "text": f"The wish: {text}" if text else none}]
        else:
            system = EXPAND_SYSTEM.format(lang=EXPAND_LANG.get(action, language)) + EXPAND_SYSTEM_MORE.get(action, "")
            wish = f"The wish: {text}" if text else EXPAND_NO_WISH.get(
                action, "There is no wish: choose what fits the photo.").format(role=random.choice(POSE_ROLES))
            task = EXPAND_TASKS[f"generate_{f['ref']}" if action == "generate" and f.get("ref") in REF_KINDS else action]
            if action == "art":
                task = task.format(style=STYLES.get(f.get("style"), next(iter(STYLES.values())))[1])
            content = [{"type": "text", "text": f"{task}\n{wish}"}]
        if data:
            mask = request.files["mask"].read() if "mask" in request.files else None
            try:
                jpg = marked(data, mask)
            except Exception:                                     # noqa: BLE001
                raise Refused("das ist kein Bild, das der Server lesen kann") from None
            content.insert(0, {"type": "image_url",
                               "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode()}})
        ensure_expander()
        r = requests.post(f"{expander_url()}/v1/chat/completions", timeout=120, json={
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "max_tokens": 2000 if music else 800 if lyrics else 120 if speech else 260,
            "temperature": 0.8 if lyrics or speech or (not text and action == "restyle") else 0.3})
        _expand["used"] = time.time()
        out = r.json()["choices"][0]["message"]["content"].strip().strip('"„“”').strip()
        if not out:
            raise Refused("Das Sprachmodell hat nichts geschrieben")
        if speech:
            return jsonify({"text": clip_words(out, SPEAK_MAX)})
        if music:                                  # more lines than the song has room for are not sung
            out = clip_lines(out, math.ceil(music_lines(seconds) * 1.25))
        return jsonify({"text": out[:MUSIC_LYRICS_MAX if music else LYRICS_MAX if lyrics else 2000]})
    except Refused as e:
        return error(str(e))
    except (requests.RequestException, ValueError, KeyError, IndexError):
        return error("Das Sprachmodell antwortet nicht", 502)


def own_file():
    return Path(ARGS.data) / "prompts.json"


def own_prompts():
    """The user's own templates, kept beside the jobs so phone and desk see the same."""
    try:
        return json.loads(own_file().read_text())
    except (OSError, ValueError):
        return []


def write_own(items):
    path = own_file()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=1))
    tmp.replace(path)


@app.get("/darkroom/api/prompts")
def prompts():
    """The library of prompts the page searches (darkroom_prompts.json), the
    user's own first under their own topic."""
    try:
        data = json.loads(PROMPTS.read_text())
    except (OSError, ValueError):
        data = {"topics": [], "prompts": []}
    data.pop("_comment", None)
    topics_en = data.pop("topics_en", None)
    if lang() == "en":
        data["topics"] = topics_en or data["topics"]
        names = dict(zip(json.loads(PROMPTS.read_text())["topics"], data["topics"])) if topics_en else {}
        data["prompts"] = [dict(p, topic=names.get(p["topic"], p["topic"]), **p["en"]) if p.get("en") else p
                           for p in data["prompts"]]
    for p in data["prompts"]:
        p.pop("en", None)
    own = [p for p in own_prompts() if visible(p)]
    if own:
        data["topics"] = [tr(OWN_TOPIC)] + data["topics"]
        data["prompts"] = [dict(p, topic=tr(OWN_TOPIC), own=True, tags=[]) for p in own] + data["prompts"]
    return jsonify(data)


@app.post("/darkroom/api/prompts")
def save_prompt():
    f = request.get_json(silent=True) or {}
    title = " ".join(str(f.get("title") or "").split())[:60]
    text = str(f.get("text") or "").strip()
    action = f.get("action")
    if not title or not text:
        return error("Titel und Text fehlen")
    if len(text) > 2000:
        return error("Der Text ist zu lang (höchstens 2000 Zeichen)")
    spec = ACTIONS.get(action)
    if action != "generate" and (not spec or spec["text"] is None):
        return error("Für diese Aktion gibt es keine Vorlagen")
    # only what the action has: Erweitern's sides, a style, Form behalten
    o, options = f.get("options") or {}, {}
    if spec and spec.get("sides") and o.get("sides") in SIDES:
        options["sides"] = o["sides"]
    if spec and spec.get("styles") and o.get("style") in STYLES:
        options["style"] = o["style"]
    if spec and spec.get("keep") and o.get("keep") in ("0", "1"):
        options["keep"] = o["keep"]
    with _own_lock:
        items = own_prompts()
        if len([p for p in items if p.get("user") == current_user()]) >= OWN_MAX:
            return error(f"Schon {OWN_MAX} eigene Vorlagen – bitte erst welche löschen", 409)
        item = {"id": uuid.uuid4().hex[:8], "title": title, "action": action, "text": text}
        if current_user():
            item["user"] = current_user()
        if options:
            item["options"] = options
        write_own([item] + items)
    return jsonify(item), 201


@app.delete("/darkroom/api/prompts/<pid>")
def delete_prompt(pid):
    with _own_lock:
        items = own_prompts()
        rest = [p for p in items if p.get("id") != pid or not visible(p)]
        if len(rest) == len(items):
            return error("Diese Vorlage gibt es nicht", 404)
        write_own(rest)
    return jsonify({"deleted": pid})


@app.get("/darkroom/api/actions")
def actions():
    have = None
    try:
        r = requests.get(f"{ARGS.api}/v1/models", timeout=10)
        have = {m["id"] for m in r.json()["data"]}
    except (requests.RequestException, ValueError, KeyError):
        pass
    voices = []                                   # Sprechen lassen from a text, when there are any
    try:
        r = requests.get(f"{ARGS.api}/v1/audio/voices", timeout=10)
        voices = r.json()["voices"] if r.ok else []
    except (requests.RequestException, ValueError, KeyError):
        pass
    def avail(model):
        return None if have is None else model in have

    def unc(model):
        return None if model not in UNCENSORED else avail(UNCENSORED[model])

    out = []
    for key, a in ACTIONS.items():
        fast, best = a["model"]
        out.append({"id": key, "label": tr(a["label"]), "hint": tr(a["hint"]), "text": a["text"],
                    "text_label": tr(a.get("text_label")), "text_placeholder": tr(a.get("text_placeholder")),
                    # (fewer words than this, the hint shown under the text)
                    "short_hint": [a["short_hint"][0], tr(a["short_hint"][1])] if a.get("short_hint") else None,
                    "qualities": (fast != best or bool(a.get("video"))) and not a.get("models"),
                    "seconds": a["seconds"], "end_seconds": a.get("end_seconds"),
                    "models": bool(a.get("models")), "second": bool(a.get("second")),
                    "sides": bool(a.get("sides")), "mask": bool(a.get("mask")),
                    "mask_optional": a.get("mask") == "optional",
                    "video": bool(a.get("video")), "second_label": tr(a.get("second_label")),
                    "audio": bool(a.get("audio")), "styles": bool(a.get("styles")), "song": bool(a.get("song")),
                    "keep": bool(a.get("keep")), "keep_available": avail(a["keep"][0]) if a.get("keep") else None,
                    "variants": bool(a.get("variants")),
                    "expand": key in EXPAND_TASKS and bool(getattr(ARGS, "expand_slot", 0)),
                    "expand_empty": key in EXPAND_EMPTY,
                    "group": tr(next(g for g, ids in GROUPS for i in ids if i == key)),
                    "second_available": avail(FIRST_LAST) if a.get("video") else True,
                    "available": avail(fast), "best_available": avail(best),
                    "uncensored": [unc(fast), unc(best)]})
    for key, r in RECIPES.items():
        specs = [ACTIONS[a] for a in r["steps"]]
        out.append({"id": key, "label": tr(r["label"]), "hint": tr(r["hint"]), "text": None, "steps": r["steps"],
                    "qualities": True, "variants": False, "expand": False, "group": tr("Rezepte"),
                    "video": bool(specs[-1].get("video")), "seconds_steps": [a["seconds"] for a in specs],
                    "seconds": [sum(a["seconds"][0] for a in specs), sum(a["seconds"][1] for a in specs)],
                    "available": None if have is None else all(avail(a["model"][0]) for a in specs),
                    "best_available": None if have is None else all(avail(a["model"][1]) for a in specs),
                    "uncensored": [None, None]})

    def models(table):
        # a clip from a prompt needs its first frame's model too, and is as uncensored as that
        return [dict(v, id=k, hint=tr(v["hint"]),
                     available=avail(k) if avail(k) is False else avail(v.get("frame_model", k)),
                     uncensored=unc(v.get("frame_model", k))) for k, v in table.items()]

    return jsonify({"actions": out, "edit_models": models(EDIT_MODELS), "gen_models": models(GEN_MODELS),
                    "ref_models": models(REF_MODELS),
                    "aspects": list(ASPECTS), "clip_seconds": list(CLIP_SECONDS), "voice_max": VOICE_MAX,
                    "voices": voices, "speak_max": SPEAK_MAX, "song_max": SONG_MAX, "lyrics_max": LYRICS_MAX,
                    "song_styles": [[k, tr(v[0])] for k, v in SONG_STYLES.items()],
                    "song_voices": [[k, tr(v[0])] for k, v in SONG_VOICES.items()],
                    "music": music_offer(avail), "smooth": avail(SMOOTH) is not False, "smooth_max": SMOOTH_SECONDS,
                    "video_edits": {k: [v["seconds"], v["pixels"] if v["scale"] > 1 else 0] for k, v in VIDEO_EDITS.items() if avail(v["model"]) is not False},
                    "variants_max": VARIANTS_MAX, "expand": bool(getattr(ARGS, "expand_slot", 0)),
                    "groups": [tr(g) for g, _ in GROUPS], "styles": [[k, tr(v[0])] for k, v in STYLES.items()]})


def music_lines(seconds):
    """How many lines fill a song: two for 10 s in the ones made without
    ACE-Step's planning, then about 2.5, with room for an intro and a break."""
    return max(2, round(seconds / 10 * (2 if seconds < 30 else 2.5)))


def music_parts(lines):
    """The parts a song of so many lines has room for."""
    return ("one [Verse] and nothing else" if lines <= 5 else "one [Verse] and one [Chorus]" if lines <= 10
            else "[Verse] and [Chorus] in turn" if lines <= 30 else "[Verse] and [Chorus] in turn, with a [Bridge] late")


def clip_lines(text, limit):
    """The first `limit` sung lines; no part's mark, or its first line alone, at the end of what was cut."""
    out, n, part, cut = [], 0, 0, False            # part: the sung lines of the part it is in
    for line in text.splitlines():
        mark = line.strip().startswith("[")
        if line.strip() and not mark and n == limit:
            cut = True
            break
        out.append(line)
        if mark:
            part = 0
        elif line.strip():
            n, part = n + 1, part + 1
    while out and not out[-1].strip():
        out.pop()
    if cut and part == 1 and n > 1:
        out.pop()
    while out and (not out[-1].strip() or out[-1].strip().startswith("[")):
        out.pop()
    return "\n".join(out)


def music_offer(avail):
    """What the page's Musik offers."""
    return {"models": [{"id": k, "label": tr(v["label"]), "hint": tr(v["hint"]), "sings": bool(v.get("sings")),
                        "fine": bool(v.get("fine")), "times": v["seconds"], "available": avail(v["model"])}
                       for k, v in MUSIC_MODELS.items()],
            "loop": importlib.util.find_spec("numpy") is not None,
            "lengths": list(MUSIC_LENGTHS), "lyrics_max": MUSIC_LYRICS_MAX, "bpm": list(MUSIC_BPM), "keys": MUSIC_KEYS,
            **{name: [[k, tr(v[0] if isinstance(v, tuple) else v)] for k, v in table.items()]
               for name, table in (("styles", MUSIC_STYLES), ("instrumental_styles", INSTRUMENTAL_STYLES),
                                   ("voices", SONG_VOICES), ("languages", MUSIC_LANGUAGES),
                                   ("categories", MUSIC_CATEGORIES))}}


def music_jobs(f, text):
    """Musik: one job for each variant, each with a seed of its own."""
    kind = f.get("model") or next(iter(MUSIC_MODELS))
    if kind not in MUSIC_MODELS:
        raise Refused("unbekanntes Modell")
    spec = MUSIC_MODELS[kind]
    seconds = int(f.get("seconds") or 60)
    if seconds not in MUSIC_LENGTHS:
        raise Refused("ungültige Länge")
    styles = MUSIC_STYLES if spec.get("sings") else INSTRUMENTAL_STYLES
    m = {"kind": kind, "style": f.get("style") if f.get("style") in styles else None}
    if spec.get("sings"):
        m["lyrics"] = (f.get("lyrics") or "").replace("\r\n", "\n").strip()
        if not m["lyrics"]:
            raise Refused("Bitte erst einen Liedtext eingeben")
        if len(m["lyrics"]) > MUSIC_LYRICS_MAX:
            raise Refused(f"Höchstens {MUSIC_LYRICS_MAX} Zeichen Liedtext")
        m["voice"] = f.get("voice") if f.get("voice") in SONG_VOICES else next(iter(SONG_VOICES))
        m["language"] = f.get("language") if f.get("language") in MUSIC_LANGUAGES else lang()
    else:
        m["category"] = f.get("category") if f.get("category") in MUSIC_CATEGORIES else "music"
        if m["category"] != "music":
            m["style"] = None
        if f.get("loop") == "1":
            m["loop"] = True
        if m["category"] == "sfx" and not text:
            raise Refused("Bitte das Geräusch beschreiben")
    if not m["style"] and not text:
        raise Refused("Bitte einen Stil wählen oder die Musik beschreiben")
    if spec.get("fine"):
        if f.get("bpm"):
            m["bpm"] = min(MUSIC_BPM[1], max(MUSIC_BPM[0], int(f["bpm"])))
        if f.get("key") in MUSIC_KEYS:
            m["key"] = f["key"]
    n = min(VARIANTS_MAX, max(1, int(f.get("n") or 1)))
    group = {"group": uuid.uuid4().hex[:10], "variants": n} if n > 1 else {}
    return [new_job({"action": "music", "label": "Musik", "text": text, "lang": lang(), "music": m, "seconds": seconds,
                     "model": spec["model"], "model_label": spec["label"], "choice": kind, "png": False,
                     **(dict(group, variant=i + 1) if group else {})}) for i in range(n)]


def new_job(fields, files=()):
    """A job directory with its files and job.json, queued."""
    jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = job_path(jid)
    d.mkdir(parents=True)
    for name, body in files:
        if isinstance(body, Path):             # a result that stays as it is: no second copy of it
            os.link(body, d / name)
        else:
            (d / name).write_bytes(body)
    job = dict(fields, id=jid, state="queued", created=time.time())
    if current_user():
        job["user"] = current_user()
    with _jobs_lock:
        write_job(job)
    _queue.put(jid)
    return job


def repair_job(action, f):
    """Fehler suchen on a finished picture, or Reparieren from a check's boxes."""
    parent = read_job(f.get("from") or "")
    if parent is None or not visible(parent) or parent["state"] != "done" or parent.get("video") or parent.get("music"):
        raise Refused("das Bild gibt es nicht (mehr)")
    if action == "check" and parent.get("png"):
        raise Refused("ein freigestelltes Bild lässt sich nicht prüfen")   # Inpaint has no background there
    src = job_path(parent["id"]) / "result.png"
    # what the picture was made from, for the check and the repair prompt
    base = parent.get("base") if parent["action"] in ("check", "repair") else parent.get("text") or ""
    if action == "check":
        return new_job({"action": "check", "label": "Fehlersuche", "text": base, "base": base,
                        "parent": parent["id"], "png": False}, [("input.png", src.read_bytes())])
    if parent["action"] != "check":
        raise Refused("reparieren geht nach einer Fehlersuche")
    try:
        chosen = json.loads(f.get("boxes") or "[]")
    except ValueError:
        raise Refused("ungültige Stellen") from None
    if not chosen or not all(isinstance(b, list) and len(b) == 5 and all(isinstance(v, (int, float)) for v in b[:4])
                             and isinstance(b[4], str) for b in chosen):
        raise Refused("bitte mindestens eine Stelle wählen")
    quality = "best" if f.get("quality") == "best" else "fast"
    return new_job({"action": "repair", "label": "Repariert", "text": "; ".join(b[4] for b in chosen if b[4]),
                    "base": base, "boxes": chosen, "parent": parent["id"], "quality": quality,
                    "model": REPAIR_MODEL[1 if quality == "best" else 0], "png": False},
                   [("input.png", src.read_bytes())])


def recipe_jobs(recipe, f):
    """The jobs of a recipe: the first on the picture, each later one waiting
    for the one before and taking its result when its turn comes."""
    steps = RECIPES[recipe]["steps"]
    data, parent = picture("image", "from")
    if data is None:
        raise Refused("kein Bild")
    body, name, size = fit(data, steps[0])
    quality = "best" if f.get("quality") == "best" else "fast"
    chain, jobs = uuid.uuid4().hex[:10], []
    for i, action in enumerate(steps):
        spec = ACTIONS[action]
        fields = {"action": action, "label": spec["label"], "text": "", "quality": quality, "lang": lang(),
                  "model": spec["model"][1 if quality == "best" else 0], "model_label": None,
                  "png": bool(spec.get("png")), "recipe": recipe, "chain": chain, "step": i + 1, "steps": len(steps),
                  "parent": parent if i == 0 else None, "after": jobs[-1]["id"] if jobs else None,
                  "input_size": list(size) if i == 0 else None,
                  **({"video": True, "seconds": 5} if spec.get("video") else {})}
        jobs.append(new_job(fields, [(name, body)] if i == 0 else []))
    return jobs


def take_step_input(job, d):
    """A recipe's later step: the result of the step before, as its picture."""
    prev = read_job(job["after"])
    if prev is None or prev.get("cancelled"):
        raise Cancelled()
    if prev["state"] != "done":
        raise RuntimeError("Der Schritt davor hat nicht geklappt")
    body, name, size = fit((job_path(prev["id"]) / "result.png").read_bytes(), job["action"])
    (d / name).write_bytes(body)
    update_job(job["id"], input_size=list(size))


def voice(data, longest=VOICE_MAX):
    """The recording as WAV, cut to `longest` seconds to the sample, and its
    length. The phone records WebM/Opus or MP4/AAC; ffmpeg reads both."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "48000", "-f", "s16le", "pipe:1"],
                       input=data, capture_output=True, timeout=120)
    pcm = r.stdout[:longest * 48000 * 2]
    if r.returncode != 0 or len(pcm) < 48000:                     # under half a second
        raise Refused("die Aufnahme lässt sich nicht lesen" if r.returncode or not pcm else "die Aufnahme ist zu kurz")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
        w.writeframes(pcm)
    return buf.getvalue(), len(pcm) / (2 * 48000)


def clip_seconds(value):
    try:
        n = int(value or 5)
    except ValueError:
        raise Refused("ungültige Länge") from None
    if n not in CLIP_SECONDS:
        raise Refused("ein Video ist " + ", ".join(map(str, CLIP_SECONDS)) + " Sekunden lang")
    return n


def picture(field, from_field):
    """(bytes, parent job) of an uploaded picture or of an earlier result."""
    if field in request.files:
        return request.files[field].read(), None
    parent = request.form.get(from_field)
    if parent:
        job = read_job(parent) or {}
        src = job_path(parent) / "result.png"
        if job.get("video") and visible(job) and job["state"] == "done":
            src = last_frame(job_path(parent))
        if not src.is_file() or not visible(read_job(parent) or {}):
            raise Refused("dieses Ergebnis gibt es nicht mehr")
        return src.read_bytes(), parent
    return None, None


# A shaky connection can deliver one submit twice — the browser or the tunnel
# sends the upload again when the first answer does not come through (two equal
# jobs 0.2 s apart, the second waiting for the first). The page names each
# submit (X-Darkroom-Request); the same name again gets the first answer.
_submits = {}                                  # (user, name) → {"done": Event, "answer": (body, status), "at": t}
_submits_lock = threading.Lock()
SUBMIT_KEEP = 600                              # seconds a submit's answer is kept for a repeat


@app.post("/darkroom/api/jobs")
def create_job():
    name = (request.headers.get("X-Darkroom-Request") or "")[:64]
    if not name:
        return make_jobs()
    key, now = (current_user(), name), time.time()
    with _submits_lock:
        for k in [k for k, v in _submits.items() if now - v["at"] > SUBMIT_KEEP]:
            del _submits[k]
        first = _submits.get(key)
        if first is None:
            _submits[key] = mine = {"done": threading.Event(), "answer": None, "at": now}
    if first is not None:                      # a repeat: the first one's answer
        first["done"].wait(300)
        if first["answer"] is None:
            return error("der Auftrag wird noch angenommen", 503)
        return Response(first["answer"][0], status=first["answer"][1], mimetype="application/json")
    try:
        r = app.make_response(make_jobs())
        mine["answer"] = (r.get_data(), r.status_code)    # a refusal too: the page asks anew with a new name
        return r
    finally:
        mine["done"].set()


def make_jobs():
    if (request.content_length or 0) > OWN_BYTES:
        return error("die Datei ist zu groß", 413)
    try:
        f = request.form
        action = f.get("action", "")
        # A template's [placeholder] left as it is counts with its words.
        text = re.sub(r"\[([^\]]*)\]", r"\1", (f.get("text") or "")).strip()
        if len(text) > 2000:
            raise Refused("der Text ist zu lang")
        uncensored = f.get("uncensored") in ("1", "true", "on")
        if action == "generate":
            ref = f.get("ref") or None
            if ref and ref not in REF_KINDS:
                raise Refused("ungültige Angabe")
            table = REF_MODELS if ref else GEN_MODELS
            model = f.get("model") or next(iter(table))
            if model not in table:
                raise Refused("unbekanntes Modell")
            if not text:
                raise Refused("Was soll auf dem Bild sein? – bitte beschreiben")
            aspect = f.get("aspect") if f.get("aspect") in ASPECTS else "1:1"
            n = min(4, max(1, int(f.get("n") or 1)))
            video = bool(table[model].get("video"))
            fields = {"action": "generate", "label": "Erzeugt", "text": text, "aspect": aspect,
                      "size": (VIDEO_ASPECTS if video else ASPECTS)[aspect], "model": resolve(model, uncensored),
                      "model_label": table[model]["label"],
                      "uncensored": uncensored and model in UNCENSORED, "png": False, "choice": model}
            if video:
                frame = GEN_MODELS[model]["frame_model"]
                fields.update(video=True, label="Video", seconds=clip_seconds(f.get("seconds")),
                              quality="best" if f.get("quality") == "best" else "fast",
                              frame_model=resolve(frame, uncensored), uncensored=uncensored and frame in UNCENSORED)
            files = []
            if ref:
                data, parent = picture("image", "from")
                if data is None:
                    raise Refused("kein Bild")
                body, name, size = fit(data, "edit")
                files = [(name, body)]
                fields.update(ref=ref, parent=parent, input_size=list(size), usual=table[model]["seconds"])
            jobs = [new_job(fields, files) for _ in range(n)]       # one job per picture: each its own card
            return jsonify([public(j) for j in jobs])
        if action == "music":
            return jsonify([public(j) for j in music_jobs(f, text)])
        if action in ("score", "join", "own", "smooth", "adjust", *VIDEO_EDITS):
            try:
                return jsonify([public({"score": score_job, "join": join_job, "own": own_job, "smooth": smooth_job, "adjust": adjust_job}.get(action, video_edit_job)(f))])
            except (RuntimeError, OSError, subprocess.SubprocessError) as e:
                app.logger.warning("%s: %s", action, e)
                return error("Die Datei lässt sich nicht lesen" if action in ("own", "smooth", *VIDEO_EDITS) else "Das hat nicht geklappt" if action == "adjust" else "Das Zusammenfügen hat nicht geklappt", 500)
        if action in ("check", "repair"):
            return jsonify([public(repair_job(action, f))])
        if action in RECIPES:
            return jsonify([public(j) for j in recipe_jobs(action, f)])
        if action not in ACTIONS:
            raise Refused("unbekannte Aktion")
        spec = ACTIONS[action]
        if spec["text"] in ("prompt", "fill") and not text:
            raise Refused(f"{spec['text_label']} – bitte ausfüllen")
        quality = "best" if f.get("quality") == "best" else "fast"
        if spec.get("models"):
            model = f.get("model") or spec["model"][0]
            if model not in EDIT_MODELS:
                raise Refused("unbekanntes Modell")
            label = EDIT_MODELS[model]["label"]
        elif spec.get("keep") and f.get("keep") == "1":
            model, label = spec["keep"][1 if quality == "best" else 0], "Form behalten"
        else:
            model = spec["model"][1 if quality == "best" else 0]
            label = None
        style = f.get("style") if f.get("style") in STYLES else "watercolour"
        if spec.get("styles"):
            label = STYLES[style][0]
        data, parent = picture("image", "from")
        if data is None:
            raise Refused("kein Bild")
        marked = spec.get("mask") == "optional" and "mask" in request.files
        body, name, size = fit(data, action, marked=marked)
        files = [(name, body)]
        data2, parent2 = picture("image2", "from2") if spec.get("second") else (None, None)
        if data2 is not None and spec.get("video"):
            model, label = FIRST_LAST, "mit Endbild"
            body2, name2, _ = fit(data2, action, "input2")
            files.append((name2, body2))
        elif data2 is not None:
            if EDIT_MODELS[model]["images"] < 2:
                raise Refused(f"{label} nimmt nur ein Foto – für zwei Qwen-Image oder FLUX.2 dev wählen")
            body2, name2, _ = fit(data2, action, "input2")
            files.append((name2, body2))
        if spec.get("mask") and (marked or spec["mask"] != "optional"):
            if "mask" not in request.files:
                raise Refused("bitte erst die Stelle markieren")
            files.append(("mask.png", fit_mask(request.files["mask"].read(), size)))
        # a clip that goes on from another one; Nochmal sends the picture itself, and names that clip
        before = parent or f.get("continues")
        before = read_job(before) if before and spec.get("video") else None
        continues = before["id"] if before and before.get("video") and visible(before) else None
        seconds = clip_seconds(f.get("seconds")) if spec.get("video") and not spec.get("audio") else None
        if spec.get("audio"):
            if "audio" not in request.files:
                raise Refused("bitte erst etwas aufnehmen oder eine Audiodatei wählen")
            data = request.files["audio"].read()
            wav, length = voice(data, SONG_MAX if spec.get("song") else VOICE_MAX)
            files.append(("voice.wav", wav))
            if spec.get("song"):                  # as it came, for the sound under the video
                files.append(("song.audio", data))
            seconds = max(1, math.ceil(length - 1e-6))
        sides = f.get("sides") if f.get("sides") in SIDES else "wide"
        # Varianten: the same edit again, each with a seed of its own and a card of its own
        n = min(VARIANTS_MAX, max(1, int(f.get("n") or 1))) if spec.get("variants") else 1
        # the variants of one request belong together: the viewer goes from one to the next
        group = {"group": uuid.uuid4().hex[:10], "variants": n} if n > 1 else {}
        jobs = [new_job({"action": action, "label": spec["label"], "text": text, "quality": quality, "lang": lang(),
                       **(dict(group, variant=i + 1) if group else {}),
                       "model": resolve(model, uncensored), "model_label": label,
                       "uncensored": uncensored and model in UNCENSORED,
                       "parent": parent, "parent2": parent2, "two": data2 is not None,
                       "sides": sides if spec.get("sides") else None,
                       **({"marked": True} if marked else {}),
                       "input_size": list(size), "png": bool(spec.get("png")),
                       "style": style if spec.get("styles") else None,
                       # for Nochmal: Form behalten, and the model as the page offered it
                       "keep": f.get("keep") == "1" if spec.get("keep") else None,
                       "choice": f.get("model") or spec["model"][0] if spec.get("models") else None,
                       **({"song": {"lyrics": (f.get("lyrics") or "")[:LYRICS_MAX],
                                    "style": f.get("song_style") if f.get("song_style") in SONG_STYLES else None,
                                    "voice": f.get("song_voice") if f.get("song_voice") in SONG_VOICES else None,
                                    "seconds": int(f.get("song_seconds") or 0) or None}} if spec.get("song") else {}),
                       **({"video": True, "seconds": seconds} if spec.get("video") else {}),
                       **({"continues": continues} if continues else {})},
                        files) for i in range(n)]
        return jsonify([public(j) for j in jobs])
    except Refused as e:
        return error(str(e))
    except ValueError:
        return error("ungültige Angabe")


@app.get("/darkroom/api/jobs")
def list_jobs():
    """The newest RECENT, and the starred and the unfinished ones older than
    that; how many there are in all in X-Darkroom-Total, for the archive."""
    jobs = [j for j in all_jobs() if visible(j)]
    older = [j for j in jobs[RECENT:] if j.get("star") or j["state"] in ("queued", "running")]
    r = jsonify([public(j) for j in jobs[:RECENT] + older])
    r.headers["X-Darkroom-Total"] = str(len(jobs))
    return r


def archive_match(job, q, kind, star, failed, since, until):
    if q and not all(w in " ".join(str(job.get(k) or "") for k in ("text", "label", "model_label", "style")).lower()
                     + " " + ((job.get("music") or {}).get("lyrics") or "").lower()
                     + " " + tr(job.get("label") or "").lower() for w in q.split()):
        return False
    if kind and kind != ("music" if job.get("music") else "video" if job.get("video") else "image"):
        return False
    if star and not job.get("star") or failed and job["state"] != "failed":
        return False
    return (since is None or job["created"] >= since) and (until is None or job["created"] < until)


@app.get("/darkroom/api/archive")
def archive():
    """All jobs, nothing deleted but by hand: searched (q, in the wish, the
    action, the model), filtered (action, kind image|video|music, star, failed, since
    and until in epoch seconds), a page from offset. With the count of each
    action under the other filters, and what the whole archive takes on disk."""
    a = request.args
    try:
        since = float(a["since"]) if a.get("since") else None
        until = float(a["until"]) if a.get("until") else None
        offset = max(0, int(a.get("offset") or 0))
        limit = min(200, max(0, int(a.get("limit") or ARCHIVE_PAGE)))
    except ValueError:
        return error("ungültiger Filter")
    jobs = [j for j in all_jobs() if visible(j)]
    hits = [j for j in jobs if archive_match(j, (a.get("q") or "").strip().lower(), a.get("kind"), a.get("star") == "1",
                                             a.get("failed") == "1", since, until)]
    if a.get("pick") == "1":                   # pictures one can go on from
        hits = [j for j in hits if j["state"] == "done" and not j.get("video") and not j.get("music") and j["action"] != "check"]
    actions = {}
    for j in hits:
        n = actions.setdefault(j["action"], {"id": j["action"], "label": tr(j.get("label") or j["action"]), "n": 0})
        n["n"] += 1
    wanted = [x for x in (a.get("action") or "").split(",") if x]
    if wanted:
        hits = [j for j in hits if j["action"] in wanted]
    return jsonify({"total": len(hits), "all": len(jobs), "bytes": sum(job_bytes(j) for j in jobs),
                    "actions": sorted(actions.values(), key=lambda x: -x["n"]), "trash": len(trashed()),
                    "items": [public(j) for j in hits[offset:offset + limit]]})


@app.post("/darkroom/api/jobs/<jid>/star")
def star_job(jid):
    """A favourite: never pruned, and found with the history's ★."""
    try:
        job_path(jid)
    except Refused:
        return error("no such job", 404)
    on = bool((request.get_json(silent=True) or {}).get("on", True))
    job = update_job(jid, star=on)
    return jsonify(public(job)) if job else error("no such job", 404)


@app.get("/darkroom/api/jobs/<jid>")
def get_job(jid):
    try:
        job_path(jid)
    except Refused:
        return error("no such job", 404)
    job = read_job(jid)
    return jsonify(public(job)) if job else error("no such job", 404)


def small(d, which, src):
    """The thumbnail, made when first asked for."""
    cache = d / f"{which}.thumb.jpg"
    if not cache.is_file():
        im = Image.open(src)
        im = (im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else im.convert("RGB"))
        im.thumbnail((360, 360))
        if im.mode == "RGBA":                       # transparent: on light grey
            bg = Image.new("RGB", im.size, (225, 225, 225))
            bg.paste(im, mask=im.split()[3])
            im = bg
        im.save(cache, "JPEG", quality=82)
    return cache


def photo_jpeg(d):
    """A photo as JPEG: a quarter of the PNG, and what the phone's gallery expects."""
    cache = d / "result.jpg"
    if not cache.is_file():
        Image.open(d / "result.png").convert("RGB").save(cache, "JPEG", quality=92)
    return cache


def waveform(d):
    """A piece of music as a picture, white on nothing: what tells one from the other."""
    cache = d / "result.wave.png"
    src = next((p for p in (d / "result.mp3", d / "result.flac") if p.is_file()), None)
    if cache.is_file() or src is None:
        return cache if cache.is_file() else None
    tmp = d / f"making-{uuid.uuid4().hex[:6]}.png"
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-filter_complex",
                            "aformat=channel_layouts=mono,showwavespic=s=360x200:colors=white:scale=sqrt",
                            "-frames:v", "1", str(tmp)], capture_output=True, timeout=60)
        if r.returncode != 0:
            return None
        tmp.replace(cache)
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        tmp.unlink(missing_ok=True)
    return cache


def saved_file(job, d):
    """What Sichern gives for a finished job; None: nothing."""
    if job["state"] != "done" or job["action"] == "check":
        return None
    if job.get("music"):
        return music_file(d, "ogg" if (job.get("loop") or {}).get("seconds") else "mp3")
    if job.get("video"):
        return d / "result.mp4"
    return d / "result.png" if job.get("png") else photo_jpeg(d)


@app.get("/darkroom/api/zip")
def zip_jobs():
    """Several results in one file, as they would be saved one by one."""
    ids = [i for i in (request.args.get("ids") or "").split(",") if i][:BULK_MAX]
    out = tempfile.TemporaryFile(dir=ARGS.data)         # not in memory: clips add up
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for jid in dict.fromkeys(ids):
            try:
                d, job = job_path(jid), read_job(jid)
                src = saved_file(job, d) if job and visible(job) else None
            except (Refused, OSError):
                src = None
            if src is not None and src.is_file():
                z.write(src, f"{job['label'].lower()}-{jid}{src.suffix}".replace("/", "-"))
                n += 1
    if not n:
        out.close()
        return error("nichts zum Sichern dabei", 404)
    out.seek(0)
    return send_file(out, mimetype="application/zip", as_attachment=True,
                     download_name=time.strftime("darkroom-%Y%m%d-%H%M%S.zip"))


# ── the trash ────────────────────────────────────────────────
# A deleted job's directory moves there, whole, and goes for good after
# TRASH_DAYS; brought back it is as it was.

def trash_dir():
    return Path(ARGS.data) / "trash"


def trash_job(jid):
    """False: it runs, or is not there."""
    job = read_job(jid)
    if job is None or job["state"] == "running":
        return False
    fields = {"deleted": time.time()}
    if job["state"] == "queued":
        fields.update(state="failed", error="Abgebrochen", cancelled=True)
    update_job(jid, **fields)
    trash_dir().mkdir(parents=True, exist_ok=True)
    job_path(jid).rename(trash_dir() / jid)
    return True


def trashed():
    out = []
    for f in trash_dir().glob("*/job.json"):
        try:
            out.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    return sorted((j for j in out if visible(j)), key=lambda j: j.get("deleted") or 0, reverse=True)


def empty_trash(now=None):
    """What has lain there long enough goes for good."""
    for j in trashed():
        if (now or time.time()) - (j.get("deleted") or 0) > TRASH_DAYS * 86400:
            shutil.rmtree(trash_dir() / j["id"], ignore_errors=True)


@app.get("/darkroom/api/trash")
def list_trash():
    jobs = trashed()
    size = sum(f.stat().st_size for j in jobs for f in (trash_dir() / j["id"]).iterdir() if f.is_file())
    return jsonify({"items": [public(j) for j in jobs], "bytes": size, "days": TRASH_DAYS})


@app.get("/darkroom/api/trash/<tid>/thumb")
def trash_thumb(tid):
    job = next((j for j in trashed() if j["id"] == tid), None)
    if job is None:
        return error("no such job", 404)
    d = trash_dir() / job["id"]
    if job.get("music"):
        src = waveform(d)
        return send_file(src, mimetype="image/png", max_age=86400) if src else error("not there", 404)
    for which, src in (("result.poster", d / "result.poster.jpg"), ("result", d / "result.png"), ("input", input_file(d))):
        if src is not None and src.is_file():
            return send_file(small(d, which, src), mimetype="image/jpeg", max_age=86400)
    return error("not there", 404)


@app.post("/darkroom/api/bulk")
def bulk():
    """One thing done to several jobs: delete (into the trash), star, unstar;
    restore and purge for those in the trash. Answers which it was done to."""
    body = request.get_json(silent=True) or {}
    do, ids = body.get("do"), body.get("ids")
    if do not in ("delete", "star", "unstar", "restore", "purge") or not isinstance(ids, list) or len(ids) > BULK_MAX:
        return error("ungültige Angabe")
    done = []
    gone = {j["id"] for j in trashed()} if do in ("restore", "purge") else set()
    for jid in dict.fromkeys(str(i) for i in ids):
        if do in ("restore", "purge"):
            if jid not in gone:
                continue
            if do == "purge":
                shutil.rmtree(trash_dir() / jid, ignore_errors=True)
            else:
                (trash_dir() / jid).rename(job_path(jid))
                update_job(jid, deleted=None)
            done.append(jid)
            continue
        try:
            job = read_job(jid)
        except Refused:
            continue
        if job is None or not visible(job):
            continue
        if do == "delete":
            if not trash_job(jid):
                continue
        else:
            update_job(jid, star=do == "star")
        done.append(jid)
    return jsonify({"done": done})


@app.get("/darkroom/api/jobs/<jid>/<which>")
def job_image(jid, which):
    try:
        d = job_path(jid)
    except Refused:
        return error("no such job", 404)
    job = read_job(jid)
    if job is None or which not in ("input", "input2", "result", "poster", "mask", "audio", "last"):
        return error("no such job", 404)
    if which in ("mask", "audio"):                  # for Nochmal: the marked spot, the voice or the song
        src = d / "mask.png" if which == "mask" else next(
            (p for p in (d / "song.audio", d / "voice.wav") if p.is_file()), d / "voice.wav")
        if not src.is_file():
            return error("not there", 404)
        mime = "image/png" if which == "mask" else "audio/wav" if src.suffix == ".wav" else "audio/mpeg"
        return send_file(src, mimetype=mime, max_age=86400)
    if which == "last":
        if not job.get("video") or job["state"] != "done":
            return error("not there", 404)
        try:
            return send_file(last_frame(d), mimetype="image/png", max_age=86400)
        except (RuntimeError, OSError, subprocess.SubprocessError):
            return error("not there", 404)
    name = f"{job['label'].lower()}-{jid}"
    if job.get("music"):
        if request.args.get("thumb") and which == "result":
            src = waveform(d)
            return send_file(src, mimetype="image/png", max_age=86400) if src else error("not there", 404)
        fmt = request.args.get("format") or "mp3"
        src = music_file(d, fmt) if which == "result" and fmt in MUSIC_FORMATS and not request.args.get("thumb") else None
        if src is None:
            return error("not there", 404)
        return send_file(src, mimetype=MUSIC_FORMATS[fmt][0], max_age=86400, conditional=True,
                         as_attachment=bool(request.args.get("download")), download_name=f"{name}.{fmt}")
    if job.get("video") and which in ("result", "poster"):
        # The clip as it came (Range requests for the phone's player), and its still.
        if which == "result" and not request.args.get("thumb"):
            return send_file(d / "result.mp4", mimetype="video/mp4", max_age=86400, conditional=True,
                             as_attachment=bool(request.args.get("download")), download_name=name + ".mp4")
        which = "result.poster"
    if which == "poster":
        return error("not there", 404)
    src = d / "result.png" if which == "result" else d / "result.poster.jpg" if which == "result.poster" \
        else input_file(d, which)
    if src is None or not src.is_file():
        return error("not there", 404)
    if request.args.get("thumb"):
        return send_file(small(d, which, src), mimetype="image/jpeg", max_age=86400)
    if which == "result.poster":
        return send_file(src, mimetype="image/jpeg", max_age=86400)
    if which == "result" and not job.get("png"):
        return send_file(photo_jpeg(d), mimetype="image/jpeg", max_age=86400,
                         as_attachment=bool(request.args.get("download")), download_name=name + ".jpg")
    return send_file(src, max_age=86400, as_attachment=bool(request.args.get("download")),
                     download_name=name + src.suffix)


@app.post("/darkroom/api/jobs/<jid>/cancel")
def cancel_job(jid):
    """A waiting job is crossed out; a running one is asked to stop, and
    ComfyUI's current workflow interrupted — the image API's call then fails,
    and the job ends as Abgebrochen."""
    try:
        job_path(jid)
    except Refused:
        return error("no such job", 404)
    with _jobs_lock:
        job = read_job(jid)
        if job is None:
            return error("no such job", 404)
        if job["state"] == "queued":
            job.update(state="failed", finished=time.time(), error="Abgebrochen", cancelled=True)
            write_job(job)
            return jsonify(public(job))
        if job["state"] != "running":
            return error("läuft nicht mehr", 409)
        _cancel.add(jid)
        job.update(phase="Wird abgebrochen …")
        write_job(job)
    if job["action"] != "check":               # flash is not ComfyUI; its answer is dropped
        try:
            requests.post(f"{ARGS.comfy}/interrupt", json={}, timeout=10)
        except requests.RequestException as e:
            app.logger.warning("interrupt: %s", e)
    return jsonify(public(job))


# ── notifications ────────────────────────────────────────────

def push_file():
    return Path(ARGS.data) / "push.json"


def push_key():
    return webpush.load_key(Path(ARGS.data) / "vapid.pem")


def subscriptions():
    try:
        return json.loads(push_file().read_text())
    except (OSError, ValueError):
        return []


def write_subscriptions(items):
    tmp = push_file().with_suffix(".tmp")
    tmp.write_text(json.dumps(items))
    tmp.replace(push_file())


@app.before_request
def only_ones_own():
    """A job of another login is not there for this one (every route with <jid>)."""
    jid = (request.view_args or {}).get("jid")
    if jid and current_user():
        try:
            job = read_job(jid)
        except Refused:
            return None
        if job is not None and not visible(job):
            return error("no such job", 404)
    return None


@app.before_request
def seen():
    """The page sends its push device's id while it is looked at: a job that
    ends then needs no notification on that device."""
    dev = request.headers.get("X-Darkroom-Device")
    if dev:
        _seen[dev[:32]] = time.time()


def message(job, lng="de"):
    """What the notification says about a job that ended, in the language of
    the page that subscribed."""
    took = ""
    if job.get("started") and job.get("finished"):
        t = round(job["finished"] - job["started"])
        took = f" · {t} s" if t < 120 else f" · {t // 60}:{t % 60:02d} min"
    what = job["label"] + (" · " + job["model_label"] if job.get("model_label") else "")
    text = (job.get("text") or "").strip()
    if job["state"] == "done":
        if job["action"] == "check":
            n = len(job.get("artifacts") or [])
            body = f"{n} Stelle(n) gefunden" if n else "Keine Fehler gefunden"
        else:
            body = (text[:80] + ("…" if len(text) > 80 else "")) if text else "Zum Ansehen tippen"
        return {"title": tr(f"Fertig: {what}{took}", lng), "body": tr(body, lng), "tag": job["id"],
                "url": f"/darkroom#job={job['id']}"}
    return {"title": tr(f"Fehlgeschlagen: {what}", lng), "body": tr(job.get("error") or "", lng)[:160],
            "tag": job["id"], "url": f"/darkroom#job={job['id']}"}


def notify(jid):
    """Tell the subscribed browsers that a job ended — not for one cancelled,
    nor a device whose page is looked at."""
    if webpush is None:
        return
    job = read_job(jid)
    if job is None or job.get("cancelled") or job["state"] not in ("done", "failed"):
        return
    if job["state"] == "done" and job.get("step") and job["step"] < job["steps"]:
        return                                  # a recipe tells when its last step is done
    subs = subscriptions()
    if not subs:
        return
    payloads = {lng: json.dumps(message(job, lng), ensure_ascii=False).encode() for lng in ("de", "en")}

    def go():
        gone = []
        try:
            key = push_key()
        except Exception as e:                                    # noqa: BLE001
            app.logger.warning("push key: %s", e)
            return
        for sub in subs:
            if time.time() - _seen.get(sub["id"], 0) < SEEN_FOR:
                continue
            if job.get("user") and sub.get("user") not in (None, job["user"]):
                continue                        # another login's job
            try:
                status = webpush.send(sub["subscription"], payloads[sub.get("lang", "de")], key)
            except Exception as e:                                # noqa: BLE001
                app.logger.warning("push %s: %s", sub["id"], e)
                continue
            if status in (404, 410):
                gone.append(sub["id"])
            elif status >= 300:
                app.logger.warning("push %s: HTTP %s", sub["id"], status)
        if gone:
            with _push_lock:
                write_subscriptions([s for s in subscriptions() if s["id"] not in gone])
    threading.Thread(target=go, daemon=True).start()


@app.get("/darkroom/api/push")
def push_info():
    if webpush is None:
        return jsonify({"available": False})
    return jsonify({"available": True, "key": webpush.public_key(push_key())})


@app.post("/darkroom/api/push")
def push_subscribe():
    if webpush is None:
        return error("Benachrichtigungen gehen hier nicht (Python-Paket cryptography fehlt)", 501)
    sub = (request.get_json(silent=True) or {}).get("subscription") or {}
    endpoint, keys = sub.get("endpoint"), sub.get("keys") or {}
    if not (isinstance(endpoint, str) and endpoint.startswith("https://") and keys.get("p256dh") and keys.get("auth")):
        return error("ungültiges Abo")
    sid = uuid.uuid5(uuid.NAMESPACE_URL, endpoint).hex[:16]
    with _push_lock:
        items = [s for s in subscriptions() if s["id"] != sid]
        items.append({"id": sid, "subscription": {"endpoint": endpoint, "keys": {"p256dh": keys["p256dh"], "auth": keys["auth"]}},
                      "created": time.time(), "agent": request.headers.get("User-Agent", "")[:200], "lang": lang(),
                      **({"user": current_user()} if current_user() else {})})
        write_subscriptions(items[-20:])
    return jsonify({"id": sid}), 201


@app.delete("/darkroom/api/push/<sid>")
def push_unsubscribe(sid):
    with _push_lock:
        items = subscriptions()
        write_subscriptions([s for s in items if s["id"] != sid])
    return jsonify({"deleted": sid})


SW = """// Darkroom: notifications when a job is done. No fetch handler: the page is not cached.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("push", (e) => {
  let m = {};
  try { m = e.data.json(); } catch (err) { m = { title: "Darkroom", body: e.data ? e.data.text() : "" }; }
  e.waitUntil(self.registration.showNotification(m.title || "Darkroom", {
    body: m.body || "", tag: m.tag, data: { url: m.url || "/darkroom" }, icon: "/darkroom/icon.svg" }));
});
self.addEventListener("notificationclick", (e) => {
  e.notification.close();
  const url = new URL((e.notification.data && e.notification.data.url) || "/darkroom", self.location.origin).href;
  e.waitUntil((async () => {
    for (const c of await self.clients.matchAll({ type: "window", includeUncontrolled: true })) {
      if (new URL(c.url).pathname.startsWith("/darkroom") && "navigate" in c) { await c.focus(); return c.navigate(url); }
    }
    return self.clients.openWindow(url);
  })());
});
"""


# Hilfe: the gallery's Darkroom section, built by docs/build.py into
# docs/help/ in both languages, with the media it lists in media.txt.
@app.get("/darkroom/help")
def help_page():
    f = Path(ARGS.docs) / "help" / f"darkroom.{lang()}.html"
    if not f.is_file():
        return error("Die Hilfe ist nicht installiert (docs/help)", 404)
    return Response(f.read_text(), mimetype="text/html", headers={"Cache-Control": "no-cache"})


@app.get("/darkroom/help/media/<name>")
def help_media(name):
    try:
        listed = (Path(ARGS.docs) / "help" / "media.txt").read_text().split()
    except OSError:
        listed = []
    if name not in listed:
        return error("no such file", 404)
    return send_file(Path(ARGS.docs) / "media" / name, max_age=86400)


@app.get("/darkroom/sw.js")
def service_worker():
    # at /darkroom/, but for the page at /darkroom as well
    return Response(SW, mimetype="text/javascript",
                    headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/darkroom"})


@app.delete("/darkroom/api/jobs/<jid>")
def delete_job(jid):
    try:
        job = read_job(jid)
    except Refused:
        return error("no such job", 404)
    if job is None:
        return error("no such job", 404)
    if not trash_job(jid):
        return error("läuft gerade", 409)
    return jsonify({"deleted": jid})


@app.post("/darkroom/api/jobs/<jid>/keep")
def keep_variant(jid):
    """Keep this variant; the other ones of its group, all ended, go to the trash."""
    try:
        job_path(jid)
    except Refused:
        return error("no such job", 404)
    job = read_job(jid)
    if job is None:
        return error("no such job", 404)
    if not job.get("group"):
        return error("keine Variante", 409)
    others = [j for j in all_jobs() if j.get("group") == job["group"] and j["id"] != jid]
    if any(j["state"] in ("queued", "running") for j in others):
        return error("Die anderen Varianten laufen noch", 409)
    for j in others:
        trash_job(j["id"])
    update_job(jid, group=None, variant=None, variants=None)
    return jsonify({"deleted": [j["id"] for j in others]})


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


def main():
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--api", required=True, help="the image API, e.g. http://127.0.0.1:8089")
    p.add_argument("--comfy", required=True, help="ComfyUI itself, e.g. http://127.0.0.1:8009 (to free its memory)")
    p.add_argument("--comfy-slot", type=int, required=True)
    p.add_argument("--comfy-model", default="comfy")
    p.add_argument("--llmctl", required=True, help="llmctl itself, to start and stop ComfyUI")
    p.add_argument("--data", required=True, help="where the jobs are kept")
    p.add_argument("--expand-slot", type=int, default=0,
                   help="the slot for the model that spells out short wishes (Ausbauen); 0 for none")
    p.add_argument("--expand-port", type=int, default=0, help="its llama-server port")
    p.add_argument("--expand-model", default="gemma-moe", help="the llmctl model it starts there")
    p.add_argument("--version", default="", help="llmctl's version, shown small on the page")
    p.add_argument("--docs", default=str(Path(__file__).with_name("docs")),
                   help="the gallery's pages, for the help (docs/help, docs/media)")
    p.add_argument("--vision-slot", type=int, default=0,
                   help="slot of the vision model ComfyUI's image API starts for Fehler suchen (0: none)")
    p.add_argument("--timeout", type=int, default=3700)
    p.add_argument("--free-after", type=int, default=900,
                   help="seconds without a job after which ComfyUI unloads its models (0: never)")
    p.parse_args(namespace=ARGS)
    ARGS.api, ARGS.comfy = ARGS.api.rstrip("/"), ARGS.comfy.rstrip("/")
    jobs_dir().mkdir(parents=True, exist_ok=True)
    resume_jobs()
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=janitor, daemon=True).start()
    print(f"Darkroom on http://{ARGS.host}:{ARGS.port}/darkroom — image API {ARGS.api}, "
          f"ComfyUI on slot {ARGS.comfy_slot}, jobs in {jobs_dir()}", flush=True)
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    try:
        from waitress import serve
        serve(app, host=ARGS.host, port=ARGS.port, threads=8)
    except ImportError:
        app.run(host=ARGS.host, port=ARGS.port, threaded=True)


if __name__ == "__main__":
    main()
