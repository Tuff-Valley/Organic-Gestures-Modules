# ========================================================================
# Copyright 2026 Valerio Di Tommaso (@gyratina)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========================================================================
# project: Organic Gestures Modules (OGM)
# project-start: 2026-06-26 (yyyy-mm-dd)
# author-username: @gyratina (on GitHub)
# author-name: Valerio Di Tommaso
# author-email: contact.me@valerioditommaso.dev
# file-name: frame_graph.py
# ========================================================================

from dataclasses import dataclass
from typing import TypedDict

from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark


class FaceBlendshapes(TypedDict):
    _neutral: float            # 00 - Volto neutro/a riposo (segnale interno, di norma ignorato)
    browDownLeft: float        # 01 - Abbassamento della parte esterna del sopracciglio sinistro (accigliato)
    browDownRight: float       # 02 - Abbassamento della parte esterna del sopracciglio destro (accigliato)
    browInnerUp: float         # 03 - Sollevamento della parte interna di entrambe le sopracciglia (preoccupazione/sorpresa)
    browOuterUpLeft: float     # 04 - Sollevamento della parte esterna del sopracciglio sinistro
    browOuterUpRight: float    # 05 - Sollevamento della parte esterna del sopracciglio destro
    cheekPuff: float           # 06 - Guance gonfiate d'aria verso l'esterno
    cheekSquintLeft: float     # 07 - Sollevamento della guancia sinistra verso l'occhio (sorriso intenso)
    cheekSquintRight: float    # 08 - Sollevamento della guancia destra verso l'occhio (sorriso intenso)
    eyeBlinkLeft: float        # 09 - Chiusura della palpebra sinistra (ammiccamento)
    eyeBlinkRight: float       # 10 - Chiusura della palpebra destra (ammiccamento)
    eyeLookDownLeft: float     # 11 - Rotazione dell'occhio sinistro verso il basso
    eyeLookDownRight: float    # 12 - Rotazione dell'occhio destro verso il basso
    eyeLookInLeft: float       # 13 - Rotazione dell'occhio sinistro verso l'interno (naso)
    eyeLookInRight: float      # 14 - Rotazione dell'occhio destro verso l'interno (naso)
    eyeLookOutLeft: float      # 15 - Rotazione dell'occhio sinistro verso l'esterno (tempia)
    eyeLookOutRight: float     # 16 - Rotazione dell'occhio destro verso l'esterno (tempia)
    eyeLookUpLeft: float       # 17 - Rotazione dell'occhio sinistro verso l'alto
    eyeLookUpRight: float      # 18 - Rotazione dell'occhio destro verso l'alto
    eyeSquintLeft: float       # 19 - Strizzamento/contrazione dell'occhio sinistro
    eyeSquintRight: float      # 20 - Strizzamento/contrazione dell'occhio destro
    eyeWideLeft: float         # 21 - Spalancamento della palpebra sinistra
    eyeWideRight: float        # 22 - Spalancamento della palpebra destra
    jawForward: float          # 23 - Mandibola spinta in avanti
    jawLeft: float             # 24 - Mandibola spostata lateralmente a sinistra
    jawOpen: float             # 25 - Apertura della mandibola (bocca aperta)
    jawRight: float            # 26 - Mandibola spostata lateralmente a destra
    mouthClose: float          # 27 - Labbra tenute chiuse nonostante la mandibola abbassata
    mouthDimpleLeft: float     # 28 - Trazione indietro dell'angolo sinistro della bocca (fossetta)
    mouthDimpleRight: float    # 29 - Trazione indietro dell'angolo destro della bocca (fossetta)
    mouthFrownLeft: float      # 30 - Abbassamento dell'angolo sinistro della bocca (smorfia/tristezza)
    mouthFrownRight: float     # 31 - Abbassamento dell'angolo destro della bocca (smorfia/tristezza)
    mouthFunnel: float         # 32 - Labbra sporgenti a imbuto/O (come pronunciare "ooh")
    mouthLeft: float           # 33 - Spostamento laterale dell'intera bocca verso sinistra
    mouthLowerDownLeft: float  # 34 - Abbassamento del lato sinistro del labbro inferiore
    mouthLowerDownRight: float # 35 - Abbassamento del lato destro del labbro inferiore
    mouthPressLeft: float      # 36 - Compressione tra le labbra sul lato sinistro
    mouthPressRight: float     # 37 - Compressione tra le labbra sul lato destro
    mouthPucker: float         # 38 - Labbra strette e sporgenti a bacio
    mouthRight: float          # 39 - Spostamento laterale dell'intera bocca verso destra
    mouthRollLower: float      # 40 - Arrotolamento verso l'interno del labbro inferiore
    mouthRollUpper: float      # 41 - Arrotolamento verso l'interno del labbro superiore
    mouthShrugLower: float     # 42 - Spinta verso l'alto del labbro inferiore e del mento (dubbio)
    mouthShrugUpper: float     # 43 - Spinta verso l'alto del labbro superiore
    mouthSmileLeft: float      # 44 - Sollevamento dell'angolo sinistro della bocca (sorriso)
    mouthSmileRight: float     # 45 - Sollevamento dell'angolo destro della bocca (sorriso)
    mouthStretchLeft: float    # 46 - Stiramento orizzontale dell'angolo sinistro della bocca
    mouthStretchRight: float   # 47 - Stiramento orizzontale dell'angolo destro della bocca
    mouthUpperUpLeft: float    # 48 - Sollevamento del lato sinistro del labbro superiore
    mouthUpperUpRight: float   # 49 - Sollevamento del lato destro del labbro superiore
    noseSneerLeft: float       # 50 - Arricciamento del lato sinistro del naso (smorfia/disgusto)
    noseSneerRight: float      # 51 - Arricciamento del lato destro del naso (smorfia/disgusto)

@dataclass(slots=True, frozen=True)
class FrameGraph:
    landmarks: list[NormalizedLandmark]
    frame_height: int
    frame_width: int
    timestamp_ms: int

    delta_face_pitch: float
    delta_face_yaw: float
    delta_face_roll: float
    face_translation_x: float
    face_translation_y: float
    face_translation_z: float

    face_blendshapes: FaceBlendshapes
