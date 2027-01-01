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
# file-name: face_engine.py
# ========================================================================

import logging
import math
import os
import time
from collections.abc import Callable
from typing import cast

import cv2 as cv
import mediapipe as mp
from cv2.typing import MatLike
from mediapipe.tasks import python as py
from mediapipe.tasks.python.vision import RunningMode
from mediapipe.tasks.python.vision.face_landmarker import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    FaceLandmarkerResult,
)

from .._utils import trimmed_mean
from ..actions import ActionsContext
from ..camera_config import CameraConfig
from ..frame_graph import FaceBlendshapes, FrameGraph
from ..modules_base import Module

log: logging.Logger = logging.getLogger(f"OGM.{__name__}")


class FaceLandmarksDetection:
    def __init__(
        self,
        modules: list[Module],
        model_path: str | None = None
    ) -> None:
        # Flag per indicare lo stato di esecuzione dell'API
        self._is_running: bool | None = None

        # Face landmarker configuration
        self._face_landmarker: FaceLandmarker | None = None

        self._modules: list[Module] = modules


        self.frame_graph: FrameGraph | None = None
        self.action_ctx: ActionsContext | None = None

        # Percorso file del model bundle
        if model_path is None:
            package_directory: str = os.path.dirname(os.path.dirname(__file__))
            self._model_path: str = os.path.join(
                package_directory, "models", "face_landmarker.task"
            )
        else:
            self._model_path = model_path

        # Salva il timestamp dell'ultimo timestamp in millisecondi
        self._last_timestamp_ms: int = 0

        self._is_calibrating: bool = False
        self._calib_start_time: int | None = None
        self.on_calibration: Callable[[dict[str, dict[str, float]]], None] | None = None

        # Variabili per la mediana di calibrazione di Pitch, Yaw e Roll
        self._pitch_calib_values: list[float] = []
        self._yaw_calib_values: list[float] = []
        self._roll_calib_values: list[float] = []

        self._pitch_baseline: float = 0.0
        self._yaw_baseline: float = 0.0
        self._roll_baseline: float = 0.0

        self._calib_counter: int = 0


    def _frame_formattation(self, rgb: MatLike) -> None:
        """
        Formats an RGB frame for MediaPipe processing and submits it asynchronously.

        Wraps `rgb` into an `mp.Image` container, ensures frame timestamps (`frame_timestamp_ms`) are
        monotonically increasing to prevent MediaPipe timestamp errors, and invokes `detect_async`.

        Args:
            rgb (MatLike): The frame image formatted in RGB color space.
        """

        ### Fase di preparazione dati

        # Creazione oggetto mp.Image, che formatta i dati dei pixel in un formato compatibile con i modelli di MediaPipe
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Calcolo del timestamp per ogni frame
        frame_timestamp_ms: int = time.monotonic_ns() // 1_000_000
        if frame_timestamp_ms <= self._last_timestamp_ms:
            frame_timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = frame_timestamp_ms

        ### Fase di esecuzione
        if self._face_landmarker is not None:
            self._face_landmarker.detect_async(
                mp_image,
                frame_timestamp_ms
            )

    def _mediapipe_callback(
        self,
        result: FaceLandmarkerResult,
        output_image: mp.Image,
        timestamp_ms: int,
    ) -> None:
        # Controllo se il contesto delle azioni è istanziato correttamente
        if self.action_ctx is None:
            log.error("The Actions Context isn't setted correctly in the face engine.\n")
            return

        # Controllo se la telecamera ha trovato almeno un volto
        if (
            not result.face_landmarks
            or not result.facial_transformation_matrixes
            or not result.face_blendshapes
        ):
            return

        # Ottenimento dati sulla dimensione dell'immagine
        height, width = output_image.height, output_image.width

        # Vengono salvati i dati in merito alla prima faccia trovata da MediaPipe (478 oggetti NormalizedLandmark)
        face_landmarks = result.face_landmarks[0]

        # Salvataggio della matrice 4x4 output del PnP interno di mediapipe
        facial_matrix = result.facial_transformation_matrixes[0]

        # pnp00 = float(facial_matrix[0, 0])
        # pnp01 = float(facial_matrix[0, 1])
        pnp02 = float(facial_matrix[0, 2])

        pnp10 = float(facial_matrix[1, 0])
        pnp11 = float(facial_matrix[1, 1])
        pnp12 = float(facial_matrix[1, 2])

        # pnp20 = float(facial_matrix[2, 0])
        # pnp21 = float(facial_matrix[2, 1])
        pnp22 = float(facial_matrix[2, 2])

        pnp03 = float(facial_matrix[0, 3])
        pnp13 = float(facial_matrix[1, 3])
        pnp23 = float(facial_matrix[2, 3])

        raw_pitch: float = math.degrees(math.atan2(-pnp12, math.hypot(pnp02, pnp22)))
        raw_yaw: float = math.degrees(math.atan2(pnp02, pnp22))
        raw_roll: float = math.degrees(math.atan2(pnp10, pnp11))

        # Salvataggio dei 52 valori blendshape facciali ottenuti da una rete neurale di mediapipe
        face_blendshapes: dict[str, float] = {}
        for blendshape in result.face_blendshapes[0]:
            face_blendshapes[blendshape.category_name] = blendshape.score

        self.frame_graph = FrameGraph(
            landmarks = face_landmarks,
            frame_height = height,
            frame_width = width,
            timestamp_ms = timestamp_ms,

            delta_face_pitch = raw_pitch - self._pitch_baseline,
            delta_face_yaw = raw_yaw - self._yaw_baseline,
            delta_face_roll = raw_roll - self._roll_baseline,
            face_translation_x = pnp03,
            face_translation_y = pnp13,
            face_translation_z = pnp23,

            # Doppio cast via `object` necessario in modalità strict (PEP 589): `dict[str, float]` e
            # `TypedDict` non si sovrappongono, quindi `cast(FaceBlendshapes, raw_bs)` darebbe errore.
            # A runtime `cast` è un no-op: serve solo a garantire lo schema all'LSP nei moduli a valle.
            face_blendshapes = cast(FaceBlendshapes, cast(object, face_blendshapes))
        )

        if self._is_calibrating:
            if self._calib_start_time is None:
                self._calib_start_time = timestamp_ms
                log.info(
                    "Inizio calibrazione: Guarda la telecamera con espressione neutra per 3 secondi.\n"
                )

            # Raccolta per la mediana troncata di calibrazione facciale
            self._pitch_calib_values.append(raw_pitch)
            self._yaw_calib_values.append(raw_yaw)
            self._roll_calib_values.append(raw_roll)
            self._calib_counter += 1

        for module in self._modules:
            if module.get_running_status() is False:
                continue
            module._frame_processing(self.frame_graph)    # pyright: ignore[reportPrivateUsage]

            if self._is_calibrating:
                # Raccolte per le mediane troncate di calibrazione di ogni modulo
                module._calibration(self.frame_graph)    # pyright: ignore[reportPrivateUsage]
            else:
                module._actions_timed_FSM(    # pyright: ignore[reportPrivateUsage]
                    frame_graph=self.frame_graph,
                    action_ctx=self.action_ctx
                )

        if self._is_calibrating and self._calib_start_time is not None:
            time_elapsed: int = timestamp_ms - self._calib_start_time

            # Al termine dei 3 secondi di calibrazione...
            if time_elapsed >= 3000 and self._calib_counter > 0:
                # Mediana troncata per i dati facciali universali
                self._pitch_baseline = trimmed_mean(values=self._pitch_calib_values)
                self._yaw_baseline = trimmed_mean(values=self._yaw_calib_values)
                self._roll_baseline = trimmed_mean(values=self._roll_calib_values)
                # Reset delle liste raccoglitrici di calibrazione
                self._pitch_calib_values = []
                self._yaw_calib_values = []
                self._roll_calib_values = []
                self._calib_counter = 0

                calibration_data: dict[str, dict[str, float]] = {
                    "face_engine": {
                        "pitch_baseline": self._pitch_baseline,
                        "yaw_baseline": self._yaw_baseline,
                        "roll_baseline": self._roll_baseline
                    }
                }
                for module in self._modules:
                    if module.get_running_status() is False:
                        continue
                    calibration_data[module.get_module_name()] = (
                        module._get_calibration_data()    # pyright: ignore[reportPrivateUsage]
                    )

                self._is_calibrating = False
                self._calib_start_time = None

                if self.on_calibration is not None:
                    self.on_calibration(calibration_data)


    def execution_loop(
        self,
        mode: str,
        # TODO: FARE CAM MULTI CANALE CON CONTROLLO IN OGM SE NONE
        camera_config: CameraConfig | None
    ) -> None:
        self._is_running = True
        self._is_calibrating = mode == "calibrate"

        # Impostazioni del modello di Landmarking facciale
        self._face_landmarker = FaceLandmarker.create_from_options(
            options=FaceLandmarkerOptions(
                base_options=py.BaseOptions(model_asset_path=self._model_path),
                running_mode=RunningMode.LIVE_STREAM,
                num_faces=1,
                result_callback=self._mediapipe_callback,
                output_facial_transformation_matrixes=True,
                output_face_blendshapes=True
            )
        )

        if camera_config is None:
            camera_config = CameraConfig()

        video: cv.VideoCapture = camera_config.set_camera()

        while self._is_running:
            status, frame = video.read()

            if not status:
                log.error("Frame not found.")
                break

            rgb_frame: MatLike = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

            self._frame_formattation(rgb=rgb_frame)

            if mode == "calibrate" and not self._is_calibrating:
                break

        self._is_running = False
        self._face_landmarker.close()
        video.release()

    def close(self) -> None:
        self._is_running = False
