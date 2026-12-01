#!/usr/bin/env python3
"""
run.py — 관측소 파이프라인 (카메라 → 검출 → 추적 → 판정 → 출력)

  # 스테레오 (카메라 2대)
  python3 run.py --mode stereo --hef drone.hef --calib stereo_calib.npz --lora --node-id 1 --lcd --video-link --buzzer-pin 18
  # 단안 (카메라 1대)
  python3 run.py --mode mono --hef drone.hef --source picam --lora --node-id 1 --lcd --buzzer-pin 18
  # PC 테스트 (Hailo 없이)
  python3 run.py --mode mono --backend ultralytics --weights best.pt --source 0 --show --lcd fake

  예전 명령(yolo_module/pi 에서 python3 detect_stereo.py ... / detect_pi.py ...)도 이 파일로 넘어와서 그대로 됨

구조
  메인 루프는 한 프레임씩 순서대로: stage.step() → Result → _output()
  출력 모듈은 각자 스레드를 갖고 있어서 여기서는 넣기만 하고 바로 리턴
    LoRa    : alert_gen → alert_tx PriorityQueue → lora-tx 스레드 (송신·ACK·재전송)
    LCD     : lcd_ui 최신값 저장 → lcd 스레드 (I2C 쓰기)
    영상    : video_link 최신값 저장 → video-enc 스레드 (JPEG·전송·경고 클립)
    부저·UDP: Alerter (부저 깜빡임은 gpiozero가 알아서)

  모드별 차이는 MonoStage / StereoStage 안에만 있음
  새 모드를 넣으려면 step() · draw() · close() 세 개만 맞추면 됨
"""
import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

#탐지 코드는 yolo_module/pi 에 있음
sys.path.append(str(Path(__file__).resolve().parents[1] / "yolo_module" / "pi"))
from alert_gen import make_alert_gen
from detect_pi import (Alerter, Camera, HailoDetector, ThreatJudge, TiledDetector, UltralyticsDetector,
                       check_buzzer_pin, drop_huge, draw as draw_mono)
from detect_stereo import (RangeJudge, StereoGeometry, centers_and_sizes, stereo_match,
                           draw as draw_stereo)
from lcd_ui import make_lcd
from video_link import make_video_link


#한 프레임 처리 결과 (stage → 출력)
@dataclass
class Result:
    frame: np.ndarray   #원본 프레임 (stereo는 왼쪽). 영상 송출·화면 표시에 씀
    level: int          #0 CLEAR / 1 DETECTED / 2 WARNING
    tracks: list        #표적 dict 목록 (lcd_ui · video_link · alert_gen 공용 형식)
    now: float          #판정 시각 (녹화본 재생이면 캡처 시각)
    skew: float = 0.0   #stereo: 좌우 캡처 시간차(ms)
    n_stereo: int = 0   #stereo: 시차로 거리 잡은 표적 수


def make_detector(args):
    if args.backend == "hailo":
        det = HailoDetector(args.hef, args.conf)
    else:
        det = UltralyticsDetector(args.weights, args.imgsz, args.conf)
    if args.tile:  #먼 드론용: 화면 전체 + 좌우 조각 따로 검출 (드론 1.8배 크게, 대신 3배 느림)
        det = TiledDetector(det)
    return det


def make_tracker(args) -> ByteTrackTracker:
    #작은 드론은 신뢰도가 낮게 나오는 경우가 많아서 기본값(0.7)보다 낮춤
    return ByteTrackTracker(frame_rate=args.fps, track_activation_threshold=0.35,
                            high_conf_det_threshold=0.4, lost_track_buffer=args.fps)


# ---------------------------------------------------------------- 단안 (카메라 1대)
class MonoStage:
    def __init__(self, args, lcd):
        self._args = args
        lcd.message("SP_DEWS mono", "model loading")
        self._det = make_detector(args)
        lcd.message("SP_DEWS mono", "camera start")
        self._cam = Camera(args.source, (args.width, args.height))
        self._tracker = make_tracker(args)
        self._judge = ThreatJudge(min_hits=args.min_hits, near_area=args.near_area)
        self._f = None      #초점거리(px). 첫 프레임 크기와 화각으로 계산

    def step(self) -> Optional[Result]:
        frame = self._cam.read()
        if frame is None:
            return None
        boxes, scores, classes = drop_huge(*self._det.detect(frame), frame.shape, self._args.max_box)
        if len(boxes):
            dets = sv.Detections(xyxy=boxes.astype(np.float32),
                                 confidence=scores.astype(np.float32),
                                 class_id=classes.astype(int))
        else:
            dets = sv.Detections.empty()
        dets = self._tracker.update(dets)

        now = time.time()
        level, tracks = self._judge.update(dets, frame.shape[:2], now)
        self._add_range(tracks, frame.shape[:2])
        return Result(frame, level, tracks, now)

    def _add_range(self, tracks: list, hw) -> None:
        """bbox 크기로 거리·방향 추정 (stereo에서 한쪽만 잡혔을 때와 같은 방식)
        alert_gen은 dist_m이 없는 표적을 안 보내서, 단안도 LoRa 경보가 나가려면 필요함"""
        H, W = hw
        if self._f is None:
            self._f = (W / 2) / np.tan(np.radians(self._args.hfov) / 2)
        for t in tracks:
            x1, y1, x2, y2 = t["box"]
            size = max(x2 - x1, y2 - y1, 1.0)
            t["dist_m"] = round(float(self._f * self._args.drone_size / size), 1)
            t["src"] = "mono"           #LoRa 패킷 stereo 비트 0, LCD·영상에 * 표시
            t["closing_mps"] = None     #단안은 접근속도를 안 잼 (bbox 커지는지만 봄 → approaching)
            t["tta_s"] = None
            t["az_deg"] = round(float(np.degrees(np.arctan2((x1 + x2) / 2 - W / 2, self._f))), 1)
            t["el_deg"] = round(float(np.degrees(np.arctan2(H / 2 - (y1 + y2) / 2, self._f))), 1)

    def draw(self, img, r: Result, fps: float) -> None:
        draw_mono(img, r.tracks, r.level, fps)

    def close(self) -> None:
        self._cam.close()
        self._det.close()


# ---------------------------------------------------------------- 스테레오 (카메라 2대)
class StereoStage:
    def __init__(self, args, lcd):
        self._args = args
        lcd.message("SP_DEWS stereo", "calib loading")
        self._geo = StereoGeometry(args.calib)
        lcd.message("SP_DEWS stereo", "camera start")
        if args.video:
            from stereo_cam import StereoVideo
            self._cam = StereoVideo(*args.video)
        else:
            from stereo_cam import StereoCamera
            self._cam = StereoCamera(self._geo.size, fps=args.fps, swap=args.swap)
        lcd.message("SP_DEWS stereo", "model loading")
        self._det = make_detector(args)
        self._tracker = make_tracker(args)
        self._judge = RangeJudge(min_hits=args.min_hits, warn_m=args.warn_m, watch_m=args.watch_m,
                                 approach_mps=args.approach_mps)
        self._dbg_t = 0.0   #--stereo-debug 마지막 출력 시각
        self._writers = []  #--record: 좌/우 원본 영상 저장
        if args.record:
            os.makedirs(args.record, exist_ok=True)
            four = cv2.VideoWriter_fourcc(*"mp4v")
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self._writers = [cv2.VideoWriter(f"{args.record}/{stamp}_{s}.mp4", four, args.fps, self._geo.size)
                             for s in ("left", "right")]

    def step(self) -> Optional[Result]:
        a, geo = self._args, self._geo
        l, r, skew, t_cap = self._cam.read()
        if l is None:
            return None
        for w, img in zip(self._writers, (l, r)):
            w.write(img)

        bl, sl, kl = drop_huge(*self._det.detect(l), l.shape, a.max_box)
        if len(bl) and skew <= a.max_skew:  #왼쪽에 뭔가 있고 좌우 동기가 맞을 때만 오른쪽도 검출
            br = self._detect_right(r)
        else:
            br = np.zeros((0, 4))

        #시차로 거리, 짝 못 찾으면 드론 크기로 단안 추정
        why = [] if a.stereo_debug else None
        dist, rect_c = stereo_match(geo, bl, br, a.y_tol, a.max_range, a.min_range, why)
        if why is not None and len(bl):
            self._print_debug(why, bl, br, skew)
        src = np.where(np.isfinite(dist), "stereo", "mono")
        if len(bl):
            _, size_px = centers_and_sizes(bl)
            mono = geo.f * a.drone_size / np.maximum(size_px, 1.0)
            dist = np.where(np.isfinite(dist), dist, mono)
            az, el = geo.angles(rect_c[:, 0], rect_c[:, 1])
            dets = sv.Detections(xyxy=bl.astype(np.float32), confidence=sl.astype(np.float32),
                                 class_id=kl.astype(int),
                                 data={"dist": dist, "src": src, "az": az, "el": el})
        else:
            dets = sv.Detections.empty()
        dets = self._tracker.update(dets)

        now = t_cap if a.video else time.time()
        level, tracks = self._judge.update(dets, now)
        n_stereo = int((src == "stereo").sum()) if len(bl) else 0
        return Result(l, level, tracks, now, skew, n_stereo)

    def _detect_right(self, r):
        """오른쪽은 왼쪽에 잡힌 것의 짝 찾기용이라 기준을 --right-conf로 낮춤
        (높이·시차·크기가 맞아야 짝이 되므로 오탐이 거리로 새어 나가지 않음)"""
        c0 = getattr(self._det, "conf", None)
        if c0 is not None:
            self._det.conf = min(c0, self._args.right_conf)
        try:
            br, _, _ = drop_huge(*self._det.detect(r), r.shape, self._args.max_box)
        finally:
            if c0 is not None:
                self._det.conf = c0
        return br

    def _print_debug(self, why: list, bl, br, skew: float) -> None:
        """--stereo-debug: 스테레오로 거리를 못 잡은 이유를 1초마다 출력"""
        if time.time() - self._dbg_t < 1.0:
            return
        self._dbg_t = time.time()
        if skew > self._args.max_skew:
            print(f"[stereo] skew {skew:.1f}ms > {self._args.max_skew:g}ms → 이번 프레임은 스테레오 건너뜀")
        elif not len(br):
            print(f"[stereo] 왼쪽 {len(bl)}개 검출, 오른쪽 카메라는 0개 → 짝 없음")
        for k, w in enumerate(why):
            print(f"[stereo] 왼쪽 {len(bl)}·오른쪽 {len(br)} | 박스{k}: {w}")

    def draw(self, img, r: Result, fps: float) -> None:
        draw_stereo(img, r.tracks, r.level, fps, r.skew, r.n_stereo)

    def close(self) -> None:
        for w in self._writers:
            w.release()
        self._cam.close()
        self._det.close()


# ---------------------------------------------------------------- 파이프라인
class Pipeline:
    def __init__(self, args):
        self._args = args
        self._lcd = make_lcd(args.lcd, blink=not args.lcd_no_blink)
        self._stage = StereoStage(args, self._lcd) if args.mode == "stereo" else MonoStage(args, self._lcd)
        self._alerter = Alerter(args.udp, args.buzzer_pin)
        self._vlink = make_video_link(args.video_link)
        if args.lora:
            self._lcd.message(f"SP_DEWS {args.mode}", "LoRa start")
        #--lora 없거나 E22를 못 열면 아무것도 안 하는 NullGen (탐지는 계속)
        self._gen = make_alert_gen(args.lora, args.node_id, warn_m=args.warn_m)
        self._fps = 0.0
        self._t_prev = time.time()
        self._runningFlag = True

    def run(self) -> None:
        try:
            while self._runningFlag:
                result = self._stage.step()
                if result is None:  #카메라가 끊겼거나 녹화본이 끝남
                    break
                self._output(result)
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def _output(self, r: Result) -> None:
        self._alerter.update(r.level, r.tracks, r.now)  #부저·UDP
        self._gen.update(r.tracks, r.now)               #LoRa 큐에 넣기만 함

        t = time.time()
        self._fps = 0.9 * self._fps + 0.1 / max(t - self._t_prev, 1e-6)
        self._t_prev = t
        self._lcd.update(r.level, r.tracks, self._fps)  #최신값 저장만 (쓰기는 lcd 스레드)
        self._vlink.push(r.frame, r.level, r.tracks)    #참조만 넘김 (JPEG·전송은 video-enc 스레드)

        if self._args.show:
            img = r.frame.copy()  #video_link가 원본을 쓰는 중이라 복사본에 그림
            self._stage.draw(img, r, self._fps)
            cv2.imshow("SP_DEWS", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                self._runningFlag = False

    def close(self) -> None:
        self._lcd.close()       #LCD에 stopped / ERR 남김
        self._vlink.close()     #녹화 중이던 경고 클립은 저장하고 끝냄
        self._alerter.close()
        self._gen.close()       #남은 표적 '없음' 보내고 최대 2초 큐 비운 뒤 E22 닫음
        self._stage.close()     #카메라·검출기·녹화 파일
        cv2.destroyAllWindows()


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="SP_DEWS 관측소 파이프라인")
    ap.add_argument("--mode", choices=["stereo", "mono"], default="stereo",
                    help="stereo = 카메라 2대(시차로 거리) / mono = 카메라 1대(bbox 크기로 거리 추정)")

    g = ap.add_argument_group("검출")
    g.add_argument("--backend", choices=["hailo", "ultralytics"], default="hailo")
    g.add_argument("--hef", default="drone.hef")
    g.add_argument("--weights", default="best.pt")
    g.add_argument("--imgsz", type=int, default=640)
    g.add_argument("--conf", type=float, default=0.35)
    g.add_argument("--max-box", type=float, default=0.5, help="화면 폭·높이의 이 비율보다 큰 박스는 오탐으로 버림")
    g.add_argument("--tile", action="store_true", help="먼 드론용: 화면을 조각내서 검출 (드론 1.8배 크게, 대신 느려짐)")
    g.add_argument("--fps", type=int, default=30, help="트래커에 알려줄 대략적 프레임레이트")
    g.add_argument("--min-hits", type=int, default=5, help="이만큼 프레임 추적돼야 표적 확정")
    g.add_argument("--drone-size", type=float, default=0.35, help="거리 추정용 드론 크기(m)")
    g.add_argument("--warn-m", type=float, default=20.0, help="이 거리 안이면 위험 (stereo 판정 + LoRa 등급)")

    g = ap.add_argument_group("mono 전용")
    g.add_argument("--source", default="picam", help="picam / 0(웹캠) / 영상 경로")
    g.add_argument("--width", type=int, default=1280)
    g.add_argument("--height", type=int, default=720)
    g.add_argument("--near-area", type=float, default=0.02, help="화면 대비 bbox 면적이 이 이상이면 WARNING")
    g.add_argument("--hfov", type=float, default=66.0,
                   help="카메라 가로 화각(도), 거리 추정용. Camera Module 3 = 66, Wide = 102")

    g = ap.add_argument_group("stereo 전용")
    g.add_argument("--calib", default="stereo_calib.npz")
    g.add_argument("--video", nargs=2, metavar=("LEFT", "RIGHT"), help="녹화본 테스트")
    g.add_argument("--swap", action="store_true", help="CAM0/CAM1 좌우 반대로 꽂았을 때")
    g.add_argument("--record", default=None, help="좌/우 원본 영상 저장 폴더")
    g.add_argument("--max-skew", type=float, default=10.0, help="좌우 시간차가 이 이상(ms)이면 스테레오 안 씀")
    g.add_argument("--y-tol", type=float, default=6.0, help="좌우 짝 찾을 때 허용 y 오차(px)")
    g.add_argument("--max-range", type=float, default=150.0)
    g.add_argument("--min-range", type=float, default=1.0,
                   help="이보다 가까우면 스테레오 안 씀(m). 실내에서 가까이 시험하면 0.3")
    g.add_argument("--right-conf", type=float, default=0.2,
                   help="오른쪽 카메라 검출 기준. 왼쪽에 잡힌 것의 짝 찾기용이라 --conf보다 낮게")
    g.add_argument("--stereo-debug", action="store_true", help="스테레오 실패 이유를 1초마다 출력")
    g.add_argument("--watch-m", type=float, default=40.0)
    g.add_argument("--approach-mps", type=float, default=2.0)

    g = ap.add_argument_group("출력")
    g.add_argument("--lora", nargs="?", const="/dev/serial0", default=None, metavar="PORT",
                   help="지휘소로 LoRa 경보 (E22 기본 /dev/serial0)")
    g.add_argument("--node-id", type=int, default=1, help="관측소 번호 0~255 (관측소마다 다르게)")
    g.add_argument("--udp", default=None, help="경고 JSON 보낼 곳 host:port")
    g.add_argument("--buzzer-pin", type=int, default=None, help="GPIO 번호 (예: 18, 17은 E22 AUX라 안 됨)")
    g.add_argument("--lcd", nargs="?", const="0x27", default=None, metavar="ADDR",
                   help="1602 I2C LCD 상태 화면 (주소 기본 0x27, fake = 터미널 미리보기)")
    g.add_argument("--lcd-no-blink", action="store_true", help="WARNING 때 LCD 백라이트 안 깜빡임")
    g.add_argument("--video-link", nargs="?", const=8090, type=int, default=None, metavar="PORT",
                   help="Wi-Fi 영상 송출 (지휘소 gui.py가 받음, 기본 포트 8090)")
    g.add_argument("--show", action="store_true", help="화면에 탐지 결과 표시 (q로 종료)")

    args = ap.parse_args(argv)
    check_buzzer_pin(ap, args.buzzer_pin, lcd=bool(args.lcd) and str(args.lcd).lower() != "fake",
                     lora=bool(args.lora))
    if not 0 <= args.node_id <= 255:
        ap.error("--node-id는 0~255 (패킷 1 B)")
    if args.mode == "stereo" and not os.path.exists(args.calib):
        ap.error(f"캘리브레이션 파일 없음: {args.calib} (yolo_module/pi/calibrate.py로 만들거나 --mode mono)")
    return args


def main(argv=None) -> None:
    Pipeline(parse_args(argv)).run()


if __name__ == "__main__":
    main()
