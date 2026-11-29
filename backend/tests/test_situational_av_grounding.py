import glob
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import av
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from schemas import (  # noqa: E402
    CaptionStyle,
    ClipItem,
    EditPlan,
    ProjectState,
    SourceVideo,
    SplitScreenLayout,
    ToolCallSchema,
    TracksState,
    VideoCropRect,
    WorkspaceState,
)
from services.ai_orchestrator import (  # noqa: E402
    _enforce_crop_and_zoom_intent,
    _sanitize_director_brief,
    build_grounded_edit_plan,
    evaluate_situational_rules,
    parse_situational_rules,
)
from services.cv_grounding import (  # noqa: E402
    analyze_project_clip,
    build_candidate_event_peaks,
    detect_expression_delta_peaks,
    extract_clip_audio_energy_20hz,
)
from services.qa_verifier import (  # noqa: E402
    run_local_cv_precheck,
    select_qa_timestamps,
)
from services.visual_planner import (  # noqa: E402
    _VISUAL_PLAN_CACHE,
    _build_situational_av_proxy_video,
    _run_situational_av_pass1_and_pass2,
    plan_visual_edits_with_gemini,
)


def _make_synthetic_av_mp4(
    out_path: Path,
    duration_sec: float = 10.0,
    beep_windows: list = None,
    width: int = 320,
    height: int = 180,
    fps: int = 10,
    sample_rate: int = 16000,
) -> None:
    """Writes a valid synthetic MP4 with video frames and mono AAC audio containing crisp spikes."""
    beep_windows = beep_windows or [(5.5, 5.9)]
    with av.open(str(out_path), mode="w") as container:
        v_stream = container.add_stream("mpeg4", rate=fps)
        v_stream.width = width
        v_stream.height = height
        v_stream.pix_fmt = "yuv420p"

        a_stream = container.add_stream("aac", rate=sample_rate)
        a_stream.layout = "mono"

        total_frames = int(round(duration_sec * fps))
        for i in range(total_frames):
            img = np.full((height, width, 3), 50 + (i % 40), dtype=np.uint8)
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in v_stream.encode(vf):
                container.mux(pkt)
        for pkt in v_stream.encode():
            container.mux(pkt)

        total_samples = int(round(duration_sec * sample_rate))
        t_arr = np.arange(total_samples, dtype=np.float32) / float(sample_rate)
        pcm = np.zeros(total_samples, dtype=np.float32)
        for bs, be in beep_windows:
            mask = (t_arr >= bs) & (t_arr <= be)
            pcm[mask] = 0.90 * np.sin(2.0 * np.pi * 880.0 * t_arr[mask])

        chunk_size = 1024
        pts = 0
        for s0 in range(0, total_samples, chunk_size):
            seg = pcm[s0 : s0 + chunk_size]
            af = av.AudioFrame.from_ndarray(seg.reshape(1, -1), format="flt", layout="mono")
            af.sample_rate = sample_rate
            af.pts = pts
            pts += seg.size
            for pkt in a_stream.encode(af):
                container.mux(pkt)
        for pkt in a_stream.encode():
            container.mux(pkt)


def _make_project(
    project_id: str = "proj_sit_av",
    duration: float = 16.0,
    source_start: float = 0.0,
    speed: float = 1.0,
    ratio: str = "9:16",
    audio_peaks: list = None,
) -> ProjectState:
    src_end = source_start + duration
    tl_dur = duration / speed
    return ProjectState(
        projectId=project_id,
        projectName="Situational A/V Test",
        youtubeUrl="https://youtube.com/watch?v=sitavtest",
        sourceVideo=SourceVideo(
            videoUrl=f"http://localhost:8000/media/downloads/{project_id}.mp4",
            title="Situational Test",
            thumbnail="",
            originalDuration=src_end + 2.0,
            width=1920,
            height=1080,
            audioPeaks=audio_peaks or [],
        ),
        workspaceState=WorkspaceState(targetAspectRatio=ratio),
        tracks=TracksState(
            clips=[
                ClipItem(
                    id="clip_1",
                    title="Clip 1",
                    sourceStart=source_start,
                    sourceEnd=src_end,
                    timelineStart=0.0,
                    duration=round(tl_dur, 3),
                    speed=speed,
                )
            ]
        ),
        captionStyle=CaptionStyle(),
    )


class SituationalAVGroundTests(unittest.TestCase):
    def setUp(self) -> None:
        _VISUAL_PLAN_CACHE.clear()

    def test_av_proxy_preserves_audio_small_size_and_cleans_temp_on_success_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dl_dir = Path(tmp) / "downloads"
            dl_dir.mkdir(parents=True, exist_ok=True)
            proj_id = "proj_proxy_av"
            src_mp4 = dl_dir / f"{proj_id}.mp4"
            _make_synthetic_av_mp4(src_mp4, duration_sec=8.0, beep_windows=[(3.0, 3.5)])
            proj = _make_project(project_id=proj_id, duration=6.0, source_start=1.5, speed=1.0)

            with tempfile.TemporaryDirectory(prefix="clipforge_av_test_") as work_tmp:
                proxy_path, tl_dur, has_audio = _build_situational_av_proxy_video(
                    proj, src_mp4, Path(work_tmp)
                )
                self.assertIsNotNone(proxy_path)
                assert proxy_path is not None
                self.assertTrue(proxy_path.is_file())
                self.assertTrue(has_audio)
                self.assertAlmostEqual(tl_dur, 6.0, delta=0.1)
                self.assertLess(proxy_path.stat().st_size, 6 * 1024 * 1024)

                # Confirm proxy MP4 actually retains both video and audio streams
                with av.open(str(proxy_path)) as c:
                    stream_types = {s.type for s in c.streams}
                    self.assertIn("video", stream_types)
                    self.assertIn("audio", stream_types)

            # Verify _run_situational_av_pass1_and_pass2 cleans up clipforge_av_* on BOTH success and exception
            temp_root = tempfile.gettempdir()
            before_dirs = set(glob.glob(os.path.join(temp_root, "clipforge_av_*")))

            # 1) Success case
            pass1_payload = json.dumps(
                {
                    "scene_summary": "Creator reacts to a loud fail",
                    "situational_moments": [],
                    "subjects": [],
                    "planned_steps": [],
                }
            )
            with mock.patch("services.visual_planner.genai.Client") as mock_gc:
                mock_gc.return_value.models.generate_content.return_value = mock.Mock(text=pass1_payload)
                res = _run_situational_av_pass1_and_pass2(
                    prompt="If someone cries, crop onto their face",
                    project_state=proj,
                    transcript_tl_text="",
                    source_mp4=src_mp4,
                    downloads_dir=dl_dir,
                    sfx_assets=[],
                    director_brief=None,
                    cv_analysis={"available": True, "shot_cuts": [], "candidate_event_peaks": []},
                    gemini_key="fake-gem-key",
                    include_aspect_pad=False,
                )
            self.assertIsNotNone(res)
            after_success = set(glob.glob(os.path.join(temp_root, "clipforge_av_*")))
            self.assertEqual(after_success - before_dirs, set())

            # 2) Exception cases: Gemini API failure + unhandled exception inside proxy pipeline
            with mock.patch("services.visual_planner.genai.Client", side_effect=RuntimeError("boom")):
                res_err = _run_situational_av_pass1_and_pass2(
                    prompt="If something happens, crop",
                    project_state=proj,
                    transcript_tl_text="",
                    source_mp4=src_mp4,
                    downloads_dir=dl_dir,
                    sfx_assets=[],
                    director_brief=None,
                    cv_analysis={"available": True, "shot_cuts": [], "candidate_event_peaks": []},
                    gemini_key="fake-gem-key",
                    include_aspect_pad=False,
                )
            self.assertIsNone(res_err)
            after_exc1 = set(glob.glob(os.path.join(temp_root, "clipforge_av_*")))
            self.assertEqual(after_exc1 - before_dirs, set())

            with mock.patch("services.visual_planner.Path.read_bytes", side_effect=OSError("disk err")):
                with self.assertRaises(OSError):
                    _run_situational_av_pass1_and_pass2(
                        prompt="If something happens, crop",
                        project_state=proj,
                        transcript_tl_text="",
                        source_mp4=src_mp4,
                        downloads_dir=dl_dir,
                        sfx_assets=[],
                        director_brief=None,
                        cv_analysis={"available": True, "shot_cuts": [], "candidate_event_peaks": []},
                        gemini_key="fake-gem-key",
                        include_aspect_pad=False,
                    )
            after_exc2 = set(glob.glob(os.path.join(temp_root, "clipforge_av_*")))
            self.assertEqual(after_exc2 - before_dirs, set())

    def test_multi_moment_semantic_situational_grounding_and_qa_sampling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dl_dir = Path(tmp) / "downloads"
            dl_dir.mkdir(parents=True, exist_ok=True)
            proj_id = "proj_multi_sit"
            src_mp4 = dl_dir / f"{proj_id}.mp4"
            _make_synthetic_av_mp4(src_mp4, duration_sec=20.0, beep_windows=[(4.0, 4.5), (12.0, 12.5)])
            proj = _make_project(project_id=proj_id, duration=20.0, source_start=0.0, ratio="9:16")

            prompt = "Focus and crop onto the creator whenever something shocking happens"
            # Semantic evidence uses completely different words ("player gasps and falls") from "something shocking"
            pass1_resp = json.dumps(
                {
                    "scene_summary": "Gameplay with two shocking reaction moments",
                    "situational_moments": [
                        {
                            "start": 4.0,
                            "end": 6.4,
                            "peak_timestamp": 5.0,
                            "trigger_matched": "something shocking happens",
                            "target_description": "creator facecam",
                            "moment_type": "shocking",
                            "action": "timed_crop",
                            "evidence_summary": "player gasps and falls off ledge",
                            "confidence": 0.94,
                        },
                        {
                            "start": 12.0,
                            "end": 14.8,
                            "peak_timestamp": 13.1,
                            "trigger_matched": "something shocking happens",
                            "target_description": "creator facecam",
                            "moment_type": "reaction",
                            "action": "timed_crop",
                            "evidence_summary": "loud bang causes jaw drop",
                            "confidence": 0.91,
                        },
                    ],
                    "subjects": [],
                    "planned_steps": [],
                }
            )
            pass2_box1 = json.dumps({"box_2d": [40, 700, 340, 960]})
            pass2_box2 = json.dumps({"box_2d": [50, 690, 350, 950]})

            with (
                mock.patch.dict(os.environ, {"GEMINI_API_KEY": "fake-gem-key"}, clear=False),
                mock.patch("services.visual_planner.genai.Client") as mock_gc,
            ):
                mock_gc.return_value.models.generate_content.side_effect = [
                    mock.Mock(text=pass1_resp),
                    mock.Mock(text=pass2_box1),
                    mock.Mock(text=pass2_box2),
                ]
                planned = plan_visual_edits_with_gemini(
                    prompt=prompt,
                    project_state=proj,
                    transcript_tl_text="",
                    downloads_dir=dl_dir,
                    director_brief=_sanitize_director_brief(
                        {
                            "route": "timeline_edit",
                            "situational_triggers": [
                                {"trigger": "something shocking happens", "target": "creator", "action": "timed_crop"}
                            ],
                        },
                        prompt,
                    ),
                )

            self.assertIsNotNone(planned)
            assert planned is not None
            vis_plan, model_tag = planned
            self.assertIn("av-pass1+pass2", model_tag)

            # Build grounded edit plan directly (even if no tool_calls came from Groq yet, enforcer/builder handle it)
            enforced, _ = _enforce_crop_and_zoom_intent(
                prompt, [], proj, visual_plan=vis_plan
            )
            edit_plan, restrained = build_grounded_edit_plan(
                prompt=prompt,
                project_state=proj,
                tool_calls=enforced,
                visual_plan=vis_plan,
            )
            self.assertEqual(len(edit_plan.situational_rules), 1)
            self.assertTrue(edit_plan.situational_rules[0].applied)
            self.assertEqual(edit_plan.situational_rules[0].evidence_source, "vision")
            self.assertIn("gasps", edit_plan.situational_rules[0].evidence or "")
            self.assertEqual(len(edit_plan.timed_crops), 2)
            self.assertLess(edit_plan.timed_crops[0].end or 0.0, edit_plan.timed_crops[1].start or 0.0)
            self.assertTrue(any(tc.name == "set_timed_crops" for tc in restrained))

            # Verify works seamlessly with split-screen enabled too
            proj_split = proj.model_copy(deep=True)
            proj_split.workspaceState.splitScreen = SplitScreenLayout(
                enabled=True,
                mode="vertical_stack",
                topRatio=0.45,
                topCrop=VideoCropRect(x=0.70, y=0.04, w=0.26, h=0.30, fitMode="cover"),
                bottomCrop=VideoCropRect(x=0.0, y=0.20, w=0.65, h=0.80, fitMode="cover"),
            )
            proj_split.workspaceState.timedCrops = [
                VideoCropRect(x=0.70, y=0.04, w=0.26, h=0.30, start=2.0, end=4.0, fitMode="cover"),
                VideoCropRect(x=0.70, y=0.04, w=0.26, h=0.30, start=6.0, end=8.0, fitMode="cover"),
                VideoCropRect(x=0.70, y=0.04, w=0.26, h=0.30, start=10.0, end=12.0, fitMode="cover"),
                VideoCropRect(x=0.70, y=0.04, w=0.26, h=0.30, start=14.0, end=16.0, fitMode="cover"),
            ]
            qa_ts = select_qa_timestamps(proj_split, 20.0, max_frames=6)
            qa_labels = {lbl for _, lbl in qa_ts}
            self.assertIn("timed_crop", qa_labels)
            self.assertIn("timed_crop_2", qa_labels)
            self.assertIn("timed_crop_3", qa_labels)
            self.assertIn("timed_crop_4", qa_labels)

            cv_ok, _, _, _, _ = run_local_cv_precheck(proj_split, restrained, dl_dir)
            self.assertTrue(cv_ok)

    def test_conditional_situational_prompt_strictly_skips_when_gemini_finds_zero_moments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dl_dir = Path(tmp) / "downloads"
            dl_dir.mkdir(parents=True, exist_ok=True)
            proj_id = "proj_cond_skip"
            src_mp4 = dl_dir / f"{proj_id}.mp4"
            _make_synthetic_av_mp4(src_mp4, duration_sec=10.0, beep_windows=[])
            proj = _make_project(project_id=proj_id, duration=10.0, source_start=0.0, ratio="9:16")

            prompt = "If a dog barks loudly, crop onto the dog and add slow-mo"
            zero_moments_resp = json.dumps(
                {
                    "scene_summary": "Person sitting quietly at desk; no dog appears.",
                    "situational_moments": [],
                    "subjects": [{"label": "person at desk", "box_2d": [100, 300, 900, 700]}],
                    "planned_steps": [],
                }
            )
            with (
                mock.patch.dict(os.environ, {"GEMINI_API_KEY": "fake-gem-key"}, clear=False),
                mock.patch("services.visual_planner.genai.Client") as mock_gc,
            ):
                mock_gc.return_value.models.generate_content.return_value = mock.Mock(
                    text=zero_moments_resp
                )
                planned = plan_visual_edits_with_gemini(
                    prompt=prompt,
                    project_state=proj,
                    transcript_tl_text="",
                    downloads_dir=dl_dir,
                )

            self.assertIsNotNone(planned)
            assert planned is not None
            vis_plan, _ = planned

            # Even if upstream LLM hallucinated a crop/zoom/slow-mo, enforcer + builder strictly strip it
            hallucinated_calls = [
                ToolCallSchema(
                    id="tc_bad_crop",
                    name="set_video_crop",
                    arguments={"x": 0.1, "y": 0.1, "w": 0.4, "h": 0.4, "start": 0.0, "end": 3.0},
                ),
                ToolCallSchema(
                    id="tc_bad_zoom",
                    name="add_zoom_effect",
                    arguments={"start": 1.0, "end": 3.0, "kind": "zoom_in"},
                ),
                ToolCallSchema(
                    id="tc_bad_slow",
                    name="set_clip_speed",
                    arguments={"start_time": 2.0, "end_time": 3.5, "speed": 0.5},
                ),
            ]
            enforced, _ = _enforce_crop_and_zoom_intent(
                prompt, hallucinated_calls, proj, visual_plan=vis_plan
            )
            edit_plan, restrained = build_grounded_edit_plan(
                prompt=prompt,
                project_state=proj,
                tool_calls=enforced,
                visual_plan=vis_plan,
            )
            self.assertEqual(len(edit_plan.situational_rules), 1)
            self.assertFalse(edit_plan.situational_rules[0].applied)
            self.assertEqual(edit_plan.situational_rules[0].evidence_source, "none")
            self.assertEqual(edit_plan.timed_crops, [])
            self.assertFalse(
                any(
                    tc.name in {"set_video_crop", "set_timed_crops", "add_zoom_effect", "set_clip_speed"}
                    for tc in restrained
                )
            )

    def test_mediapipe_blendshape_delta_and_20hz_audio_alignment_with_source_start(self) -> None:
        # 1. MediaPipe blendshape delta extraction on reaction blendshapes
        frames = [(i * 0.5, np.zeros((180, 320, 3), dtype=np.uint8)) for i in range(6)]
        bs_sequence = [
            {"jawOpen": 0.02, "mouthSmileLeft": 0.05, "eyeWideLeft": 0.03, "browInnerUp": 0.04},
            {"jawOpen": 0.03, "mouthSmileLeft": 0.06, "eyeWideLeft": 0.04, "browInnerUp": 0.05},
            {"jawOpen": 0.78, "mouthSmileLeft": 0.04, "eyeWideLeft": 0.65, "browInnerUp": 0.55},  # spike at t=1.0s
            {"jawOpen": 0.72, "mouthSmileLeft": 0.05, "eyeWideLeft": 0.60, "browInnerUp": 0.50},
            {"jawOpen": 0.05, "mouthSmileLeft": 0.10, "eyeWideLeft": 0.05, "browInnerUp": 0.05},  # drop at t=2.0s
            {"jawOpen": 0.04, "mouthSmileLeft": 0.09, "eyeWideLeft": 0.04, "browInnerUp": 0.04},
        ]

        class _FakeLandmarker:
            def __init__(self):
                self.idx = 0

            def detect(self, _img):
                vec = bs_sequence[min(self.idx, len(bs_sequence) - 1)]
                self.idx += 1
                cats = [SimpleNamespace(category_name=k, score=v) for k, v in vec.items()]
                return SimpleNamespace(face_blendshapes=[cats])

        expr_peaks = detect_expression_delta_peaks(frames, landmarker=_FakeLandmarker())
        self.assertTrue(expr_peaks, "Expected expression delta peak")
        self.assertAlmostEqual(expr_peaks[0]["timestamp"], 1.0, delta=0.1)
        self.assertIn("jawOpen", expr_peaks[0]["top_blendshapes"])

        # 2. Synthetic AV clip with sourceStart=3.0, beep at source [5.5, 5.9] -> TL [2.5, 2.9]
        with tempfile.TemporaryDirectory() as tmp:
            dl_dir = Path(tmp) / "downloads"
            dl_dir.mkdir(parents=True, exist_ok=True)
            proj_id = "proj_offset_20hz"
            src_mp4 = dl_dir / f"{proj_id}.mp4"
            _make_synthetic_av_mp4(src_mp4, duration_sec=8.0, beep_windows=[(5.5, 5.9)])
            proj = _make_project(project_id=proj_id, duration=5.0, source_start=3.0, speed=1.0)

            audio_20 = extract_clip_audio_energy_20hz(src_mp4, proj.tracks.clips)
            self.assertTrue(audio_20["peak_times_tl"])
            self.assertTrue(audio_20["silence_to_spike_times_tl"])
            self.assertTrue(
                any(2.35 <= t <= 3.05 for t in audio_20["peak_times_tl"]),
                f"Expected TL peak near 2.5..2.9s, got {audio_20['peak_times_tl']}",
            )

            analysis = analyze_project_clip(
                proj, dl_dir, num_frames=12, include_audio=True, include_situational=True
            )
            self.assertTrue(analysis["available"])
            self.assertIn("candidate_event_peaks", analysis)
            self.assertTrue(analysis["candidate_event_peaks"])
            self.assertTrue(
                any(
                    2.1 <= pk["timestamp"] <= 3.2 and any("audio" in s for s in pk["signals"])
                    for pk in analysis["candidate_event_peaks"]
                ),
                f"Expected audio candidate peak near 2.5s, got {analysis['candidate_event_peaks']}",
            )

            # Verify evaluate_situational_rules aligns audio peaks strictly to TL seconds (not global 160-bucket)
            rules = parse_situational_rules("When someone screams loud, add a zoom")
            eval_rules = evaluate_situational_rules(rules, proj, cv_analysis=analysis)
            self.assertTrue(eval_rules[0].applied)
            self.assertEqual(eval_rules[0].evidence_source, "audio_peaks")
            self.assertTrue(2.3 <= (eval_rules[0].evidence_start or 0.0) <= 3.1)

            # Verify build_candidate_event_peaks merges multi-modal signals cleanly
            merged = build_candidate_event_peaks(
                audio_20hz=audio_20,
                expression_peaks=expr_peaks,
                shot_cuts=[2.6],
                total_dur=5.0,
            )
            self.assertTrue(any(len(p["signals"]) >= 2 for p in merged))


if __name__ == "__main__":
    unittest.main()
