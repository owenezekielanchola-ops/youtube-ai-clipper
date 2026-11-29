import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from schemas import (  # noqa: E402
    CaptionStyle,
    ClipItem,
    ProjectState,
    SfxAsset,
    SfxClipItem,
    SourceVideo,
    ToolCallSchema,
    TracksState,
    WorkspaceState,
)
from services.ai_orchestrator import (  # noqa: E402
    _build_smart_sfx_tool_calls,
    _enrich_sfx_tool_calls,
    _resolve_voiceover_tool_calls,
    build_grounded_edit_plan,
    parse_requested_aspect_ratio,
    parse_structured_prompt,
    parse_tts_intent,
)
from services.ffmpeg_render import _build_sfx_filter_complex, _collect_active_sfx  # noqa: E402
from services.qa_verifier import run_layer1_qa  # noqa: E402
from services.sfx_library import (  # noqa: E402
    clamp_sfx_duration,
    find_best_matching_sfx,
    is_tts_asset,
    list_sfx_assets,
    resolve_sfx_file_path,
)
from services.tts_service import CURATED_TTS_VOICES  # noqa: E402


def _make_project(ratio: str = "16:9", duration: float = 18.0) -> ProjectState:
    return ProjectState(
        projectId="proj_test_clip",
        projectName="Donut Shop Chaos",
        youtubeUrl="https://youtube.com/watch?v=test123",
        sourceVideo=SourceVideo(
            videoUrl="http://localhost:8000/media/downloads/sample.mp4",
            title="Donut Shop Chaos",
            thumbnail="",
            originalDuration=duration,
            width=1920,
            height=1080,
            fps=30.0,
        ),
        workspaceState=WorkspaceState(targetAspectRatio=ratio),  # type: ignore[arg-type]
        tracks=TracksState(
            clips=[
                ClipItem(
                    id="clip_1",
                    title="Donut Clip",
                    sourceStart=0.0,
                    sourceEnd=duration,
                    timelineStart=0.0,
                    duration=duration,
                    speed=1.0,
                )
            ]
        ),
        captionStyle=CaptionStyle(),
    )


class ClipForgeRegressionTests(unittest.TestCase):
    def test_structured_prompt_tts_none_and_intro_hook_caption_emit_zero_tts(self) -> None:
        prompt = (
            "ASPECT RATIO & FRAMING: Make a fast-paced 9:16 vertical short. "
            "If both webcam and gameplay are visible, use split-screen; otherwise crop cleanly.\n"
            "INTRO HOOK CAPTION: Add an opening intro hook caption teasing the donut prank.\n"
            "VOICEOVER / TTS HOOK: NONE — DO NOT generate or attach any voiceover or TTS.\n"
            "CAPTIONS: Bold yellow karaoke captions.\n"
            "SOUND EFFECTS: Medium-heavy SFX on beat transitions.\n"
        )
        sections = parse_structured_prompt(prompt)
        self.assertIn("voiceover_tts_hook", sections)
        self.assertIn("aspect_ratio_framing", sections)

        tts_intent = parse_tts_intent(prompt)
        self.assertFalse(tts_intent["enabled"])

        # Even if an LLM mistakenly emits generate_voiceover or a TTS clip, the gate strips it
        llm_calls = [
            ToolCallSchema(
                id="tc_vo",
                name="generate_voiceover",
                arguments={"text": "You won't believe GTA 6!", "start": 0.0},
            ),
            ToolCallSchema(
                id="tc_cap",
                name="add_caption",
                arguments={"start": 0.0, "end": 3.0, "text": "WAIT FOR THE DONUT PRANK", "kind": "intro_hook"},
            ),
            ToolCallSchema(
                id="tc_stale_tts",
                name="add_sfx_clip",
                arguments={
                    "start": 1.0,
                    "name": "Intro Hook TTS",
                    "url": "http://localhost:8000/media/sfx/tts_3da1d55b.mp3",
                    "duration": 3.53,
                },
            ),
        ]
        proj = _make_project(ratio="16:9")
        with tempfile.TemporaryDirectory() as tmp:
            resolved, gen_assets, _note = _resolve_voiceover_tool_calls(
                llm_calls, Path(tmp), proj, prompt
            )
        self.assertEqual(gen_assets, [])
        self.assertFalse(any(tc.name == "generate_voiceover" for tc in resolved))
        self.assertFalse(any(tc.name == "add_sfx_clip" for tc in resolved))
        self.assertTrue(any(tc.name == "add_caption" for tc in resolved))

        # Free-form caption-only prompt also produces zero TTS
        free_form = "Add an intro hook caption only, no voiceover, with bold captions."
        self.assertFalse(parse_tts_intent(free_form)["enabled"])
        plan, restrained = build_grounded_edit_plan(free_form, proj, llm_calls)
        self.assertFalse(plan.global_settings.intro_hook_tts)
        self.assertFalse(any(tc.name in {"generate_voiceover", "add_sfx_clip"} for tc in restrained))

    def test_explicit_voiceover_enabled_generates_clip_grounded_hook_at_zero_with_auto_voice(self) -> None:
        prompt = (
            "ASPECT RATIO & FRAMING: 9:16 vertical short.\n"
            "VOICEOVER / TTS HOOK: ENABLED — add a voiceover hook in the beginning, your choice of voice.\n"
        )
        tts_intent = parse_tts_intent(prompt)
        self.assertTrue(tts_intent["enabled"])
        self.assertTrue(tts_intent["auto_voice"])

        proj = _make_project(ratio="16:9")
        transcript = {
            "segments": [
                {"start": 0.2, "end": 3.0, "text": "He actually tried sneaking a dozen glazed donuts past security."}
            ]
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sfx_dir = root / "sfx"
            sfx_dir.mkdir(parents=True, exist_ok=True)
            with (
                mock.patch("services.tts_service.synthesize_tts_to_mp3_bytes", return_value=(b"ID3" + b"\x00" * 256, "kokoro", "am_michael")) as mock_synth,
                mock.patch("services.tts_service._probe_sfx_duration", return_value=2.1),
            ):
                resolved, gen_assets, _note = _resolve_voiceover_tool_calls(
                    [], sfx_dir, proj, prompt, transcript=transcript
                )

            self.assertEqual(len(gen_assets), 1)
            asset = gen_assets[0]
            self.assertIn("/media/tts/", asset.url)
            self.assertTrue((root / "tts" / asset.filename).is_file())
            # Must NOT pollute sfx/library.json or sfx directory
            self.assertFalse((sfx_dir / "library.json").exists())
            self.assertEqual(list(sfx_dir.glob("tts_*")), [])

            # Selected voice must be a real curated voice, not "auto"
            used_voice_arg = mock_synth.call_args.kwargs.get("voice")
            self.assertIn(used_voice_arg, {v["id"] for v in CURATED_TTS_VOICES})

            # Hook text must be grounded in the current clip's transcript (no GTA 6)
            spoken_text_arg = mock_synth.call_args.args[0]
            self.assertIn("donuts", spoken_text_arg.lower())
            self.assertNotIn("gta", spoken_text_arg.lower())

            vo_sfx = [tc for tc in resolved if tc.name == "add_sfx_clip"]
            self.assertEqual(len(vo_sfx), 1)
            self.assertEqual(float(vo_sfx[0].arguments["start"]), 0.0)
            duck_calls = [tc for tc in resolved if tc.name == "edit_video_audio"]
            self.assertEqual(len(duck_calls), 1)
            self.assertLess(float(duck_calls[0].arguments["volume"]), 0.5)

    def test_vertical_short_with_conditional_split_screen_sets_9_16_and_cover_crop_and_qa(self) -> None:
        prompt = (
            "ASPECT RATIO & FRAMING: Create a fast-paced 9:16 vertical short. "
            "If both webcam and gameplay are visible, use split-screen; otherwise crop cleanly on the subject.\n"
            "VOICEOVER / TTS HOOK: NONE\n"
        )
        self.assertEqual(parse_requested_aspect_ratio(prompt), "9:16")

        proj = _make_project(ratio="16:9")
        # Single-camera visual plan (no distinct webcam + gameplay subjects)
        single_cam_vision = {
            "subjects": [
                {"label": "main speaker", "box": {"x": 0.25, "y": 0.1, "w": 0.5, "h": 0.8}},
            ],
            "planned_steps": [],
            "detected_moments": [],
        }
        # Even if LLM omitted change_video_format and emitted overlapping split-screen
        raw_calls = [
            ToolCallSchema(
                id="tc_bad_split",
                name="set_split_screen",
                arguments={
                    "enabled": True,
                    "top_crop": {"x": 0.1, "y": 0.1, "w": 0.7, "h": 0.7},
                    "bottom_crop": {"x": 0.15, "y": 0.15, "w": 0.7, "h": 0.7},
                },
            )
        ]

        plan, restrained = build_grounded_edit_plan(
            prompt, proj, raw_calls, visual_plan=single_cam_vision
        )
        self.assertEqual(plan.global_settings.aspect_ratio, "9:16")
        self.assertEqual(plan.global_settings.layout_mode, "single_crop")
        self.assertIsNone(plan.split_screen)

        fmt_calls = [tc for tc in restrained if tc.name == "change_video_format"]
        self.assertEqual(len(fmt_calls), 1)
        self.assertEqual(fmt_calls[0].arguments["aspect_ratio"], "9:16")

        crop_calls = [tc for tc in restrained if tc.name == "set_video_crop"]
        self.assertEqual(len(crop_calls), 1)
        self.assertEqual(crop_calls[0].arguments["fit_mode"], "cover")

        # Layer 1 QA must pass on 1080x1920 and reject 1920x1080 for 9:16 target
        proj_9_16 = _make_project(ratio="9:16")
        with tempfile.TemporaryDirectory() as tmp:
            fake_mp4 = Path(tmp) / "out.mp4"
            fake_mp4.write_bytes(b"mp4")
            with mock.patch(
                "services.qa_verifier.probe_rendered_video",
                return_value={"width": 1080, "height": 1920, "duration": 18.0, "has_video": True, "has_audio": True, "audio_duration": 18.0},
            ):
                ok_pass, ok_issues, _ = run_layer1_qa(fake_mp4, proj_9_16)
            self.assertTrue(ok_pass, ok_issues)

            with mock.patch(
                "services.qa_verifier.probe_rendered_video",
                return_value={"width": 1920, "height": 1080, "duration": 18.0, "has_video": True, "has_audio": True, "audio_duration": 18.0},
            ):
                bad_pass, bad_issues, _ = run_layer1_qa(fake_mp4, proj_9_16)
            self.assertFalse(bad_pass)
            self.assertTrue(any(i.code == "dimension_mismatch" for i in bad_issues))

    def test_sfx_library_excludes_tts_and_caps_durations_with_fadeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sfx_dir = root / "sfx"
            tts_dir = root / "tts"
            sfx_dir.mkdir(parents=True, exist_ok=True)
            tts_dir.mkdir(parents=True, exist_ok=True)

            (sfx_dir / "whoosh_whip_snap.mp3").write_bytes(b"ID3" + b"\x00" * 64)
            (sfx_dir / "dramatic_fail_sting.mp3").write_bytes(b"ID3" + b"\x00" * 64)
            (sfx_dir / "tts_3da1d55b.mp3").write_bytes(b"ID3" + b"\x00" * 64)
            (tts_dir / "tts_abcd1234.mp3").write_bytes(b"ID3" + b"\x00" * 64)

            meta = {
                "whoosh_whip_snap.mp3": {
                    "id": "sfx_whoosh",
                    "name": "Whoosh Whip Snap",
                    "duration": 3.2,
                    "tags": ["whoosh", "transition"],
                    "description": "Fast whoosh transition",
                },
                "dramatic_fail_sting.mp3": {
                    "id": "sfx_fail",
                    "name": "Dramatic Fail Sting",
                    "duration": 4.57,
                    "tags": ["fail", "sting"],
                    "description": "Dramatic brass fail",
                },
                "tts_3da1d55b.mp3": {
                    "id": "sfx_52b503c3",
                    "name": "Intro Hook TTS",
                    "duration": 3.53,
                    "tags": ["voiceover", "tts", "excited"],
                    "description": "TTS.ai (kokoro/excited): You won't believe what happens next in GTA 6!",
                },
            }
            (sfx_dir / "library.json").write_text(json.dumps(meta), encoding="utf-8")

            listed = list_sfx_assets(sfx_dir)
            self.assertEqual({a.id for a in listed}, {"sfx_whoosh", "sfx_fail"})

            # Matching against "GTA 6 excited chaos" must NEVER pick a TTS asset
            tts_obj = SfxAsset(
                id="sfx_52b503c3",
                name="Intro Hook TTS",
                filename="tts_3da1d55b.mp3",
                url="http://localhost:8000/media/sfx/tts_3da1d55b.mp3",
                duration=3.53,
                tags=["voiceover", "tts", "excited"],
                description="TTS.ai (kokoro/excited): GTA 6 chaos",
            )
            self.assertTrue(is_tts_asset(tts_obj))
            chosen = find_best_matching_sfx(listed + [tts_obj], "GTA 6 excited chaos")
            self.assertIsNotNone(chosen)
            assert chosen is not None
            self.assertFalse(is_tts_asset(chosen))

            # Category duration caps
            self.assertLessEqual(clamp_sfx_duration(3.2, "Whoosh Whip Snap", ["whoosh"]), 1.2)
            self.assertLessEqual(clamp_sfx_duration(3.4, "Vine Boom", ["boom"]), 1.5)
            self.assertLessEqual(clamp_sfx_duration(4.57, "Dramatic Fail Sting", ["fail"]), 1.5)
            self.assertLessEqual(clamp_sfx_duration(4.0, "Crowd Laugh", ["laugh"]), 2.0)

            proj = _make_project(ratio="9:16")
            smart_calls = _build_smart_sfx_tool_calls(
                "Add medium-heavy SFX throughout the video", proj, listed + [tts_obj]
            )
            self.assertGreater(len(smart_calls), 0)
            for tc in smart_calls:
                self.assertFalse(is_tts_asset(tc.arguments["name"], url=tc.arguments["url"]))
                self.assertLessEqual(float(tc.arguments["duration"]), 1.5)
                self.assertLessEqual(float(tc.arguments["volume"]), 0.65)

            enriched = _enrich_sfx_tool_calls(
                [
                    ToolCallSchema(
                        id="tc_1",
                        name="add_sfx_clip",
                        arguments={"start": 2.0, "asset_id": "sfx_whoosh", "duration": 3.0},
                    )
                ],
                listed,
            )
            self.assertLessEqual(float(enriched[0].arguments["duration"]), 1.2)

            # FFmpeg active collection + filter_complex caps non-TTS SFX and adds afade=t=out,
            # while leaving TTS voiceover uncapped without premature fade-out
            sfx_items = [
                SfxClipItem(
                    id="s1",
                    assetId="sfx_whoosh",
                    name="Whoosh Whip Snap",
                    url="http://localhost:8000/media/sfx/whoosh_whip_snap.mp3",
                    start=1.0,
                    duration=3.0,
                    volume=0.5,
                ),
                SfxClipItem(
                    id="v1",
                    assetId="tts_1",
                    name="Intro Hook TTS",
                    url="http://localhost:8000/media/tts/tts_abcd1234.mp3",
                    start=0.0,
                    duration=2.6,
                    volume=0.95,
                ),
            ]
            resolved_tts_path = resolve_sfx_file_path(sfx_dir, "tts_1", sfx_items[1].url)
            self.assertIsNotNone(resolved_tts_path)

            active = _collect_active_sfx(sfx_items, sfx_dir, 0.0, 10.0)
            self.assertEqual(len(active), 2)
            self.assertLessEqual(active[0]["play_dur"], 1.2)
            self.assertAlmostEqual(active[1]["play_dur"], 2.6, places=2)

            _inputs, fc = _build_sfx_filter_complex("null", active, True, "", 10.0)
            self.assertIn("afade=t=out", fc)
            # Only the non-TTS stream ([1:a]) gets afade; TTS ([2:a]) does not
            self.assertIn("[1:a]atrim=start=0.000:duration=1.100,asetpts=PTS-STARTPTS,afade=t=out", fc)
            self.assertIn("[2:a]atrim=start=0.000:duration=2.600,asetpts=PTS-STARTPTS,aformat=", fc)


if __name__ == "__main__":
    unittest.main()
