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
    CaptionItem,
    CaptionStyle,
    ClipItem,
    ProjectState,
    SfxAsset,
    SourceVideo,
    ToolCallSchema,
    TracksState,
    WorkspaceState,
)
from services.ai_orchestrator import (  # noqa: E402
    _classify_prompt_intent_with_ai,
    _enforce_caption_and_timeline_tools,
    parse_tts_intent,
    process_ai_edit,
)
from services.ass_subtitles import generate_ass_subtitles  # noqa: E402
from services.sfx_library import (  # noqa: E402
    build_live_sfx_catalog,
    find_best_matching_sfx,
    list_sfx_assets,
    save_uploaded_sfx,
    update_sfx_metadata,
)
from services.visual_planner import (  # noqa: E402
    _sanitize_visual_plan,
    convert_visual_plan_to_tool_calls,
    is_visual_commentary_caption_request,
    should_use_visual_planner,
)


def _make_project(
    ratio: str = "9:16",
    style: CaptionStyle | None = None,
    captions: list[CaptionItem] | None = None,
) -> ProjectState:
    return ProjectState(
        projectId="proj_commentary_sfx",
        projectName="Commentary & SFX Test",
        youtubeUrl="https://youtube.com/watch?v=test",
        sourceVideo=SourceVideo(
            videoUrl="http://localhost:8000/media/downloads/proj_commentary_sfx.mp4",
            title="Action Clip",
            thumbnail="",
            originalDuration=30.0,
            width=1920,
            height=1080,
        ),
        workspaceState=WorkspaceState(
            targetAspectRatio=ratio,
            playheadPosition=1.0,
        ),
        tracks=TracksState(
            clips=[
                ClipItem(
                    id="clip_1",
                    title="Clip 1",
                    sourceStart=10.0,
                    sourceEnd=22.0,
                    timelineStart=0.0,
                    duration=12.0,
                )
            ],
            captions=captions
            if captions is not None
            else [
                CaptionItem(
                    id="cap_speech_1",
                    start=10.5,
                    end=14.0,
                    text="Wait watch this move right here",
                    kind="speech",
                    captionKind="subtitle",
                ),
                CaptionItem(
                    id="cap_speech_2",
                    start=15.0,
                    end=19.0,
                    text="Did you see that happen",
                    kind="speech",
                    captionKind="subtitle",
                ),
            ],
        ),
        captionStyle=style or CaptionStyle(position="bottom"),
    )


class VisualCommentaryCaptionTests(unittest.TestCase):
    def test_broad_commentary_intent_detection_and_routing(self) -> None:
        positive_prompts = (
            "add captions describing what he's doing",
            "add funny reaction text about his actions",
            "roast what he's doing on screen",
            "narrate the action with captions",
            "add visual commentary for this silent clip",
        )
        for p in positive_prompts:
            self.assertTrue(is_visual_commentary_caption_request(p), msg=f"Expected True for: {p}")
            self.assertTrue(should_use_visual_planner(p), msg=f"Expected Vision planner for: {p}")
            intent, _ = _classify_prompt_intent_with_ai(p)
            self.assertEqual(intent, "timeline_edit", msg=f"Expected timeline_edit for: {p}")

        self.assertFalse(parse_tts_intent("narrate the action with captions")["enabled"])
        self.assertFalse(is_visual_commentary_caption_request("make captions yellow"))
        self.assertFalse(is_visual_commentary_caption_request("remove all captions"))

    def test_commentary_keeps_speech_and_exports_non_overlapping_ass(self) -> None:
        project = _make_project(ratio="9:16", style=CaptionStyle(position="bottom"))
        vision_plan = {
            "scene_summary": "Guy drops tray and freezes in shock.",
            "subjects": [{"label": "person", "focus_x": 0.5, "focus_y": 0.45}],
            "detected_moments": [
                {
                    "start": 1.2,
                    "end": 3.4,
                    "moment_type": "action",
                    "description": "Drops metal tray loudly",
                    "target_subject": "person",
                }
            ],
            "planned_steps": [
                {
                    "action": "add_caption",
                    "reason": "Observed him dropping the tray in frame",
                    "params": {
                        "start": 1.2,
                        "end": 3.4,
                        "text": "Drops tray in panic",
                        "kind": "commentary",
                    },
                },
                {
                    "action": "add_caption",
                    "reason": "Observed frozen stare reaction",
                    "params": {
                        "start": 5.0,
                        "end": 7.2,
                        "text": "Freezes in pure regret",
                        "kind": "commentary",
                    },
                },
            ],
            "recommended_sfx_moods": [],
        }
        sanitized = _sanitize_visual_plan(vision_plan, 12.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            transcripts_dir = tmp / "transcripts"
            transcripts_dir.mkdir(parents=True, exist_ok=True)
            (transcripts_dir / f"{project.projectId}.json").write_text(
                json.dumps({"text": "", "segments": [], "words": []}),
                encoding="utf-8",
            )
            sfx_dir = tmp / "sfx"
            sfx_dir.mkdir(parents=True, exist_ok=True)

            with (
                mock.patch("services.ai_orchestrator.plan_visual_edits_with_gemini", return_value=(sanitized, "mock-vision")),
                mock.patch("services.ai_orchestrator.is_nvidia_configured", return_value=False),
                mock.patch.dict("os.environ", {"GROQ_API_KEY": "", "GEMINI_API_KEY": ""}, clear=False),
            ):
                res = process_ai_edit(
                    prompt="add captions describing what he's doing",
                    project_state=project,
                    transcripts_dir=transcripts_dir,
                    sfx_dir=sfx_dir,
                )

        commentary_calls = [
            tc
            for tc in res.tool_calls
            if tc.name == "add_caption" and tc.arguments.get("kind") == "commentary"
        ]
        self.assertEqual(len(commentary_calls), 2)
        self.assertFalse(any(tc.name == "delete_caption" for tc in res.tool_calls))
        # TL 1.2s..3.4s on clip starting at sourceStart=10.0s -> 11.2s..13.4s
        self.assertAlmostEqual(float(commentary_calls[0].arguments["start"]), 11.2, places=2)
        self.assertAlmostEqual(float(commentary_calls[0].arguments["end"]), 13.4, places=2)
        self.assertEqual(commentary_calls[0].arguments["text"], "Drops tray in panic")

        # Verify ASS export places commentary in non-overlapping top lane while speech stays bottom
        project_with_both = _make_project(
            ratio="9:16",
            style=CaptionStyle(position="bottom"),
            captions=[
                *project.tracks.captions,
                CaptionItem(
                    id="cap_comm_1",
                    start=float(commentary_calls[0].arguments["start"]),
                    end=float(commentary_calls[0].arguments["end"]),
                    text=str(commentary_calls[0].arguments["text"]),
                    isManuallyEdited=True,
                    captionKind="commentary",
                    kind="commentary",
                ),
            ],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ass_path = generate_ass_subtitles(project_with_both, Path(tmpdir) / "dual.ass")
            ass_text = ass_path.read_text(encoding="utf-8")
            self.assertIn("Style: Default,", ass_text)
            self.assertIn("Style: Commentary,", ass_text)
            self.assertIn("Dialogue: 0,0:00:00.50,0:00:04.00,Default,", ass_text)
            # 1080x1920 -> top safe zone posY ≈ 0.16 => y=307
            self.assertIn(r"Dialogue: 1,0:00:01.20,0:00:03.40,Commentary,,0,0,0,,{\an5\pos(540,307)}Drops tray in panic", ass_text)

            # Flip speech to top -> commentary moves automatically to bottom safe zone (posY ≈ 0.84 => y=1613)
            project_top_speech = _make_project(
                ratio="9:16",
                style=CaptionStyle(position="top"),
                captions=project_with_both.tracks.captions,
            )
            ass_top_path = generate_ass_subtitles(project_top_speech, Path(tmpdir) / "dual_flip.ass")
            ass_top_text = ass_top_path.read_text(encoding="utf-8")
            self.assertIn(r"Dialogue: 1,0:00:01.20,0:00:03.40,Commentary,,0,0,0,,{\an5\pos(540,1613)}Drops tray in panic", ass_top_text)

    def test_anti_hardcoding_zero_commentary_when_vision_unavailable(self) -> None:
        project = _make_project()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            transcripts_dir = tmp / "transcripts"
            transcripts_dir.mkdir(parents=True, exist_ok=True)
            (transcripts_dir / f"{project.projectId}.json").write_text(
                json.dumps({"text": "", "segments": [], "words": []}),
                encoding="utf-8",
            )
            sfx_dir = tmp / "sfx"
            sfx_dir.mkdir(parents=True, exist_ok=True)

            with (
                mock.patch("services.ai_orchestrator.plan_visual_edits_with_gemini", return_value=None),
                mock.patch("services.ai_orchestrator.is_nvidia_configured", return_value=False),
                mock.patch.dict("os.environ", {"GROQ_API_KEY": "", "GEMINI_API_KEY": ""}, clear=False),
            ):
                res = process_ai_edit(
                    prompt="add captions describing what he's doing",
                    project_state=project,
                    transcripts_dir=transcripts_dir,
                    sfx_dir=sfx_dir,
                )
        self.assertEqual(
            [tc for tc in res.tool_calls if tc.name == "add_caption"],
            [],
        )

        # Also check _enforce_caption_and_timeline_tools directly when visual_plan has empty steps
        enforced_calls, _ = _enforce_caption_and_timeline_tools(
            prompt="add funny reaction text about his actions",
            tool_calls=[],
            project_state=project,
            visual_plan={"scene_summary": "Empty room", "planned_steps": []},
        )
        self.assertEqual(
            [tc for tc in enforced_calls if tc.name == "add_caption"],
            [],
        )


class DynamicCustomSfxTests(unittest.TestCase):
    def test_upload_scan_and_live_catalog_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sfx_dir = Path(tmpdir)
            # TTS file must be excluded from live SFX library
            (sfx_dir / "tts_intro_1234.mp3").write_bytes(b"ID3fake_tts")

            with mock.patch("services.sfx_library._probe_sfx_duration", return_value=0.95):
                uploaded = save_uploaded_sfx(
                    sfx_dir=sfx_dir,
                    original_filename="metal_pipe_fall.mp3",
                    content=b"ID3fake_mp3_bytes",
                    enrich_with_llm=False,
                )
                poorly_named = save_uploaded_sfx(
                    sfx_dir=sfx_dir,
                    original_filename="sound1.mp3",
                    content=b"ID3fake_mp3_bytes_2",
                    enrich_with_llm=False,
                )

            self.assertEqual(uploaded.name, "Metal Pipe Fall")
            self.assertAlmostEqual(uploaded.duration, 0.95, places=2)
            self.assertIn("metal", uploaded.tags)
            self.assertTrue(uploaded.use_case)

            meta_json = json.loads((sfx_dir / "library.json").read_text(encoding="utf-8"))
            self.assertIn("metal_pipe_fall.mp3", meta_json)
            self.assertEqual(meta_json["metal_pipe_fall.mp3"]["duration_sec"], 0.95)
            self.assertTrue(meta_json["metal_pipe_fall.mp3"]["use_case"])
            self.assertNotIn("tts_intro_1234.mp3", meta_json)

            # Updating tags & use_case on poorly named sound1.mp3 makes it searchable
            updated = update_sfx_metadata(
                sfx_dir,
                poorly_named.id,
                tags=["record", "scratch", "awkward"],
                use_case="Vinyl record scratch when someone says something awkward.",
            )
            self.assertIsNotNone(updated)
            assert updated is not None
            self.assertIn("awkward", updated.tags)
            self.assertIn("Vinyl record scratch", updated.use_case)

            assets = list_sfx_assets(sfx_dir)
            self.assertEqual(len(assets), 2)
            catalog = build_live_sfx_catalog(assets)
            self.assertEqual(len(catalog), 2)
            pipe_entry = next(item for item in catalog if item["id"] == uploaded.id)
            self.assertIn("duration_sec", pipe_entry)
            self.assertIn("use_case", pipe_entry)

            matched = find_best_matching_sfx(assets, "loud metal pipe falling")
            self.assertIsNotNone(matched)
            assert matched is not None
            self.assertEqual(matched.id, uploaded.id)

            matched_scratch = find_best_matching_sfx(assets, "awkward vinyl scratch")
            self.assertIsNotNone(matched_scratch)
            assert matched_scratch is not None
            self.assertEqual(matched_scratch.id, poorly_named.id)

    def test_open_ended_prompt_receives_live_catalog_and_selects_new_sfx(self) -> None:
        project = _make_project()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sfx_dir = tmp / "sfx"
            sfx_dir.mkdir(parents=True, exist_ok=True)
            transcripts_dir = tmp / "transcripts"
            transcripts_dir.mkdir(parents=True, exist_ok=True)
            (transcripts_dir / f"{project.projectId}.json").write_text(
                json.dumps({"text": "", "segments": [], "words": []}),
                encoding="utf-8",
            )

            with mock.patch("services.sfx_library._probe_sfx_duration", return_value=2.4):
                pipe_asset = save_uploaded_sfx(
                    sfx_dir=sfx_dir,
                    original_filename="metal_pipe_fall.mp3",
                    content=b"ID3pipe_bytes",
                    tags=["metal", "pipe", "clang", "crash", "comedy"],
                    description="Loud metallic pipe clanging crash for clumsy drops or chaotic comedy.",
                    enrich_with_llm=False,
                )

            captured_sfx_ids: list[str] = []

            def _fake_visual_planner(**kwargs):
                passed_assets: list[SfxAsset] = kwargs.get("sfx_assets") or []
                captured_sfx_ids.extend(a.id for a in passed_assets)
                plan = _sanitize_visual_plan(
                    {
                        "scene_summary": "Creator drops a metal object onto the floor.",
                        "subjects": [{"label": "creator", "focus_x": 0.5, "focus_y": 0.5}],
                        "detected_moments": [
                            {
                                "start": 2.0,
                                "end": 4.0,
                                "moment_type": "action",
                                "description": "Clumsy metal drop onto floor",
                                "target_subject": "creator",
                            },
                            {
                                "start": 2.5,
                                "end": 3.5,
                                "moment_type": "action",
                                "description": "Too close beat (should be skipped by cooldown)",
                                "target_subject": "creator",
                            },
                        ],
                        "planned_steps": [
                            {
                                "action": "add_sfx_clip",
                                "reason": "Matches clumsy metal drop",
                                "params": {
                                    "start": 2.0,
                                    "asset_id": pipe_asset.id,
                                    "sfx_name": pipe_asset.name,
                                    "volume": 0.8,
                                },
                            },
                            {
                                "action": "add_sfx_clip",
                                "reason": "Violates 1.8s cooldown",
                                "params": {
                                    "start": 2.6,
                                    "asset_id": pipe_asset.id,
                                    "sfx_name": pipe_asset.name,
                                    "volume": 0.8,
                                },
                            },
                        ],
                    },
                    12.0,
                )
                return plan, "mock-vision"

            with (
                mock.patch("services.ai_orchestrator.plan_visual_edits_with_gemini", side_effect=_fake_visual_planner),
                mock.patch("services.ai_orchestrator.is_nvidia_configured", return_value=False),
                mock.patch.dict("os.environ", {"GROQ_API_KEY": "", "GEMINI_API_KEY": ""}, clear=False),
            ):
                res = process_ai_edit(
                    prompt="add SFX that fits the video",
                    project_state=project,
                    transcripts_dir=transcripts_dir,
                    sfx_dir=sfx_dir,
                )

            self.assertIn(pipe_asset.id, captured_sfx_ids)
            sfx_calls = [tc for tc in res.tool_calls if tc.name == "add_sfx_clip"]
            # Cooldown (>= 1.8s) keeps only 1 of the two triggers at 2.0s and 2.6s
            self.assertEqual(len(sfx_calls), 1)
            self.assertEqual(sfx_calls[0].arguments["asset_id"], pipe_asset.id)
            self.assertEqual(sfx_calls[0].arguments["sfx_name"], "Metal Pipe Fall")
            self.assertLessEqual(float(sfx_calls[0].arguments["duration"]), 1.5)


if __name__ == "__main__":
    unittest.main()
