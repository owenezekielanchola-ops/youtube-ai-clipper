import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowUpDown,
  AudioLines,
  Bot,
  Brain,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Crop,
  Layers,
  Link2,
  Loader2,
  Maximize2,
  Mic,
  MicOff,
  Minimize2,
  Palette,
  Play,
  RefreshCw,
  Send,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  Undo2,
  Upload,
  Volume2,
  VolumeX,
  Wand2,
  X,
} from 'lucide-react';
import {
  buildPostEditCampaignChecklist,
  getCampaignById,
} from '../config/campaigns';
import { API_BASE, DEFAULT_OVERLAY_STYLE, useEditorStore } from '../store/useEditorStore';
import type {
  CaptionPosition,
  CaptionPreset,
  OverlayPosition,
  SfxAsset,
} from '../types/editor';

const QUICK_PROMPTS = [
  'Add a TTS-ready intro hook caption & AI voiceover explaining what happens next',
  'Mute the video audio from 2s to 5s',
  'Find the funniest viral moment and make a 9:16 Short with karaoke captions',
  'Zoom to the creator when he gets a reaction',
  'What are they doing? List the funny parts',
  'Crop to the creator webcam',
  'Speed up this part to 1.5x',
  'Add a sound effect here',
];

export const RightAiAndStyles: React.FC = () => {
  const project = useEditorStore((s) => s.project);
  const aiMessages = useEditorStore((s) => s.aiMessages);
  const aiActionLog = useEditorStore((s) => s.aiActionLog);
  const isAiThinking = useEditorStore((s) => s.isAiThinking);
  const setIsAiThinking = useEditorStore((s) => s.setIsAiThinking);
  const appendAiMessage = useEditorStore((s) => s.appendAiMessage);
  const updateAiMessage = useEditorStore((s) => s.updateAiMessage);
  const applyAiToolCalls = useEditorStore((s) => s.applyAiToolCalls);
  const fetchSfxLibrary = useEditorStore((s) => s.fetchSfxLibrary);
  const change_caption_style = useEditorStore((s) => s.change_caption_style);
  const setStatusBanner = useEditorStore((s) => s.setStatusBanner);
  const modelStatus = useEditorStore((s) => s.modelStatus);
  const isRefreshingModels = useEditorStore((s) => s.isRefreshingModels);
  const pendingYoutubeUrl = useEditorStore((s) => s.pendingYoutubeUrl);
  const isIngesting = useEditorStore((s) => s.isIngesting);
  const ingestYoutubeUrl = useEditorStore((s) => s.ingestYoutubeUrl);
  const fetchModelStatus = useEditorStore((s) => s.fetchModelStatus);
  const forceRefreshModels = useEditorStore((s) => s.forceRefreshModels);
  const setActiveCampaign = useEditorStore((s) => s.setActiveCampaign);
  const setOverlayText = useEditorStore((s) => s.setOverlayText);
  const updateOverlayStyle = useEditorStore((s) => s.updateOverlayStyle);
  const selectedZoomId = useEditorStore((s) => s.selectedZoomId);
  const selectedDrawingId = useEditorStore((s) => s.selectedDrawingId);
  const selectedSfxId = useEditorStore((s) => s.selectedSfxId);
  const selectedAudioEditId = useEditorStore((s) => s.selectedAudioEditId);
  const update_zoom_effect = useEditorStore((s) => s.update_zoom_effect);
  const delete_zoom_effect = useEditorStore((s) => s.delete_zoom_effect);
  const update_drawing = useEditorStore((s) => s.update_drawing);
  const delete_drawing = useEditorStore((s) => s.delete_drawing);
  const update_sfx_clip = useEditorStore((s) => s.update_sfx_clip);
  const delete_sfx_clip = useEditorStore((s) => s.delete_sfx_clip);
  const update_audio_edit = useEditorStore((s) => s.update_audio_edit);
  const delete_audio_edit = useEditorStore((s) => s.delete_audio_edit);
  const split_audio_at = useEditorStore((s) => s.split_audio_at);
  const sfxLibrary = useEditorStore((s) => s.sfxLibrary);
  const isCropMode = useEditorStore((s) => s.isCropMode);
  const setIsCropMode = useEditorStore((s) => s.setIsCropMode);
  const editingSplitPanel = useEditorStore((s) => s.editingSplitPanel);
  const setEditingSplitPanel = useEditorStore((s) => s.setEditingSplitPanel);
  const set_video_crop = useEditorStore((s) => s.set_video_crop);
  const reset_video_crop = useEditorStore((s) => s.reset_video_crop);
  const set_split_screen = useEditorStore((s) => s.set_split_screen);
  const update_split_panel = useEditorStore((s) => s.update_split_panel);
  const swap_split_panels = useEditorStore((s) => s.swap_split_panels);
  const uploadSecondaryVideo = useEditorStore((s) => s.uploadSecondaryVideo);
  const remove_secondary_video = useEditorStore((s) => s.remove_secondary_video);
  const secondaryUploadRef = useRef<HTMLInputElement | null>(null);
  const [isUploadingSecondary, setIsUploadingSecondary] = useState(false);

  const splitScreen = project.workspaceState.splitScreen;
  const secondaryVideos = project.secondaryVideos ?? [];
  const isSplitEnabled = Boolean(splitScreen?.enabled);
  const resolvedTopPanel = splitScreen?.topPanel ?? {
    sourceId: 'primary',
    cropEnabled: Boolean(splitScreen?.topCrop),
    crop: splitScreen?.topCrop ?? { x: 0, y: 0, w: 1, h: 0.5, fitMode: 'cover' },
    volume: 1.0,
  };
  const resolvedBottomPanel = splitScreen?.bottomPanel ?? {
    sourceId: 'primary',
    cropEnabled: Boolean(splitScreen?.bottomCrop),
    crop: splitScreen?.bottomCrop ?? { x: 0, y: 0.5, w: 1, h: 0.5, fitMode: 'cover' },
    volume: 1.0,
  };

  const activeCampaign = getCampaignById(project.workspaceState.activeCampaignId);
  const overlayStyle = project.workspaceState.overlayStyle ?? DEFAULT_OVERLAY_STYLE;
  const activeCrop = project.workspaceState.crop ?? { x: 0, y: 0, w: 1, h: 1 };
  const hasActiveCrop = Boolean(
    project.workspaceState.crop &&
      (activeCrop.x > 0.005 ||
        activeCrop.y > 0.005 ||
        activeCrop.w < 0.99 ||
        activeCrop.h < 0.99),
  );
  const selectedZoom = (project.tracks.zooms ?? []).find((z) => z.id === selectedZoomId) ?? null;
  const selectedDrawing =
    (project.tracks.drawings ?? []).find((d) => d.id === selectedDrawingId) ?? null;
  const selectedSfx =
    (project.tracks.sfx ?? []).find((s) => s.id === selectedSfxId) ?? null;
  const selectedAudioEdit =
    (project.tracks.audioEdits ?? []).find((a) => a.id === selectedAudioEditId) ?? null;
  const selectedSfxAsset = selectedSfx
    ? sfxLibrary.find((a) => a.id === selectedSfx.assetId) ?? null
    : null;
  const sfxTrimStart = Math.max(0, selectedSfx?.trimStart ?? 0);
  const sfxSourceDur = selectedSfx
    ? Math.max(
        sfxTrimStart + selectedSfx.duration,
        selectedSfx.sourceDuration ?? 0,
        selectedSfxAsset?.duration ?? 0,
      )
    : 1.5;
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null);
  const [showModels, setShowModels] = useState(false);
  const [isRefOpen, setIsRefOpen] = useState(false);
  const [refUrl, setRefUrl] = useState('');
  const [refInstruction, setRefInstruction] = useState('');
  const [isCloningStyle, setIsCloningStyle] = useState(false);
  const [isPreviewingSfx, setIsPreviewingSfx] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);

  const [activeTab, setActiveTab] = useState<'ai' | 'styles'>('ai');
  const lastActionMsgId = [...aiMessages]
    .reverse()
    .find((m) => m.actions && m.actions.length > 0)?.id;

  const sfxPreviewAudioRef = useRef<HTMLAudioElement | null>(null);
  const sfxPreviewTimerRef = useRef<number | null>(null);
  const recordingStreamRef = useRef<MediaStream | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const submitAiPromptRef = useRef<(promptText: string) => Promise<void>>(async () => {});

  const clearSfxPreviewResources = () => {
    if (sfxPreviewTimerRef.current !== null) {
      window.clearTimeout(sfxPreviewTimerRef.current);
      sfxPreviewTimerRef.current = null;
    }
    if (sfxPreviewAudioRef.current) {
      sfxPreviewAudioRef.current.pause();
      sfxPreviewAudioRef.current = null;
    }
  };

  const stopPreviewSfx = () => {
    clearSfxPreviewResources();
    setIsPreviewingSfx(false);
  };

  useEffect(() => {
    stopPreviewSfx();
  }, [selectedSfxId]);

  useEffect(() => {
    if (activeTab !== 'styles') {
      stopPreviewSfx();
    }
  }, [activeTab]);

  useEffect(() => {
    void fetchModelStatus();
    const intervalId = window.setInterval(() => {
      void forceRefreshModels();
    }, 24 * 60 * 60 * 1000);
    return () => {
      window.clearInterval(intervalId);
      clearSfxPreviewResources();
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
        copyTimerRef.current = null;
      }
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
        mediaRecorderRef.current.onstop = null;
        mediaRecorderRef.current.stop();
      }
      recordingStreamRef.current?.getTracks().forEach((t) => t.stop());
      recordingStreamRef.current = null;
    };
  }, [fetchModelStatus, forceRefreshModels]);

  const togglePreviewTrimmedSfx = () => {
    if (!selectedSfx) return;
    if (isPreviewingSfx) {
      stopPreviewSfx();
      return;
    }
    stopPreviewSfx();
    const audio = new Audio(selectedSfx.url);
    audio.volume = Math.min(1, Math.max(0, selectedSfx.volume));
    sfxPreviewAudioRef.current = audio;
    setIsPreviewingSfx(true);
    audio.onended = () => {
      if (sfxPreviewAudioRef.current === audio) stopPreviewSfx();
    };
    audio.onerror = () => {
      if (sfxPreviewAudioRef.current === audio) stopPreviewSfx();
    };

    const startOffset = sfxTrimStart;
    const playDurMs = Math.max(150, Math.round(selectedSfx.duration * 1000));
    const startSlicePlayback = () => {
      if (sfxPreviewAudioRef.current !== audio) return;
      audio.currentTime = startOffset;
      audio
        .play()
        .then(() => {
          if (sfxPreviewAudioRef.current !== audio) return;
          sfxPreviewTimerRef.current = window.setTimeout(() => {
            if (sfxPreviewAudioRef.current === audio) stopPreviewSfx();
          }, playDurMs);
        })
        .catch(() => {
          if (sfxPreviewAudioRef.current === audio) stopPreviewSfx();
        });
    };

    if (startOffset > 0.02 && audio.readyState < 1) {
      audio.addEventListener('loadedmetadata', startSlicePlayback, { once: true });
    } else {
      startSlicePlayback();
    }
  };
  const [promptInput, setPromptInput] = useState('');
  const [isRecording, setIsRecording] = useState(false);
  const [isChatExpanded, setIsChatExpanded] = useState(false);
  const [deepThink, setDeepThink] = useState(false);
  const [showQuickPrompts, setShowQuickPrompts] = useState(true);
  const [copiedTextId, setCopiedTextId] = useState<string | null>(null);
  const [numDrafts, setNumDrafts] = useState<Record<string, string>>({});
  const [overlayTextDraft, setOverlayTextDraft] = useState<string | null>(null);

  const copyToClipboardSafe = (text: string, onSuccess: () => void) => {
    const done = () => {
      onSuccess();
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopiedTextId(null);
        setCopiedMsgId(null);
        copyTimerRef.current = null;
      }, 1800);
    };
    if (navigator.clipboard?.writeText) {
      navigator.clipboard
        .writeText(text)
        .then(done)
        .catch(() => setStatusBanner('Could not copy text to clipboard.'));
      return;
    }
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      document.body.removeChild(ta);
      if (ok) done();
      else setStatusBanner('Could not copy text to clipboard.');
    } catch {
      setStatusBanner('Clipboard access is unavailable.');
    }
  };

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const chatScrollRef = useRef<HTMLDivElement | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (activeTab !== 'ai') return;
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [aiMessages.length, isAiThinking, isCloningStyle, activeTab]);

  const submitAiPrompt = async (promptText: string) => {
    const trimmed = promptText.trim();
    if (!trimmed || isAiThinking || isCloningStyle || isIngesting) return;

    if (!project.sourceVideo.videoUrl && pendingYoutubeUrl.trim()) {
      setPromptInput('');
      setShowQuickPrompts(false);
      await ingestYoutubeUrl(pendingYoutubeUrl.trim(), trimmed);
      return;
    }

    const liveState = useEditorStore.getState();
    const reqProjectId = liveState.project.projectId;
    const active = getCampaignById(liveState.project.workspaceState.activeCampaignId);

    appendAiMessage({
      id: `u_${Date.now()}`,
      role: 'user',
      content: trimmed,
      campaignLabel: active?.label,
    });
    setPromptInput('');
    setShowQuickPrompts(false);
    setIsAiThinking(true);

    try {
      const history = liveState.aiMessages.slice(-6).map((m) => ({
        role: m.role,
        content: m.content,
      }));
      const resp = await fetch(`${API_BASE}/api/ai-edit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: trimmed,
          project_state: liveState.project,
          history,
          campaign_id: active?.id,
          campaign_rules: active?.editingRules ?? [],
          deep_think: deepThink,
        }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || 'AI edit failed');
      }
      const data = await resp.json();
      if (useEditorStore.getState().project.projectId !== reqProjectId) return;

      const generatedAssets = Array.isArray(data.generated_assets)
        ? (data.generated_assets as SfxAsset[])
        : [];
      if (generatedAssets.length > 0) {
        void fetchSfxLibrary();
      }
      const proposedCalls = Array.isArray(data.tool_calls) ? data.tool_calls : [];
      if (data.requires_confirmation && proposedCalls.length > 0) {
        appendAiMessage({
          id: `a_plan_${Date.now()}`,
          role: 'assistant',
          content: data.message,
          routeUsed: data.route_used,
          generatedAssets,
          pendingProposal: {
            projectId: reqProjectId,
            toolCalls: proposedCalls,
            autoCaptions: data.auto_captions || null,
            generatedAssets,
            status: 'pending',
          },
          qaReport: data.qa_report || null,
        });
        return;
      }
      const executed = applyAiToolCalls(
        proposedCalls,
        data.auto_captions || null,
      );
      const liveCampaign = getCampaignById(
        useEditorStore.getState().project.workspaceState.activeCampaignId,
      );
      const postChecklist = liveCampaign
        ? buildPostEditCampaignChecklist(
            liveCampaign,
            useEditorStore.getState().project.projectName,
          )
        : null;
      appendAiMessage({
        id: `a_${Date.now()}`,
        role: 'assistant',
        content: postChecklist
          ? `${data.message}\n\n${postChecklist.checklistText}`
          : data.message,
        routeUsed: data.route_used,
        actions: executed,
        generatedAssets,
        campaignLabel: liveCampaign?.label,
        copyableCaption: postChecklist?.copyableCaption,
        qaReport: data.qa_report || null,
      });
    } catch (err) {
      if (useEditorStore.getState().project.projectId !== reqProjectId) return;
      appendAiMessage({
        id: `err_${Date.now()}`,
        role: 'assistant',
        content: `AI error: ${err instanceof Error ? err.message : String(err)}`,
      });
    } finally {
      setIsAiThinking(false);
    }
  };
  submitAiPromptRef.current = submitAiPrompt;

  const acceptPendingProposal = (msgId: string) => {
    const curState = useEditorStore.getState();
    const target = curState.aiMessages.find((m) => m.id === msgId);
    const proposal = target?.pendingProposal;
    if (!target || !proposal || proposal.status !== 'pending') return;
    if (proposal.projectId && proposal.projectId !== curState.project.projectId) {
      setStatusBanner('This edit plan was generated for a previous project.');
      updateAiMessage(msgId, {
        pendingProposal: { ...proposal, status: 'dismissed' },
      });
      return;
    }

    const executed = applyAiToolCalls(
      proposal.toolCalls || [],
      proposal.autoCaptions || null,
    );
    if ((proposal.generatedAssets?.length ?? 0) > 0) {
      void fetchSfxLibrary();
    }
    const liveCampaign = getCampaignById(
      useEditorStore.getState().project.workspaceState.activeCampaignId,
    );
    const postChecklist = liveCampaign
      ? buildPostEditCampaignChecklist(
          liveCampaign,
          useEditorStore.getState().project.projectName,
        )
      : null;

    updateAiMessage(msgId, {
      pendingProposal: { ...proposal, status: 'accepted' },
      actions: executed,
      content: postChecklist
        ? `${target.content}\n\n${postChecklist.checklistText}`
        : target.content,
      campaignLabel: liveCampaign?.label,
      copyableCaption: postChecklist?.copyableCaption,
    });
  };

  const dismissPendingProposal = (msgId: string) => {
    const target = useEditorStore
      .getState()
      .aiMessages.find((m) => m.id === msgId);
    const proposal = target?.pendingProposal;
    if (!proposal || proposal.status !== 'pending') return;
    updateAiMessage(msgId, {
      pendingProposal: { ...proposal, status: 'dismissed' },
    });
  };

  const submitReferenceStyle = async () => {
    const cleanRef = refUrl.trim();
    if (!cleanRef || isCloningStyle || isAiThinking || isIngesting) return;
    const liveState = useEditorStore.getState();
    if (!liveState.project.sourceVideo.videoUrl) {
      setStatusBanner('Load or clip your source video first before cloning a reference style.');
      return;
    }
    const reqProjectId = liveState.project.projectId;

    appendAiMessage({
      id: `u_ref_${Date.now()}`,
      role: 'user',
      content: `Edit like this YouTube reference: ${cleanRef}${
        refInstruction.trim() ? ` (${refInstruction.trim()})` : ''
      }`,
    });
    setIsCloningStyle(true);

    try {
      const resp = await fetch(`${API_BASE}/api/reference-style`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          reference_url: cleanRef,
          project_state: liveState.project,
          custom_instruction: refInstruction.trim() || undefined,
          deep_think: deepThink,
        }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || 'Reference style analysis failed');
      }
      const data = await resp.json();
      if (useEditorStore.getState().project.projectId !== reqProjectId) return;

      const generatedAssets = Array.isArray(data.generated_assets)
        ? (data.generated_assets as SfxAsset[])
        : [];
      if (generatedAssets.length > 0) {
        void fetchSfxLibrary();
      }
      const proposedCalls = Array.isArray(data.tool_calls) ? data.tool_calls : [];
      appendAiMessage({
        id: `a_ref_${Date.now()}`,
        role: 'assistant',
        content: data.message,
        routeUsed: data.route_used,
        generatedAssets,
        ...(proposedCalls.length > 0
          ? {
              pendingProposal: {
                projectId: reqProjectId,
                toolCalls: proposedCalls,
                autoCaptions: data.auto_captions || null,
                generatedAssets,
                status: 'pending' as const,
              },
            }
          : {}),
      });
      setRefInstruction('');
    } catch (err) {
      if (useEditorStore.getState().project.projectId !== reqProjectId) return;
      appendAiMessage({
        id: `err_ref_${Date.now()}`,
        role: 'assistant',
        content: `Edit Like This error: ${err instanceof Error ? err.message : String(err)}`,
      });
    } finally {
      setIsCloningStyle(false);
    }
  };

  const toggleVoiceRecording = async () => {
    if (isRecording) {
      mediaRecorderRef.current?.stop();
      setIsRecording(false);
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      recordingStreamRef.current = stream;
      const preferredMime =
        typeof MediaRecorder.isTypeSupported === 'function'
          ? MediaRecorder.isTypeSupported('audio/webm')
            ? 'audio/webm'
            : MediaRecorder.isTypeSupported('audio/mp4')
              ? 'audio/mp4'
              : ''
          : '';
      const recorder = preferredMime
        ? new MediaRecorder(stream, { mimeType: preferredMime })
        : new MediaRecorder(stream);
      audioChunksRef.current = [];

      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) audioChunksRef.current.push(ev.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        if (recordingStreamRef.current === stream) {
          recordingStreamRef.current = null;
        }
        const blobType = recorder.mimeType || preferredMime || 'audio/webm';
        const blob = new Blob(audioChunksRef.current, { type: blobType });
        if (blob.size === 0) return;
        const ext = blobType.includes('mp4') ? 'm4a' : blobType.includes('ogg') ? 'ogg' : 'webm';
        const formData = new FormData();
        formData.append('file', blob, `voice.${ext}`);
        setIsTranscribing(true);
        try {
          const resp = await fetch(`${API_BASE}/api/voice-transcribe`, {
            method: 'POST',
            body: formData,
          });
          if (resp.ok) {
            const data = await resp.json();
            if (data.text) {
              await submitAiPromptRef.current(data.text);
            }
          } else {
            const err = await resp.json().catch(() => ({ detail: 'Voice error' }));
            setStatusBanner(err.detail || 'Voice transcription failed');
          }
        } catch (err) {
          setStatusBanner(
            `Voice error: ${err instanceof Error ? err.message : String(err)}`,
          );
        } finally {
          setIsTranscribing(false);
        }
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setIsRecording(true);
    } catch {
      setStatusBanner('Microphone access denied or unavailable.');
    }
  };

  const style = project.captionStyle;
  const presets: Array<{ id: CaptionPreset; label: string; desc: string }> = [
    { id: 'karaoke', label: 'Karaoke', desc: 'Word-by-word highlight' },
    { id: 'bold_social', label: 'Bold Social', desc: 'Uppercase + thick outline' },
    { id: 'yellow_highlight', label: 'Yellow Highlight', desc: 'Keyword color pop' },
    { id: 'minimal', label: 'Minimal', desc: 'Clean dark subtitle box' },
  ];

  const positions: CaptionPosition[] = ['top', 'middle', 'bottom'];

  return (
    <aside
      className={`${
        isChatExpanded ? 'w-[520px] max-w-[45vw]' : 'w-[360px] xl:w-[400px]'
      } border-l border-[#272f40] bg-[#151922] flex flex-col min-h-0 shrink-0 transition-[width] duration-150`}
    >
      {/* Segmented Header Tabs + Panel Width Toggle */}
      <div className="p-2 border-b border-[#272f40] flex items-center gap-1.5 shrink-0">
        <div className="flex-1 grid grid-cols-2 gap-1 bg-[#0f1218] p-1 rounded-xl border border-[#272f40]">
          <button
            type="button"
            onClick={() => setActiveTab('ai')}
            className={`py-1.5 px-2 rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 transition cursor-pointer ${
              activeTab === 'ai'
                ? 'bg-[#1c212d] text-amber-300 shadow-sm border border-[#272f40]'
                : 'text-slate-400 hover:text-slate-200 border border-transparent'
            }`}
          >
            <Bot className="w-3.5 h-3.5" />
            AI Editor
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('styles')}
            className={`py-1.5 px-2 rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 transition cursor-pointer ${
              activeTab === 'styles'
                ? 'bg-[#1c212d] text-amber-300 shadow-sm border border-[#272f40]'
                : 'text-slate-400 hover:text-slate-200 border border-transparent'
            }`}
          >
            <Palette className="w-3.5 h-3.5" />
            <span>Styles &amp; Tools</span>
            {(selectedZoom ||
              selectedDrawing ||
              selectedSfx ||
              selectedAudioEdit ||
              hasActiveCrop) && (
              <span
                className="w-1.5 h-1.5 rounded-full bg-amber-400 shrink-0"
                title="Active selection or crop settings available"
              />
            )}
          </button>
        </div>
        <button
          type="button"
          onClick={() => setIsChatExpanded((prev) => !prev)}
          title={isChatExpanded ? 'Standard AI panel width' : 'Widen AI panel for easier reading'}
          aria-label={isChatExpanded ? 'Shrink AI panel' : 'Widen AI panel'}
          className="p-2 rounded-xl bg-[#0f1218] hover:bg-[#1c212d] border border-[#272f40] text-slate-300 hover:text-amber-300 transition shrink-0 cursor-pointer"
        >
          {isChatExpanded ? (
            <Minimize2 className="w-3.5 h-3.5" />
          ) : (
            <Maximize2 className="w-3.5 h-3.5" />
          )}
        </button>
      </div>

      {activeTab === 'ai' ? (
        <div className="flex-1 flex flex-col min-h-0">
          {/* Unified Compact Toolbar: AI Status + Edit Like This Reference + Refresh */}
          <div className="px-3 py-1.5 border-b border-[#272f40] bg-[#12161f] shrink-0">
            <div className="flex items-center justify-between gap-1.5">
              <button
                type="button"
                onClick={() => {
                  setShowModels((prev) => !prev);
                  setIsRefOpen(false);
                }}
                className="flex items-center gap-1.5 min-w-0 text-left group cursor-pointer"
                title="Click to inspect live Groq, Gemini & NVIDIA NIM model configuration"
              >
                <span
                  className={`w-2 h-2 rounded-full shrink-0 ${
                    modelStatus?.groqConfigured ||
                    modelStatus?.geminiConfigured ||
                    modelStatus?.nvidiaConfigured
                      ? 'bg-emerald-400'
                      : 'bg-amber-400'
                  }`}
                />
                <span className="text-[11px] font-medium text-slate-200 group-hover:text-white truncate">
                  {(() => {
                    const active: string[] = [];
                    if (modelStatus?.groqConfigured) active.push('Groq');
                    if (modelStatus?.geminiConfigured) active.push('Gemini');
                    if (modelStatus?.nvidiaConfigured) active.push('NVIDIA');
                    return active.length > 0
                      ? `AI Ready · ${active.join(' + ')}`
                      : 'AI Models · Check Keys';
                  })()}
                </span>
                {showModels ? (
                  <ChevronUp className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                ) : (
                  <ChevronDown className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                )}
              </button>

              <div className="flex items-center gap-1 shrink-0">
                <button
                  type="button"
                  onClick={() => {
                    setIsRefOpen((prev) => !prev);
                    setShowModels(false);
                  }}
                  title="Clone zooms, pacing & style from a reference YouTube video"
                  className={`flex items-center gap-1 px-2 py-1 rounded-lg border text-[11px] font-medium transition cursor-pointer ${
                    isRefOpen
                      ? 'bg-sky-500/15 border-sky-400/50 text-sky-200'
                      : 'bg-[#1c212d] hover:bg-[#242b3b] border-[#272f40] text-sky-300'
                  }`}
                >
                  <Link2 className="w-3 h-3 shrink-0" />
                  <span>Edit Like This</span>
                </button>
                <button
                  type="button"
                  onClick={() => void forceRefreshModels()}
                  disabled={isRefreshingModels}
                  title="Reload .env API keys, scan live Groq/Gemini models, and reset stuck AI state"
                  aria-label="Refresh AI models"
                  className="p-1.5 rounded-lg bg-[#1c212d] hover:bg-[#242b3b] disabled:opacity-50 border border-[#272f40] text-slate-300 transition shrink-0 cursor-pointer"
                >
                  <RefreshCw className={`w-3 h-3 ${isRefreshingModels ? 'animate-spin' : ''}`} />
                </button>
              </div>
            </div>

            {showModels && (
              <div className="mt-2 p-2.5 rounded-xl bg-[#1c212d] border border-[#272f40] space-y-1.5 text-[11px] max-h-60 overflow-y-auto">
                <div
                  className="text-slate-300 truncate"
                  title={modelStatus?.backupToolModels.join(' -> ')}
                >
                  <span className="text-slate-400">Tools:</span>{' '}
                  <span className="text-emerald-300 font-mono">
                    {modelStatus?.primaryToolModel ?? 'openai/gpt-oss-120b'}
                  </span>
                  {modelStatus && modelStatus.backupToolModels.length > 0 && (
                    <span className="text-slate-500">
                      {' '}
                      (+{modelStatus.backupToolModels.length} backup
                      {modelStatus.backupToolModels.length > 1 ? 's' : ''})
                    </span>
                  )}
                </div>
                <div
                  className="text-slate-300 truncate"
                  title={modelStatus?.backupRouterModels.join(' -> ')}
                >
                  <span className="text-slate-400">Router:</span>{' '}
                  <span className="text-sky-300 font-mono">
                    {modelStatus?.primaryRouterModel ?? 'openai/gpt-oss-20b'}
                  </span>
                  {modelStatus && modelStatus.backupRouterModels.length > 0 && (
                    <span className="text-slate-500">
                      {' '}
                      (+{modelStatus.backupRouterModels.length} backup
                      {modelStatus.backupRouterModels.length > 1 ? 's' : ''})
                    </span>
                  )}
                </div>
                <div
                  className="text-slate-300 truncate"
                  title={modelStatus?.backupViralModels.join(' -> ')}
                >
                  <span className="text-slate-400">Vision Planner:</span>{' '}
                  <span className="text-violet-300 font-mono">
                    {modelStatus?.primaryViralModel ?? 'gemini-2.5-flash'}
                  </span>
                  {modelStatus && modelStatus.backupViralModels.length > 0 && (
                    <span className="text-slate-500">
                      {' '}
                      (+{modelStatus.backupViralModels.length} backup
                      {modelStatus.backupViralModels.length > 1 ? 's' : ''})
                    </span>
                  )}
                </div>
                <div
                  className="text-slate-300 truncate"
                  title={modelStatus?.backupNvidiaFastModels.join(' -> ')}
                >
                  <span className="text-slate-400">NVIDIA Fast:</span>{' '}
                  <span className="text-lime-300 font-mono">
                    {modelStatus?.primaryNvidiaFastModel ?? 'Not configured'}
                  </span>
                  {modelStatus && modelStatus.backupNvidiaFastModels.length > 0 && (
                    <span className="text-slate-500">
                      {' '}
                      (+{modelStatus.backupNvidiaFastModels.length} racer
                      {modelStatus.backupNvidiaFastModels.length > 1 ? 's' : ''})
                    </span>
                  )}
                </div>
                <div
                  className="text-slate-300 truncate"
                  title={modelStatus?.backupNvidiaVisionModels.join(' -> ')}
                >
                  <span className="text-slate-400">NVIDIA Vision:</span>{' '}
                  <span className="text-cyan-300 font-mono">
                    {modelStatus?.primaryNvidiaVisionModel ?? 'Not configured'}
                  </span>
                  {modelStatus && modelStatus.backupNvidiaVisionModels.length > 0 && (
                    <span className="text-slate-500">
                      {' '}
                      (+{modelStatus.backupNvidiaVisionModels.length} racer
                      {modelStatus.backupNvidiaVisionModels.length > 1 ? 's' : ''})
                    </span>
                  )}
                </div>
                {modelStatus?.lastRaceWinner?.model && (
                  <div className="text-slate-300 truncate">
                    <span className="text-slate-400">Last Race Winner:</span>{' '}
                    <span className="text-amber-300 font-mono">
                      {modelStatus.lastRaceWinner.provider}:{modelStatus.lastRaceWinner.model}
                    </span>
                    {typeof modelStatus.lastRaceWinner.latency_ms === 'number' && (
                      <span className="text-slate-400">
                        {' '}
                        · {(modelStatus.lastRaceWinner.latency_ms / 1000).toFixed(2)}s
                      </span>
                    )}
                  </div>
                )}
                <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400 pt-0.5">
                  <span className="truncate">
                    STT:{' '}
                    <span className="text-slate-200 font-mono">
                      {modelStatus?.primarySttModel ?? 'whisper-large-v3-turbo'}
                    </span>
                  </span>
                  <span className="shrink-0">
                    <span className={modelStatus?.groqConfigured ? 'text-emerald-400' : 'text-amber-400'}>
                      Groq {modelStatus?.groqConfigured ? 'OK' : 'Off'}
                    </span>
                    {' · '}
                    <span className={modelStatus?.geminiConfigured ? 'text-emerald-400' : 'text-slate-400'}>
                      Gemini {modelStatus?.geminiConfigured ? 'OK' : 'Off'}
                    </span>
                    {' · '}
                    <span className={modelStatus?.nvidiaConfigured ? 'text-emerald-400' : 'text-slate-500'}>
                      NVIDIA {modelStatus?.nvidiaConfigured ? 'OK' : 'Off'}
                    </span>
                  </span>
                </div>
                {modelStatus?.lastRefreshedIso && (
                  <div className="pt-1 border-t border-[#272f40] text-[10px] text-slate-500 flex items-center justify-between">
                    <span>
                      Scanned{' '}
                      {new Date(modelStatus.lastRefreshedIso).toLocaleTimeString([], {
                        hour: '2-digit',
                        minute: '2-digit',
                      })}
                    </span>
                    <span>
                      {modelStatus.availableGroqModels.length} Groq ·{' '}
                      {modelStatus.availableGeminiModels.length} Gemini ·{' '}
                      {modelStatus.availableNvidiaModels.length} NVIDIA
                    </span>
                  </div>
                )}
              </div>
            )}

            {isRefOpen && (
              <div className="mt-2 p-2.5 rounded-xl bg-[#1c212d] border border-[#272f40] space-y-2 max-h-64 overflow-y-auto">
                <p className="text-[11px] text-slate-400 leading-relaxed">
                  Paste a reference YouTube Short/video and combine it with your own prompt (e.g. add TTS voiceover or intro hook). AI explains what it will do first so you can click Accept.
                </p>
                <input
                  type="url"
                  value={refUrl}
                  onChange={(e) => setRefUrl(e.target.value)}
                  placeholder="Paste reference YouTube / Shorts link..."
                  className="w-full bg-[#12161f] border border-[#272f40] focus:border-sky-400 rounded-lg px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 outline-none"
                />
                <input
                  type="text"
                  value={refInstruction}
                  onChange={(e) => setRefInstruction(e.target.value)}
                  placeholder="Combined prompt (e.g. add TTS intro explaining GTA VI, copy zooms)"
                  className="w-full bg-[#12161f] border border-[#272f40] focus:border-sky-400 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 placeholder:text-slate-500 outline-none"
                />
                <button
                  type="button"
                  disabled={
                    !refUrl.trim() ||
                    !project.sourceVideo.videoUrl ||
                    isCloningStyle ||
                    isAiThinking ||
                    isIngesting
                  }
                  onClick={() => void submitReferenceStyle()}
                  className={`w-full py-2 rounded-lg disabled:opacity-40 text-slate-950 text-xs font-semibold flex items-center justify-center gap-1.5 transition cursor-pointer ${
                    deepThink
                      ? 'bg-violet-400 hover:bg-violet-300'
                      : 'bg-sky-500 hover:bg-sky-400'
                  }`}
                >
                  {isCloningStyle ? (
                    <>
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      {deepThink
                        ? 'Deep Thinking: explaining combined plan...'
                        : 'Planning & Explaining Clone...'}
                    </>
                  ) : (
                    <>
                      {deepThink ? (
                        <Brain className="w-3.5 h-3.5" />
                      ) : (
                        <Wand2 className="w-3.5 h-3.5" />
                      )}
                      {deepThink
                        ? 'Deep Plan & Preview Clone'
                        : 'Plan & Preview Clone'}
                    </>
                  )}
                </button>
              </div>
            )}
          </div>

          {/* Chat Feed */}
          <div ref={chatScrollRef} className="flex-1 min-h-0 overflow-y-auto px-3 py-3 space-y-3">
            {aiMessages.map((msg) => (
              <div
                key={msg.id}
                className={`rounded-2xl p-3.5 space-y-2 ${
                  msg.role === 'user'
                    ? 'bg-amber-400/12 border border-amber-400/30 text-amber-50 ml-4'
                    : 'bg-[#1c212d] border border-[#2b3447] text-slate-100 shadow-sm'
                }`}
              >
                <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400">
                  <div className="flex items-center gap-1.5 min-w-0">
                    {msg.role === 'assistant' && (
                      <Bot className="w-3.5 h-3.5 text-amber-300 shrink-0" />
                    )}
                    <span
                      className={`font-semibold shrink-0 ${
                        msg.role === 'user' ? 'text-amber-300' : 'text-slate-200'
                      }`}
                    >
                      {msg.role === 'user' ? 'You' : 'ClipForge AI'}
                    </span>
                    {msg.campaignLabel && (
                      <span className="px-1.5 py-0.5 rounded-md bg-violet-500/20 border border-violet-400/30 text-[10px] text-violet-200 font-medium shrink-0">
                        {msg.campaignLabel}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-1.5 min-w-0">
                    {msg.routeUsed && (
                      <span
                        title={msg.routeUsed}
                        className="font-mono text-[10px] text-emerald-300 truncate max-w-[150px]"
                      >
                        {msg.routeUsed}
                      </span>
                    )}
                    {msg.role === 'assistant' && msg.content && (
                      <button
                        type="button"
                        onClick={() =>
                          copyToClipboardSafe(msg.content, () => setCopiedTextId(msg.id))
                        }
                        title="Copy AI reply"
                        aria-label="Copy AI reply"
                        className="p-1 rounded hover:bg-white/10 text-slate-400 hover:text-slate-100 transition shrink-0 cursor-pointer"
                      >
                        {copiedTextId === msg.id ? (
                          <Check className="w-3 h-3 text-emerald-400" />
                        ) : (
                          <Copy className="w-3 h-3" />
                        )}
                      </button>
                    )}
                  </div>
                </div>
                <p className="text-[13px] leading-[1.55] text-slate-100 whitespace-pre-wrap break-words select-text">
                  {msg.content}
                </p>

                {msg.qaReport && (
                  <div className="mt-1.5 rounded-lg bg-[#12161f]/90 border border-[#272f40] px-2.5 py-2 text-[11px] space-y-1.5">
                    <div className="flex items-center justify-between gap-2 flex-wrap">
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`px-1.5 py-0.5 rounded font-semibold text-[10px] tracking-wide ${
                            msg.qaReport.finalVerdict === 'PASS'
                              ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                              : msg.qaReport.finalVerdict === 'PASS_AFTER_FIX'
                                ? 'bg-sky-500/15 text-sky-300 border border-sky-500/30'
                                : msg.qaReport.finalVerdict === 'FALLBACK'
                                  ? 'bg-amber-500/15 text-amber-300 border border-amber-500/30'
                                  : msg.qaReport.passed
                                    ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                                    : 'bg-amber-500/15 text-amber-300 border border-amber-500/30'
                          }`}
                        >
                          {msg.qaReport.finalVerdict
                            ? msg.qaReport.finalVerdict.replace(/_/g, ' ')
                            : msg.qaReport.passed
                              ? 'PASS'
                              : 'ISSUES'}
                        </span>
                        <span
                          className={`font-semibold ${
                            msg.qaReport.passed ? 'text-slate-200' : 'text-amber-200'
                          }`}
                        >
                          Critic QA
                        </span>
                      </div>
                      <span
                        className="text-[10px] text-slate-400 font-mono"
                        title={msg.qaReport.reviewerModel ?? undefined}
                      >
                        {msg.qaReport.visionChecked
                          ? `Vision QA: Checked (${msg.qaReport.roundsRun ?? 1}/${msg.qaReport.maxRounds ?? 3} rounds)`
                          : 'Vision QA: Skipped'}
                      </span>
                    </div>

                    {!msg.qaReport.visionChecked && msg.qaReport.visionSkipReason && (
                      <div className="text-[10px] text-amber-300/90">
                        Skip reason: {msg.qaReport.visionSkipReason}
                      </div>
                    )}

                    {msg.qaReport.roundSummaries && msg.qaReport.roundSummaries.length > 0 && (
                      <div className="space-y-0.5 border-t border-[#272f40]/80 pt-1">
                        {msg.qaReport.roundSummaries.map((rs) => (
                          <div
                            key={`qa_round_${rs.round}`}
                            className={`text-[10px] leading-snug ${
                              rs.verdict === 'PASS'
                                ? 'text-emerald-300/95'
                                : rs.verdict === 'FAIL'
                                  ? 'text-amber-300/95'
                                  : 'text-slate-400'
                            }`}
                          >
                            {rs.summary}
                          </div>
                        ))}
                      </div>
                    )}

                    {msg.qaReport.detectedPanelCrops &&
                      Object.keys(msg.qaReport.detectedPanelCrops).length > 0 && (
                        <div className="text-[10px] text-slate-400 font-mono">
                          Panel crops:{' '}
                          {Object.entries(msg.qaReport.detectedPanelCrops)
                            .map(
                              ([k, b]) =>
                                `${k}(x=${b.x.toFixed(2)},y=${b.y.toFixed(2)},w=${b.w.toFixed(2)},h=${b.h.toFixed(2)})`,
                            )
                            .join(' · ')}
                        </div>
                      )}

                    {msg.qaReport.patches_applied.length > 0 && (
                      <div className="text-[10px] text-sky-300">
                        Auto-fixed: {msg.qaReport.patches_applied.join(' · ')}
                      </div>
                    )}
                  </div>
                )}

                {msg.generatedAssets && msg.generatedAssets.length > 0 && (
                  <div className="pt-1.5 space-y-1.5">
                    {msg.generatedAssets.map((asset) => (
                      <div
                        key={asset.id}
                        className="rounded-lg bg-[#12161f] border border-emerald-500/30 p-2 space-y-1"
                      >
                        <div className="flex items-center justify-between gap-2 text-[11px] text-emerald-300 font-medium">
                          <span className="inline-flex items-center gap-1 truncate">
                            <Volume2 className="w-3 h-3 shrink-0" />
                            <span className="truncate">{asset.name}</span>
                          </span>
                          <span className="text-slate-400 shrink-0 tabular-nums">
                            {asset.duration.toFixed(1)}s
                          </span>
                        </div>
                        <audio
                          controls
                          preload="metadata"
                          src={asset.url}
                          className="w-full h-7"
                        />
                      </div>
                    ))}
                  </div>
                )}

                {msg.pendingProposal && (
                  <div className="pt-2 border-t border-[#272f40] flex flex-wrap items-center justify-between gap-2">
                    {msg.pendingProposal.status === 'pending' ? (
                      <>
                        <span className="text-[11px] text-sky-300 font-medium">
                          {msg.pendingProposal.toolCalls.length} planned edit(s) ready — apply to timeline?
                        </span>
                        <div className="flex items-center gap-1.5 ml-auto">
                          <button
                            type="button"
                            onClick={() => dismissPendingProposal(msg.id)}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#12161f] hover:bg-[#232938] border border-[#2f394e] text-slate-300 text-[11px] font-medium transition cursor-pointer"
                          >
                            <X className="w-3 h-3" />
                            Cancel
                          </button>
                          <button
                            type="button"
                            onClick={() => acceptPendingProposal(msg.id)}
                            className="inline-flex items-center gap-1 px-3 py-1 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 text-[11px] font-semibold transition cursor-pointer shadow-sm"
                          >
                            <Check className="w-3.5 h-3.5" />
                            Accept &amp; Apply Edits
                          </button>
                        </div>
                      </>
                    ) : msg.pendingProposal.status === 'accepted' ? (
                      <span className="inline-flex items-center gap-1 text-[11px] text-emerald-300 font-medium">
                        <Check className="w-3 h-3" />
                        Accepted &amp; applied to timeline
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
                        <X className="w-3 h-3" />
                        Canceled — timeline unchanged
                      </span>
                    )}
                  </div>
                )}

                {msg.copyableCaption && (
                  <div className="pt-1 flex items-center justify-end">
                    <button
                      type="button"
                      onClick={() =>
                        copyToClipboardSafe(
                          msg.copyableCaption || '',
                          () => setCopiedMsgId(msg.id),
                        )
                      }
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-semibold transition cursor-pointer ${
                        copiedMsgId === msg.id
                          ? 'bg-emerald-500 text-slate-950'
                          : 'bg-amber-400 hover:bg-amber-300 text-slate-950'
                      }`}
                    >
                      {copiedMsgId === msg.id ? (
                        <>
                          <Check className="w-3 h-3" />
                          Copied #LACY Caption!
                        </>
                      ) : (
                        <>
                          <Copy className="w-3 h-3" />
                          Copy #LACY Caption
                        </>
                      )}
                    </button>
                  </div>
                )}

                {/* AI Action Log Badges with One-Click Undo */}
                {msg.actions && msg.actions.length > 0 && (
                  <div className="pt-2 border-t border-[#272f40] flex flex-wrap items-center gap-1.5">
                    {msg.actions.map((act) => (
                      <div
                        key={act.id}
                        className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-emerald-500/15 border border-emerald-500/30 text-[11px] text-emerald-300"
                      >
                        <Wand2 className="w-3 h-3 shrink-0" />
                        <span>{act.summary}</span>
                      </div>
                    ))}
                    {msg.id === lastActionMsgId && (
                      <button
                        type="button"
                        onClick={() => useEditorStore.temporal.getState().undo()}
                        className="ml-auto inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/30 text-[11px] text-amber-300 cursor-pointer"
                        title="Undo last AI edit (Ctrl+Z)"
                      >
                        <Undo2 className="w-3 h-3" />
                        Undo
                      </button>
                    )}
                  </div>
                )}
              </div>
            ))}
            {(isAiThinking || isCloningStyle) && (
              <div
                className={`flex items-center gap-2 text-xs rounded-xl p-2.5 border ${
                  deepThink
                    ? 'text-violet-200 bg-violet-500/10 border-violet-400/35'
                    : 'text-slate-300 bg-[#1c212d] border-[#272f40]'
                }`}
              >
                <Loader2
                  className={`w-3.5 h-3.5 animate-spin shrink-0 ${
                    deepThink ? 'text-violet-300' : 'text-amber-400'
                  }`}
                />
                <span>
                  {isCloningStyle
                    ? 'Analyzing reference pacing & preparing preview plan...'
                    : deepThink
                      ? 'Deep Thinking: understanding request & inspecting high-res frames...'
                      : 'Planning visuals & executing timeline edits...'}
                </span>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          {/* Recent AI Action Log Strip */}
          {aiActionLog.length > 0 && (
            <div className="px-3 py-1 border-t border-[#272f40] bg-[#12161f] flex items-center justify-between text-[11px] text-slate-400 shrink-0">
              <span className="truncate">
                Last edit: <strong className="text-slate-200">{aiActionLog[0].toolName}</strong>
              </span>
              <button
                type="button"
                onClick={() => useEditorStore.temporal.getState().undo()}
                className="text-amber-300 hover:text-amber-200 flex items-center gap-1 shrink-0 cursor-pointer"
              >
                <Undo2 className="w-3 h-3" />
                Undo
              </button>
            </div>
          )}

          {/* Active Campaign Rules Banner */}
          {activeCampaign && (
            <div className="px-3 py-1.5 border-t border-[#272f40] bg-violet-500/10 flex items-center justify-between gap-2 text-[11px] text-violet-200 shrink-0">
              <div className="flex items-center gap-1.5 min-w-0">
                <ShieldCheck className="w-3.5 h-3.5 text-violet-300 shrink-0" />
                <span className="truncate">
                  <strong>{activeCampaign.label}:</strong> {activeCampaign.editingRules.length} rules · &ldquo;{activeCampaign.overlayText}&rdquo;
                </span>
              </div>
              <button
                type="button"
                onClick={() => setActiveCampaign(null)}
                className="text-violet-300 hover:text-white underline shrink-0 cursor-pointer"
              >
                Off
              </button>
            </div>
          )}

          {/* Bottom Composer: Collapsible Quick Suggestions + Deep Think Toggle + Prompt Box */}
          <div className="px-3 py-2.5 border-t border-[#272f40] bg-[#12161f] space-y-2 shrink-0">
            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => setDeepThink((prev) => !prev)}
                aria-pressed={deepThink}
                title="Deep Think (stays ON until clicked OFF): takes ~15-45s to deeply understand any natural prompt, inspect sharper 720p frames, and enhance Edit Like This analysis."
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-[11px] font-medium transition cursor-pointer ${
                  deepThink
                    ? 'bg-violet-500/20 border-violet-400/60 text-violet-200 shadow-sm shadow-violet-500/10'
                    : 'bg-[#1c212d] hover:bg-[#242b3b] border-[#272f40] text-slate-400 hover:text-slate-200'
                }`}
              >
                <Brain className={`w-3 h-3 shrink-0 ${deepThink ? 'text-violet-300' : ''}`} />
                <span>{deepThink ? 'Deep Think · ON' : 'Deep Think'}</span>
              </button>
              <span className="text-[10px] text-slate-500 truncate">
                {deepThink
                  ? '720p Vision + AI Director active (AI Chat & Edit Like This)'
                  : 'Fast mode'}
              </span>
            </div>

            {showQuickPrompts && (
              <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
                {QUICK_PROMPTS.map((qp) => (
                  <button
                    key={qp}
                    type="button"
                    disabled={
                      isAiThinking ||
                      isCloningStyle ||
                      isIngesting ||
                      isTranscribing ||
                      !(project.sourceVideo.videoUrl || pendingYoutubeUrl.trim())
                    }
                    onClick={() => submitAiPrompt(qp)}
                    title={qp}
                    className="shrink-0 max-w-[205px] truncate px-2.5 py-1 rounded-full bg-[#1c212d] hover:bg-[#242b3b] disabled:opacity-40 border border-[#272f40] text-[11px] text-slate-300 hover:text-slate-100 transition cursor-pointer"
                  >
                    {qp}
                  </button>
                ))}
              </div>
            )}

            <form
              onSubmit={(e) => {
                e.preventDefault();
                submitAiPrompt(promptInput);
              }}
              className="flex items-end gap-1.5"
            >
              <button
                type="button"
                onClick={() => setShowQuickPrompts((prev) => !prev)}
                title={showQuickPrompts ? 'Hide quick prompt suggestions' : 'Show quick prompt suggestions'}
                aria-label="Toggle quick prompt suggestions"
                className={`p-2 rounded-xl border transition shrink-0 cursor-pointer ${
                  showQuickPrompts
                    ? 'bg-amber-400/15 border-amber-400/40 text-amber-300'
                    : 'bg-[#1c212d] border-[#272f40] text-slate-400 hover:text-slate-100 hover:bg-[#242b3b]'
                }`}
              >
                <Sparkles className="w-4 h-4" />
              </button>
              <button
                type="button"
                disabled={isTranscribing}
                onClick={toggleVoiceRecording}
                title={
                  isTranscribing
                    ? 'Transcribing voice...'
                    : isRecording
                      ? 'Stop & send voice command'
                      : 'Record voice command'
                }
                className={`p-2 rounded-xl border transition shrink-0 cursor-pointer disabled:opacity-50 ${
                  isRecording
                    ? 'bg-rose-500/20 border-rose-500 text-rose-300 animate-pulse'
                    : 'bg-[#1c212d] border-[#272f40] text-slate-300 hover:text-slate-100 hover:bg-[#242b3b]'
                }`}
              >
                {isTranscribing ? (
                  <Loader2 className="w-4 h-4 animate-spin text-amber-300" />
                ) : isRecording ? (
                  <MicOff className="w-4 h-4" />
                ) : (
                  <Mic className="w-4 h-4" />
                )}
              </button>
              <textarea
                rows={2}
                value={promptInput}
                onChange={(e) => setPromptInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    submitAiPrompt(promptInput);
                  }
                }}
                placeholder={
                  !project.sourceVideo.videoUrl && pendingYoutubeUrl.trim()
                    ? 'Ask which part to clip first (e.g. funny part)...'
                    : 'Ask AI to clip, crop, zoom, or style...'
                }
                className="flex-1 bg-[#1c212d] border border-[#272f40] focus:border-amber-400/70 rounded-xl px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 outline-none resize-none max-h-24 leading-snug"
              />
              <button
                type="submit"
                disabled={
                  isAiThinking ||
                  isCloningStyle ||
                  isIngesting ||
                  isTranscribing ||
                  !promptInput.trim()
                }
                className="p-2 rounded-xl bg-amber-400 hover:bg-amber-300 disabled:opacity-40 text-slate-950 transition shrink-0 cursor-pointer"
                title="Send prompt"
              >
                <Send className="w-4 h-4" />
              </button>
            </form>
          </div>
        </div>
      ) : (
        /* Caption, Crop, Zoom, Drawing, Audio, SFX & Overlay Customizer */
        <div className="flex-1 min-h-0 overflow-y-auto p-3 space-y-3">
          {/* Selected Video Audio Segment Inspector */}
          {selectedAudioEdit && (() => {
            const curVol = selectedAudioEdit.muted ? 0 : selectedAudioEdit.volume;
            const playhead = project.workspaceState.playheadPosition;
            const canCutHere =
              playhead > selectedAudioEdit.start + 0.15 &&
              playhead < selectedAudioEdit.end - 0.15;
            return (
              <div className="p-3 rounded-xl bg-[#1c212d] border border-rose-400/35 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-rose-300 flex items-center gap-1.5">
                    {selectedAudioEdit.muted ? (
                      <VolumeX className="w-3.5 h-3.5" />
                    ) : (
                      <Volume2 className="w-3.5 h-3.5 text-emerald-300" />
                    )}
                    Video Audio Segment
                  </span>
                  <button
                    type="button"
                    onClick={() => delete_audio_edit(selectedAudioEdit.id)}
                    className="text-[11px] text-rose-400 hover:text-rose-300 underline cursor-pointer"
                  >
                    Restore Normal
                  </button>
                </div>

                <div className="grid grid-cols-4 gap-1">
                  {[
                    { label: 'Mute', muted: true, volume: 0 },
                    { label: '25%', muted: false, volume: 0.25 },
                    { label: '100%', muted: false, volume: 1.0 },
                    { label: '150%', muted: false, volume: 1.5 },
                  ].map((preset) => {
                    const isMatch =
                      preset.muted === selectedAudioEdit.muted &&
                      Math.abs(curVol - preset.volume) < 0.03;
                    return (
                      <button
                        key={preset.label}
                        type="button"
                        onClick={() =>
                          update_audio_edit(selectedAudioEdit.id, {
                            muted: preset.muted,
                            volume: preset.volume,
                            label: preset.muted
                              ? 'Muted audio'
                              : `Audio ${Math.round(preset.volume * 100)}%`,
                          })
                        }
                        className={`py-1 rounded-lg text-[11px] border transition cursor-pointer ${
                          isMatch
                            ? preset.muted
                              ? 'bg-rose-500 text-white border-rose-400 font-semibold'
                              : 'bg-emerald-500 text-slate-950 border-emerald-400 font-semibold'
                            : 'bg-[#12161f] border-[#272f40] text-slate-300 hover:border-slate-500'
                        }`}
                      >
                        {preset.label}
                      </button>
                    );
                  })}
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] text-slate-300">
                    <span>Original Video Volume</span>
                    <span className="font-mono text-amber-300 tabular-nums">
                      {selectedAudioEdit.muted ? '0% (Muted)' : `${Math.round(curVol * 100)}%`}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={2}
                    step={0.05}
                    value={curVol}
                    onChange={(e) => {
                      const nextV = Number(e.target.value);
                      update_audio_edit(selectedAudioEdit.id, {
                        muted: nextV <= 0.001,
                        volume: nextV,
                        label:
                          nextV <= 0.001
                            ? 'Muted audio'
                            : `Audio ${Math.round(nextV * 100)}%`,
                      });
                    }}
                    aria-label="Video audio volume"
                    className="w-full accent-rose-400"
                  />
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <div className="space-y-0.5">
                    <label className="text-[10px] text-slate-400">Start (s)</label>
                    <input
                      type="number"
                      step="0.1"
                      min="0"
                      value={
                        numDrafts[`aud_start_${selectedAudioEdit.id}`] ??
                        String(selectedAudioEdit.start)
                      }
                      onChange={(e) =>
                        setNumDrafts((prev) => ({
                          ...prev,
                          [`aud_start_${selectedAudioEdit.id}`]: e.target.value,
                        }))
                      }
                      onBlur={(e) => {
                        const val = parseFloat(e.target.value);
                        setNumDrafts((prev) => {
                          const n = { ...prev };
                          delete n[`aud_start_${selectedAudioEdit.id}`];
                          return n;
                        });
                        if (Number.isFinite(val)) {
                          const nextS = Math.max(0, val);
                          update_audio_edit(selectedAudioEdit.id, {
                            start: nextS,
                            end: Math.max(nextS + 0.15, selectedAudioEdit.end),
                          });
                        }
                      }}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') e.currentTarget.blur();
                      }}
                      className="w-full bg-[#12161f] border border-[#272f40] rounded-lg px-2 py-1 text-xs font-mono text-slate-200 outline-none focus:border-rose-400"
                    />
                  </div>
                  <div className="space-y-0.5">
                    <label className="text-[10px] text-slate-400">End (s)</label>
                    <input
                      type="number"
                      step="0.1"
                      min="0.15"
                      value={
                        numDrafts[`aud_end_${selectedAudioEdit.id}`] ??
                        String(selectedAudioEdit.end)
                      }
                      onChange={(e) =>
                        setNumDrafts((prev) => ({
                          ...prev,
                          [`aud_end_${selectedAudioEdit.id}`]: e.target.value,
                        }))
                      }
                      onBlur={(e) => {
                        const val = parseFloat(e.target.value);
                        setNumDrafts((prev) => {
                          const n = { ...prev };
                          delete n[`aud_end_${selectedAudioEdit.id}`];
                          return n;
                        });
                        if (Number.isFinite(val)) {
                          update_audio_edit(selectedAudioEdit.id, {
                            end: Math.max(selectedAudioEdit.start + 0.15, val),
                          });
                        }
                      }}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') e.currentTarget.blur();
                      }}
                      className="w-full bg-[#12161f] border border-[#272f40] rounded-lg px-2 py-1 text-xs font-mono text-slate-200 outline-none focus:border-rose-400"
                    />
                  </div>
                </div>

                {canCutHere && (
                  <button
                    type="button"
                    onClick={() => split_audio_at(playhead)}
                    className="w-full py-1.5 rounded-lg bg-[#12161f] hover:bg-[#171c28] border border-[#272f40] text-xs font-medium text-emerald-200 flex items-center justify-center gap-1.5 transition cursor-pointer"
                  >
                    <AudioLines className="w-3.5 h-3.5 text-emerald-300" />
                    Cut Audio at Playhead ({playhead.toFixed(1)}s)
                  </button>
                )}
              </div>
            );
          })()}

          {/* Selected Zoom Effect Inspector */}
          {selectedZoom && (
            <div className="p-3 rounded-xl bg-[#1c212d] border border-sky-400/35 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-sky-300">
                  Selected Zoom Effect
                </span>
                <button
                  type="button"
                  onClick={() => delete_zoom_effect(selectedZoom.id)}
                  className="text-[11px] text-rose-400 hover:text-rose-300 underline cursor-pointer"
                >
                  Delete
                </button>
              </div>
              <div className="grid grid-cols-3 gap-1">
                {(['punch_in', 'zoom_in', 'zoom_out'] as const).map((k) => (
                  <button
                    key={k}
                    type="button"
                    onClick={() =>
                      update_zoom_effect(selectedZoom.id, {
                        kind: k,
                        easing: k === 'punch_in' ? 'instant' : 'ease_in_out',
                        startScale: k === 'zoom_out' ? 1.45 : 1.0,
                        endScale: k === 'zoom_out' ? 1.0 : 1.45,
                      })
                    }
                    className={`py-1.5 rounded-lg text-[11px] border capitalize transition cursor-pointer ${
                      selectedZoom.kind === k
                        ? 'bg-sky-500 text-slate-950 border-sky-400 font-semibold'
                        : 'bg-[#12161f] border-[#272f40] text-slate-300 hover:border-[#333c4e]'
                    }`}
                  >
                    {k.replace('_', ' ')}
                  </button>
                ))}
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] text-slate-300">
                    <span>Start Scale</span>
                    <span className="font-mono text-sky-300 tabular-nums">
                      {selectedZoom.startScale.toFixed(2)}x
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1.0}
                    max={2.5}
                    step={0.05}
                    value={selectedZoom.startScale}
                    onChange={(e) =>
                      update_zoom_effect(selectedZoom.id, {
                        startScale: Number(e.target.value),
                      })
                    }
                    className="w-full accent-sky-400"
                  />
                </div>
                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] text-slate-300">
                    <span>End Scale</span>
                    <span className="font-mono text-sky-300 tabular-nums">
                      {selectedZoom.endScale.toFixed(2)}x
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1.0}
                    max={2.5}
                    step={0.05}
                    value={selectedZoom.endScale}
                    onChange={(e) =>
                      update_zoom_effect(selectedZoom.id, {
                        endScale: Number(e.target.value),
                      })
                    }
                    className="w-full accent-sky-400"
                  />
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] text-slate-300">
                    <span>Focus X</span>
                    <span className="font-mono text-sky-300 tabular-nums">
                      {Math.round(selectedZoom.focusX * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={selectedZoom.focusX}
                    onChange={(e) =>
                      update_zoom_effect(selectedZoom.id, {
                        focusX: Number(e.target.value),
                      })
                    }
                    className="w-full accent-sky-400"
                  />
                </div>
                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] text-slate-300">
                    <span>Focus Y</span>
                    <span className="font-mono text-sky-300 tabular-nums">
                      {Math.round(selectedZoom.focusY * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={selectedZoom.focusY}
                    onChange={(e) =>
                      update_zoom_effect(selectedZoom.id, {
                        focusY: Number(e.target.value),
                      })
                    }
                    className="w-full accent-sky-400"
                  />
                </div>
              </div>
            </div>
          )}

          {/* Selected Drawing Inspector */}
          {selectedDrawing && (
            <div className="p-3 rounded-xl bg-[#1c212d] border border-rose-400/35 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold capitalize text-rose-300">
                  Selected {selectedDrawing.tool} Drawing
                </span>
                <button
                  type="button"
                  onClick={() => delete_drawing(selectedDrawing.id)}
                  className="text-[11px] text-rose-400 hover:text-rose-300 underline cursor-pointer"
                >
                  Delete
                </button>
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <div className="space-y-1">
                  <label className="text-[11px] text-slate-300">Color</label>
                  <div className="flex items-center gap-2 bg-[#12161f] border border-[#272f40] rounded-lg p-1.5">
                    <input
                      type="color"
                      value={selectedDrawing.color}
                      onChange={(e) =>
                        update_drawing(selectedDrawing.id, { color: e.target.value })
                      }
                      className="w-5 h-5 rounded bg-transparent cursor-pointer"
                    />
                    <span className="text-[11px] font-mono text-slate-300 truncate">
                      {selectedDrawing.color}
                    </span>
                  </div>
                </div>
                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] text-slate-300">
                    <span>Stroke</span>
                    <span className="font-mono text-rose-300 tabular-nums">
                      {selectedDrawing.strokeWidth}px
                    </span>
                  </div>
                  <input
                    type="range"
                    min={2}
                    max={24}
                    value={selectedDrawing.strokeWidth}
                    onChange={(e) =>
                      update_drawing(selectedDrawing.id, {
                        strokeWidth: Number(e.target.value),
                      })
                    }
                    className="w-full accent-rose-400"
                  />
                </div>
              </div>
              <div className="space-y-1">
                <div className="flex justify-between text-[11px] text-slate-300">
                  <span>Opacity</span>
                  <span className="font-mono text-rose-300 tabular-nums">
                    {Math.round(selectedDrawing.opacity * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.15}
                  max={1}
                  step={0.05}
                  value={selectedDrawing.opacity}
                  onChange={(e) =>
                    update_drawing(selectedDrawing.id, {
                      opacity: Number(e.target.value),
                    })
                  }
                  className="w-full accent-rose-400"
                />
              </div>
            </div>
          )}

          {/* Selected SFX Clip Inspector */}
          {selectedSfx && (
            <div className="p-3 rounded-xl bg-[#1c212d] border border-emerald-400/35 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-emerald-300 flex items-center gap-1.5 truncate">
                  <Volume2 className="w-3.5 h-3.5 shrink-0" />
                  SFX: {selectedSfx.name}
                </span>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={togglePreviewTrimmedSfx}
                    title={isPreviewingSfx ? 'Stop SFX preview' : 'Preview trimmed SFX slice'}
                    className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium border transition cursor-pointer ${
                      isPreviewingSfx
                        ? 'bg-emerald-400 text-slate-950 border-emerald-300'
                        : 'bg-[#12161f] hover:bg-white/5 text-emerald-200 border-[#272f40]'
                    }`}
                  >
                    {isPreviewingSfx ? (
                      <>
                        <Square className="w-2.5 h-2.5 fill-current" />
                        Stop
                      </>
                    ) : (
                      <>
                        <Play className="w-2.5 h-2.5 fill-current" />
                        Preview
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => delete_sfx_clip(selectedSfx.id)}
                    className="text-[11px] text-rose-400 hover:text-rose-300 underline cursor-pointer"
                  >
                    Delete
                  </button>
                </div>
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-[11px] text-slate-300">
                  <span>Volume</span>
                  <span className="font-mono text-emerald-300 tabular-nums">
                    {Math.round(selectedSfx.volume * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={2}
                  step={0.05}
                  value={selectedSfx.volume}
                  onChange={(e) =>
                    update_sfx_clip(selectedSfx.id, {
                      volume: Number(e.target.value),
                    })
                  }
                  className="w-full accent-emerald-400"
                />
              </div>

              <div className="grid grid-cols-3 gap-2">
                <div className="space-y-1">
                  <label className="text-[11px] text-slate-300">Timeline (s)</label>
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    value={numDrafts[`sfx_start_${selectedSfx.id}`] ?? String(selectedSfx.start)}
                    onChange={(e) =>
                      setNumDrafts((prev) => ({
                        ...prev,
                        [`sfx_start_${selectedSfx.id}`]: e.target.value,
                      }))
                    }
                    onBlur={(e) => {
                      const val = parseFloat(e.target.value);
                      setNumDrafts((prev) => {
                        const n = { ...prev };
                        delete n[`sfx_start_${selectedSfx.id}`];
                        return n;
                      });
                      if (Number.isFinite(val)) {
                        update_sfx_clip(selectedSfx.id, { start: Math.max(0, val) });
                      }
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') e.currentTarget.blur();
                    }}
                    className="w-full bg-[#12161f] border border-[#272f40] rounded-lg px-2 py-1.5 text-xs font-mono text-slate-200 outline-none focus:border-emerald-400"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-[11px] text-slate-300">Trim In (s)</label>
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    max={Math.max(0, Number((sfxSourceDur - 0.15).toFixed(2)))}
                    value={numDrafts[`sfx_trim_${selectedSfx.id}`] ?? String(sfxTrimStart)}
                    onChange={(e) =>
                      setNumDrafts((prev) => ({
                        ...prev,
                        [`sfx_trim_${selectedSfx.id}`]: e.target.value,
                      }))
                    }
                    onBlur={(e) => {
                      const val = parseFloat(e.target.value);
                      setNumDrafts((prev) => {
                        const n = { ...prev };
                        delete n[`sfx_trim_${selectedSfx.id}`];
                        return n;
                      });
                      if (!Number.isFinite(val)) return;
                      const nextIn = Math.max(
                        0,
                        Math.min(Math.max(0, sfxSourceDur - 0.15), val),
                      );
                      const deltaTrim = nextIn - sfxTrimStart;
                      update_sfx_clip(selectedSfx.id, {
                        trimStart: nextIn,
                        duration: Math.max(
                          0.15,
                          Number((selectedSfx.duration - deltaTrim).toFixed(2)),
                        ),
                      });
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') e.currentTarget.blur();
                    }}
                    className="w-full bg-[#12161f] border border-[#272f40] rounded-lg px-2 py-1.5 text-xs font-mono text-slate-200 outline-none focus:border-emerald-400"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-[11px] text-slate-300">Duration (s)</label>
                  <input
                    type="number"
                    step="0.1"
                    min="0.15"
                    max={Number(Math.max(0.15, sfxSourceDur - sfxTrimStart).toFixed(2))}
                    value={numDrafts[`sfx_dur_${selectedSfx.id}`] ?? String(selectedSfx.duration)}
                    onChange={(e) =>
                      setNumDrafts((prev) => ({
                        ...prev,
                        [`sfx_dur_${selectedSfx.id}`]: e.target.value,
                      }))
                    }
                    onBlur={(e) => {
                      const val = parseFloat(e.target.value);
                      setNumDrafts((prev) => {
                        const n = { ...prev };
                        delete n[`sfx_dur_${selectedSfx.id}`];
                        return n;
                      });
                      if (Number.isFinite(val)) {
                        update_sfx_clip(selectedSfx.id, {
                          duration: Math.max(
                            0.15,
                            Math.min(Math.max(0.15, sfxSourceDur - sfxTrimStart), val),
                          ),
                        });
                      }
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') e.currentTarget.blur();
                    }}
                    className="w-full bg-[#12161f] border border-[#272f40] rounded-lg px-2 py-1.5 text-xs font-mono text-slate-200 outline-none focus:border-emerald-400"
                  />
                </div>
              </div>

              <div className="space-y-1 pt-0.5">
                <div className="flex justify-between text-[10px] text-slate-400 font-mono tabular-nums">
                  <span>
                    Slice: {sfxTrimStart.toFixed(1)}s →{' '}
                    {(sfxTrimStart + selectedSfx.duration).toFixed(1)}s of{' '}
                    {sfxSourceDur.toFixed(1)}s
                  </span>
                  {(sfxTrimStart > 0.02 ||
                    Math.abs(selectedSfx.duration - sfxSourceDur) > 0.05) && (
                    <button
                      type="button"
                      onClick={() =>
                        update_sfx_clip(selectedSfx.id, {
                          trimStart: 0,
                          duration: sfxSourceDur,
                        })
                      }
                      className="text-emerald-300 hover:underline font-sans cursor-pointer"
                    >
                      Reset Trim
                    </button>
                  )}
                </div>
                <input
                  type="range"
                  min={0.15}
                  max={Math.max(0.2, Number((sfxSourceDur - sfxTrimStart).toFixed(2)))}
                  step={0.05}
                  value={Math.min(
                    Math.max(0.15, selectedSfx.duration),
                    Math.max(0.2, sfxSourceDur - sfxTrimStart),
                  )}
                  onChange={(e) =>
                    update_sfx_clip(selectedSfx.id, {
                      duration: Number(e.target.value),
                    })
                  }
                  aria-label="Trimmed SFX duration"
                  className="w-full accent-emerald-400"
                />
              </div>
            </div>
          )}

          {/* Split / 2-Panel Multi-Source Layout */}
          <div
            className={`p-3 rounded-xl bg-[#1c212d] border space-y-2.5 ${
              isSplitEnabled || editingSplitPanel ? 'border-cyan-400/40' : 'border-[#272f40]'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-cyan-300 flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5" />
                Split / 2-Panel
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={project.tracks.clips.length === 0}
                  onClick={() => {
                    if (isSplitEnabled) {
                      setEditingSplitPanel(null);
                      set_split_screen(null);
                    } else {
                      set_split_screen({
                        enabled: true,
                        mode: splitScreen?.mode ?? 'vertical_stack',
                        topRatio: splitScreen?.topRatio ?? 0.5,
                        topCrop: resolvedTopPanel.crop,
                        bottomCrop: resolvedBottomPanel.crop,
                        topPanel: resolvedTopPanel,
                        bottomPanel: resolvedBottomPanel,
                      });
                    }
                  }}
                  className={`px-2 py-0.5 rounded-md text-[11px] font-semibold border transition disabled:opacity-40 cursor-pointer ${
                    isSplitEnabled
                      ? 'bg-cyan-400 text-slate-950 border-cyan-300'
                      : 'bg-[#12161f] text-slate-300 border-[#272f40] hover:bg-[#171c28]'
                  }`}
                >
                  {isSplitEnabled ? 'ON' : 'OFF'}
                </button>
              </div>
            </div>

            <div className="flex items-center gap-1.5">
              <input
                ref={secondaryUploadRef}
                type="file"
                accept="video/*"
                className="hidden"
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  e.target.value = '';
                  if (!file) return;
                  setIsUploadingSecondary(true);
                  await uploadSecondaryVideo(file);
                  setIsUploadingSecondary(false);
                }}
              />
              <button
                type="button"
                disabled={isUploadingSecondary}
                onClick={() => secondaryUploadRef.current?.click()}
                className="flex-1 py-1.5 px-2 rounded-lg text-[11px] font-medium bg-[#12161f] hover:bg-[#171c28] border border-[#272f40] text-cyan-200 flex items-center justify-center gap-1.5 disabled:opacity-40 cursor-pointer"
              >
                {isUploadingSecondary ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  <Upload className="w-3 h-3" />
                )}
                {isUploadingSecondary ? 'Uploading...' : 'Add 2nd Video'}
              </button>
              <button
                type="button"
                disabled={!isSplitEnabled}
                onClick={() => swap_split_panels()}
                title="Swap Top & Bottom Panels"
                className="py-1.5 px-2 rounded-lg text-[11px] bg-[#12161f] hover:bg-[#171c28] border border-[#272f40] text-slate-300 flex items-center gap-1 disabled:opacity-40 cursor-pointer"
              >
                <ArrowUpDown className="w-3 h-3" />
                Swap
              </button>
            </div>

            {secondaryVideos.length > 0 && (
              <div className="space-y-1">
                {secondaryVideos.map((sv) => (
                  <div
                    key={sv.id}
                    className="flex items-center justify-between gap-2 px-2 py-1 rounded-lg bg-[#12161f] border border-[#272f40] text-[11px]"
                  >
                    <span className="truncate text-slate-200" title={sv.name}>
                      {sv.name} ({sv.duration.toFixed(1)}s)
                    </span>
                    <button
                      type="button"
                      onClick={() => remove_secondary_video(sv.id)}
                      className="text-slate-400 hover:text-rose-400 cursor-pointer shrink-0"
                      title="Remove secondary video"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}

            {isSplitEnabled && (
              <div className="space-y-2.5 pt-1 border-t border-[#272f40]">
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] text-slate-300">
                    <span>Split Ratio (Top / Bottom)</span>
                    <span className="font-mono text-cyan-300 tabular-nums">
                      {Math.round((splitScreen?.topRatio ?? 0.5) * 100)}% /{' '}
                      {Math.round((1 - (splitScreen?.topRatio ?? 0.5)) * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={25}
                    max={75}
                    value={Math.round((splitScreen?.topRatio ?? 0.5) * 100)}
                    onChange={(e) => {
                      const ratio = Number(e.target.value) / 100;
                      if (!splitScreen) return;
                      set_split_screen({ ...splitScreen, topRatio: ratio });
                    }}
                    className="w-full accent-cyan-400 cursor-pointer"
                  />
                </div>

                {(['top', 'bottom'] as const).map((panelKey) => {
                  const panel = panelKey === 'top' ? resolvedTopPanel : resolvedBottomPanel;
                  const isEditingThis = editingSplitPanel === panelKey;
                  const fitMode = panel.crop?.fitMode === 'contain' ? 'contain' : 'cover';
                  return (
                    <div
                      key={panelKey}
                      className={`p-2 rounded-lg bg-[#12161f] border space-y-2 ${
                        isEditingThis ? 'border-cyan-400/60' : 'border-[#272f40]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-200">
                          {panelKey === 'top' ? 'Top Panel' : 'Bottom Panel'}
                          {panel.label ? ` · ${panel.label}` : ''}
                        </span>
                        <button
                          type="button"
                          onClick={() =>
                            update_split_panel(panelKey, {
                              cropEnabled: !panel.cropEnabled,
                              crop: !panel.cropEnabled
                                ? panel.crop
                                : { x: 0, y: 0, w: 1, h: 1, fitMode: panel.crop.fitMode ?? 'contain' },
                            })
                          }
                          className={`px-2 py-0.5 rounded text-[10px] font-semibold border cursor-pointer ${
                            panel.cropEnabled
                              ? 'bg-amber-400/20 text-amber-300 border-amber-400/40'
                              : 'bg-[#1c212d] text-slate-400 border-[#272f40]'
                          }`}
                        >
                          Crop {panel.cropEnabled ? 'ON' : 'OFF'}
                        </button>
                      </div>

                      <select
                        value={panel.sourceId}
                        onChange={(e) =>
                          update_split_panel(panelKey, { sourceId: e.target.value })
                        }
                        className="w-full bg-[#1c212d] border border-[#272f40] rounded-lg px-2 py-1 text-[11px] text-slate-200 outline-none focus:border-cyan-400"
                      >
                        <option value="primary">Original Video</option>
                        {secondaryVideos.map((sv) => (
                          <option key={sv.id} value={sv.id}>
                            2nd: {sv.name}
                          </option>
                        ))}
                      </select>

                      <div className="grid grid-cols-2 gap-1.5">
                        <button
                          type="button"
                          onClick={() =>
                            update_split_panel(panelKey, {
                              crop: {
                                fitMode: fitMode === 'cover' ? 'contain' : 'cover',
                              },
                            })
                          }
                          className="py-1 px-2 rounded-md text-[11px] bg-[#1c212d] hover:bg-[#242b3b] border border-[#272f40] text-slate-200 flex items-center justify-center gap-1 cursor-pointer"
                        >
                          {fitMode === 'cover' ? (
                            <Maximize2 className="w-3 h-3 text-cyan-300" />
                          ) : (
                            <Minimize2 className="w-3 h-3 text-slate-300" />
                          )}
                          {fitMode === 'cover' ? 'Fill / Cover' : 'Fit / Contain'}
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            setEditingSplitPanel(isEditingThis ? null : panelKey)
                          }
                          className={`py-1 px-2 rounded-md text-[11px] font-medium border flex items-center justify-center gap-1 cursor-pointer ${
                            isEditingThis
                              ? 'bg-cyan-400 text-slate-950 border-cyan-300 font-semibold'
                              : 'bg-[#1c212d] hover:bg-[#242b3b] border-[#272f40] text-amber-200'
                          }`}
                        >
                          <Crop className="w-3 h-3" />
                          {isEditingThis
                            ? 'Done Editing'
                            : panelKey === 'top'
                              ? 'Edit Top Crop'
                              : 'Edit Bottom Crop'}
                        </button>
                      </div>

                      {panel.sourceId !== 'primary' && (
                        <div className="flex items-center gap-2 pt-0.5">
                          <button
                            type="button"
                            onClick={() =>
                              update_split_panel(panelKey, {
                                volume: panel.volume > 0.01 ? 0 : 1,
                              })
                            }
                            className="p-1 rounded bg-[#1c212d] border border-[#272f40] text-slate-300 hover:text-white cursor-pointer"
                            title={panel.volume > 0.01 ? 'Mute 2nd video' : 'Unmute 2nd video'}
                          >
                            {panel.volume > 0.01 ? (
                              <Volume2 className="w-3.5 h-3.5 text-cyan-300" />
                            ) : (
                              <VolumeX className="w-3.5 h-3.5 text-slate-500" />
                            )}
                          </button>
                          <input
                            type="range"
                            min={0}
                            max={100}
                            value={Math.round(Math.min(1, Math.max(0, panel.volume)) * 100)}
                            onChange={(e) =>
                              update_split_panel(panelKey, {
                                volume: Number(e.target.value) / 100,
                              })
                            }
                            className="flex-1 accent-cyan-400 cursor-pointer"
                          />
                          <span className="text-[10px] font-mono text-slate-400 w-8 text-right tabular-nums">
                            {Math.round(Math.min(1, Math.max(0, panel.volume)) * 100)}%
                          </span>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Video Crop Framing */}
          <div
            className={`p-3 rounded-xl bg-[#1c212d] border space-y-2.5 ${
              isCropMode || hasActiveCrop ? 'border-amber-400/35' : 'border-[#272f40]'
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-amber-300 flex items-center gap-1.5">
                <Crop className="w-3.5 h-3.5" />
                Video Crop Framing
              </span>
              {hasActiveCrop && (
                <button
                  type="button"
                  onClick={() => reset_video_crop()}
                  className="text-[11px] text-slate-400 hover:text-slate-200 underline cursor-pointer"
                >
                  Reset
                </button>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={project.tracks.clips.length === 0}
                onClick={() => setIsCropMode(!isCropMode)}
                className={`py-1.5 px-2.5 rounded-lg text-xs font-medium border flex items-center justify-center gap-1.5 transition disabled:opacity-40 cursor-pointer ${
                  isCropMode
                    ? 'bg-amber-400 text-slate-950 border-amber-300 font-semibold'
                    : 'bg-[#12161f] hover:bg-[#171c28] text-amber-200 border-[#272f40]'
                }`}
              >
                <Crop className="w-3.5 h-3.5" />
                {isCropMode ? 'Done Cropping' : 'Drag Crop Box'}
              </button>
              <button
                type="button"
                disabled={!hasActiveCrop}
                onClick={() => reset_video_crop()}
                className="py-1.5 px-2.5 rounded-lg text-xs bg-[#12161f] hover:bg-[#171c28] disabled:opacity-40 border border-[#272f40] text-slate-300 cursor-pointer"
              >
                Full Frame
              </button>
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              {[
                { label: 'Top-Left Cam', rect: { x: 0.0, y: 0.0, w: 0.36, h: 0.42 } },
                { label: 'Center Focus', rect: { x: 0.2, y: 0.05, w: 0.6, h: 0.9 } },
                { label: 'Top-Right Cam', rect: { x: 0.64, y: 0.0, w: 0.36, h: 0.42 } },
              ].map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  disabled={project.tracks.clips.length === 0}
                  onClick={() => set_video_crop(preset.rect)}
                  className="py-1.5 px-1 rounded-lg text-[11px] bg-[#12161f] hover:bg-[#171c28] disabled:opacity-40 border border-[#272f40] text-slate-300 cursor-pointer"
                >
                  {preset.label}
                </button>
              ))}
            </div>

            <div className="grid grid-cols-4 gap-1.5 text-[11px] font-mono text-slate-400 text-center tabular-nums">
              <div className="bg-[#12161f] border border-[#272f40] rounded-lg py-1">
                X {Math.round(activeCrop.x * 100)}%
              </div>
              <div className="bg-[#12161f] border border-[#272f40] rounded-lg py-1">
                Y {Math.round(activeCrop.y * 100)}%
              </div>
              <div className="bg-[#12161f] border border-[#272f40] rounded-lg py-1">
                W {Math.round(activeCrop.w * 100)}%
              </div>
              <div className="bg-[#12161f] border border-[#272f40] rounded-lg py-1">
                H {Math.round(activeCrop.h * 100)}%
              </div>
            </div>

            {hasActiveCrop && (
              <div className="pt-1 border-t border-[#272f40] space-y-2">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-slate-300 font-medium">
                    {activeCrop.start != null && activeCrop.end != null
                      ? `Timed Crop (${activeCrop.start.toFixed(1)}s – ${activeCrop.end.toFixed(1)}s)`
                      : 'Duration: Entire Clip'}
                  </span>
                  {activeCrop.start != null && activeCrop.end != null ? (
                    <button
                      type="button"
                      onClick={() =>
                        set_video_crop({
                          x: activeCrop.x,
                          y: activeCrop.y,
                          w: activeCrop.w,
                          h: activeCrop.h,
                        })
                      }
                      className="text-amber-300 hover:underline cursor-pointer"
                    >
                      Make Whole Clip
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => {
                        const ph = project.workspaceState.playheadPosition;
                        set_video_crop({
                          x: activeCrop.x,
                          y: activeCrop.y,
                          w: activeCrop.w,
                          h: activeCrop.h,
                          start: Number(ph.toFixed(1)),
                          end: Number((ph + 3.5).toFixed(1)),
                        });
                      }}
                      className="text-amber-300 hover:underline cursor-pointer"
                    >
                      Only 3.5s Here
                    </button>
                  )}
                </div>

                {activeCrop.start != null && activeCrop.end != null && (
                  <div className="grid grid-cols-2 gap-2">
                    <div className="space-y-0.5">
                      <label className="text-[10px] text-slate-400">Start (s)</label>
                      <input
                        type="number"
                        step="0.1"
                        min="0"
                        value={numDrafts.crop_start ?? String(activeCrop.start)}
                        onChange={(e) =>
                          setNumDrafts((prev) => ({
                            ...prev,
                            crop_start: e.target.value,
                          }))
                        }
                        onBlur={(e) => {
                          const val = parseFloat(e.target.value);
                          setNumDrafts((prev) => {
                            const n = { ...prev };
                            delete n.crop_start;
                            return n;
                          });
                          if (!Number.isFinite(val)) return;
                          const s = Math.max(0, val);
                          set_video_crop({
                            ...activeCrop,
                            start: s,
                            end: Math.max(s + 0.5, activeCrop.end ?? s + 3.0),
                          });
                        }}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') e.currentTarget.blur();
                        }}
                        className="w-full bg-[#12161f] border border-[#272f40] rounded-lg px-2 py-1 text-xs font-mono text-slate-200 outline-none focus:border-amber-400"
                      />
                    </div>
                    <div className="space-y-0.5">
                      <label className="text-[10px] text-slate-400">End (s)</label>
                      <input
                        type="number"
                        step="0.1"
                        min="0.5"
                        value={numDrafts.crop_end ?? String(activeCrop.end)}
                        onChange={(e) =>
                          setNumDrafts((prev) => ({
                            ...prev,
                            crop_end: e.target.value,
                          }))
                        }
                        onBlur={(e) => {
                          const val = parseFloat(e.target.value);
                          setNumDrafts((prev) => {
                            const n = { ...prev };
                            delete n.crop_end;
                            return n;
                          });
                          if (!Number.isFinite(val)) return;
                          const s = activeCrop.start ?? 0;
                          const en = Math.max(s + 0.5, val);
                          set_video_crop({
                            ...activeCrop,
                            start: s,
                            end: en,
                          });
                        }}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') e.currentTarget.blur();
                        }}
                        className="w-full bg-[#12161f] border border-[#272f40] rounded-lg px-2 py-1 text-xs font-mono text-slate-200 outline-none focus:border-amber-400"
                      />
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* On-Screen Overlay (LACY / Custom Watermark) */}
          <div className="p-3 rounded-xl bg-[#1c212d] border border-[#272f40] space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-violet-300">
                On-Screen Overlay (LACY)
              </span>
              {project.workspaceState.overlayText && (
                <button
                  type="button"
                  onClick={() => {
                    setOverlayTextDraft(null);
                    setOverlayText(null);
                  }}
                  className="text-[11px] text-slate-400 hover:text-slate-200 underline cursor-pointer"
                >
                  Clear
                </button>
              )}
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-slate-300">Overlay Text</label>
              <input
                type="text"
                value={overlayTextDraft ?? project.workspaceState.overlayText ?? ''}
                onChange={(e) => {
                  const val = e.target.value;
                  setOverlayTextDraft(val);
                  setOverlayText(val.length > 0 ? val : null);
                }}
                onBlur={(e) => {
                  const cleaned = e.target.value.trim();
                  setOverlayTextDraft(null);
                  setOverlayText(cleaned || null);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') e.currentTarget.blur();
                }}
                placeholder="e.g. LACY"
                className="w-full bg-[#12161f] border border-[#272f40] focus:border-violet-400/70 rounded-lg px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 outline-none"
              />
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-slate-300">Location</label>
              <div className="grid grid-cols-3 gap-1.5">
                {(
                  [
                    { id: 'top-left', label: 'Top Left' },
                    { id: 'top-center', label: 'Top Mid' },
                    { id: 'top-right', label: 'Top Right' },
                    { id: 'bottom-left', label: 'Bot Left' },
                    { id: 'bottom-center', label: 'Bot Mid' },
                    { id: 'bottom-right', label: 'Bot Right' },
                  ] as Array<{ id: OverlayPosition; label: string }>
                ).map((loc) => (
                  <button
                    key={loc.id}
                    type="button"
                    onClick={() => updateOverlayStyle({ position: loc.id })}
                    className={`py-1.5 px-1 rounded-lg text-[11px] border transition cursor-pointer ${
                      overlayStyle.position === loc.id
                        ? 'bg-violet-500 text-white border-violet-400 font-semibold'
                        : 'bg-[#12161f] border-[#272f40] text-slate-300 hover:border-[#333c4e]'
                    }`}
                  >
                    {loc.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div className="space-y-1">
                <label className="text-[11px] text-slate-300">Text Color</label>
                <div className="flex items-center gap-2 bg-[#12161f] border border-[#272f40] rounded-lg p-1.5">
                  <input
                    type="color"
                    value={overlayStyle.textColor}
                    onChange={(e) => updateOverlayStyle({ textColor: e.target.value })}
                    className="w-5 h-5 rounded bg-transparent cursor-pointer"
                  />
                  <span className="text-[11px] font-mono text-slate-300 truncate">
                    {overlayStyle.textColor}
                  </span>
                </div>
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-slate-300">Box Color</label>
                <div className="flex items-center gap-2 bg-[#12161f] border border-[#272f40] rounded-lg p-1.5">
                  <input
                    type="color"
                    value={overlayStyle.backgroundColor}
                    onChange={(e) => updateOverlayStyle({ backgroundColor: e.target.value })}
                    className="w-5 h-5 rounded bg-transparent cursor-pointer"
                  />
                  <span className="text-[11px] font-mono text-slate-300 truncate">
                    {overlayStyle.backgroundColor}
                  </span>
                </div>
              </div>
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-[11px]">
                <span className="text-slate-300">Overlay Size</span>
                <span className="font-mono text-violet-300 tabular-nums">
                  {overlayStyle.fontSize}px
                </span>
              </div>
              <input
                type="range"
                min={14}
                max={56}
                value={overlayStyle.fontSize}
                onChange={(e) =>
                  updateOverlayStyle({ fontSize: Number(e.target.value) })
                }
                className="w-full accent-violet-400"
              />
            </div>

            <label className="flex items-center justify-between p-2.5 rounded-lg bg-[#12161f] border border-[#272f40] cursor-pointer">
              <span className="text-xs text-slate-200">Show Background Box</span>
              <input
                type="checkbox"
                checked={overlayStyle.showBackground}
                onChange={(e) =>
                  updateOverlayStyle({ showBackground: e.target.checked })
                }
                className="accent-violet-400 w-4 h-4"
              />
            </label>
          </div>

          {/* Caption Presets & Typography Card */}
          <div className="p-3 rounded-xl bg-[#1c212d] border border-[#272f40] space-y-3">
            <div className="space-y-2">
              <label className="text-xs font-semibold text-amber-300 block">
                Caption Style
              </label>
              <div className="grid grid-cols-2 gap-2">
                {presets.map((p) => {
                  const active = style.preset === p.id;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => change_caption_style({ preset: p.id })}
                      className={`p-2.5 rounded-xl border text-left transition cursor-pointer ${
                        active
                          ? 'border-amber-400 bg-amber-400/15'
                          : 'border-[#272f40] bg-[#12161f] hover:border-[#333c4e]'
                      }`}
                    >
                      <div className="text-xs font-semibold text-slate-100">{p.label}</div>
                      <div className="text-[11px] text-slate-400 mt-0.5 leading-snug">
                        {p.desc}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-1">
              <label className="text-[11px] font-medium text-slate-300">Font Family</label>
              <select
                value={style.fontFamily}
                onChange={(e) => change_caption_style({ font_family: e.target.value })}
                className="w-full bg-[#12161f] border border-[#272f40] rounded-lg px-2.5 py-1.5 text-xs text-slate-100 outline-none cursor-pointer"
              >
                <option value="Inter">Inter</option>
                <option value="Montserrat">Montserrat</option>
                <option value="Impact">Impact</option>
                <option value="Poppins">Poppins</option>
                <option value="Arial">Arial</option>
              </select>
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-slate-300 font-medium">Font Size</span>
                <span className="font-mono text-amber-300 tabular-nums">{style.fontSize}px</span>
              </div>
              <input
                type="range"
                min={16}
                max={48}
                value={style.fontSize}
                onChange={(e) =>
                  change_caption_style({ font_size: Number(e.target.value) })
                }
                className="w-full accent-amber-400"
              />
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div className="space-y-1">
                <label className="text-[11px] text-slate-300">Text Color</label>
                <div className="flex items-center gap-2 bg-[#12161f] border border-[#272f40] rounded-lg p-1.5">
                  <input
                    type="color"
                    value={style.textColor}
                    onChange={(e) =>
                      change_caption_style({ text_color: e.target.value })
                    }
                    className="w-5 h-5 rounded bg-transparent cursor-pointer"
                  />
                  <span className="text-[11px] font-mono text-slate-300 truncate">
                    {style.textColor}
                  </span>
                </div>
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-slate-300">Highlight Color</label>
                <div className="flex items-center gap-2 bg-[#12161f] border border-[#272f40] rounded-lg p-1.5">
                  <input
                    type="color"
                    value={style.highlightColor}
                    onChange={(e) =>
                      change_caption_style({ highlight_color: e.target.value })
                    }
                    className="w-5 h-5 rounded bg-transparent cursor-pointer"
                  />
                  <span className="text-[11px] font-mono text-slate-300 truncate">
                    {style.highlightColor}
                  </span>
                </div>
              </div>
            </div>

            <div className="space-y-1">
              <div className="flex items-center justify-between">
                <label className="text-[11px] font-medium text-slate-300">
                  Position
                  {(style.posX != null || style.posY != null) && (
                    <span className="ml-1.5 text-[10px] text-amber-300 font-mono">
                      (Dragged)
                    </span>
                  )}
                </label>
                {(style.posX != null || style.posY != null) && (
                  <button
                    type="button"
                    onClick={() =>
                      change_caption_style({
                        position: style.position,
                        pos_x: null,
                        pos_y: null,
                      })
                    }
                    className="text-[10px] text-amber-300 hover:underline cursor-pointer"
                  >
                    Reset Pos
                  </button>
                )}
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                {positions.map((pos) => (
                  <button
                    key={pos}
                    type="button"
                    onClick={() =>
                      change_caption_style({ position: pos, pos_x: null, pos_y: null })
                    }
                    className={`py-1.5 rounded-lg text-xs capitalize border transition cursor-pointer ${
                      style.position === pos &&
                      style.posX == null &&
                      style.posY == null
                        ? 'bg-amber-400 text-slate-950 border-amber-400 font-semibold'
                        : 'bg-[#12161f] border-[#272f40] text-slate-300 hover:border-[#333c4e]'
                    }`}
                  >
                    {pos}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-[11px]">
                <span className="text-slate-300 font-medium">Words / Line</span>
                <span className="font-mono text-amber-300 tabular-nums">
                  {style.maxWordsPerLine ?? 4}
                </span>
              </div>
              <div className="grid grid-cols-5 gap-1.5">
                {[2, 3, 4, 5, 6].map((cnt) => (
                  <button
                    key={cnt}
                    type="button"
                    onClick={() => change_caption_style({ max_words_per_line: cnt })}
                    className={`py-1 rounded-lg text-xs border transition cursor-pointer ${
                      (style.maxWordsPerLine ?? 4) === cnt
                        ? 'bg-amber-400 text-slate-950 border-amber-400 font-semibold'
                        : 'bg-[#12161f] border-[#272f40] text-slate-300 hover:border-[#333c4e]'
                    }`}
                  >
                    {cnt}
                  </button>
                ))}
              </div>
            </div>

            <label className="flex items-center justify-between p-2.5 rounded-lg bg-[#12161f] border border-[#272f40] cursor-pointer">
              <span className="text-xs font-medium text-slate-200">Bold Text</span>
              <input
                type="checkbox"
                checked={style.isBold}
                onChange={(e) => change_caption_style({ is_bold: e.target.checked })}
                className="accent-amber-400 w-4 h-4"
              />
            </label>
          </div>
        </div>
      )}
    </aside>
  );
};
