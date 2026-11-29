import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowUpRight,
  Circle,
  Crop,
  Highlighter,
  Minus,
  MousePointer,
  Pause,
  PenTool,
  Play,
  SkipBack,
  SkipForward,
  Sparkles,
  Square,
  Volume2,
  VolumeX,
  ZoomIn,
  ZoomOut,
  Zap,
} from 'lucide-react';
import { DEFAULT_OVERLAY_STYLE, useEditorStore } from '../store/useEditorStore';
import { computePanelCropStyles, resolveCanvasDimensions } from '../utils/canvasGeometry';
import type {
  AudioEditItem,
  ClipItem,
  DrawingItem,
  DrawingPoint,
  DrawingTool,
  OverlayPosition,
  VideoCropRect,
  ZoomEffectItem,
} from '../types/editor';

const NAMED_COLOR_TO_HEX: Record<string, string> = {
  black: '#000000',
  white: '#FFFFFF',
  yellow: '#FACC15',
  gold: '#FACC15',
  red: '#EF4444',
  crimson: '#DC2626',
  blue: '#38BDF8',
  sky: '#38BDF8',
  navy: '#1E3A8A',
  green: '#22C55E',
  lime: '#84CC16',
  emerald: '#10B981',
  orange: '#F97316',
  amber: '#F59E0B',
  pink: '#EC4899',
  rose: '#F43F5E',
  magenta: '#D946EF',
  purple: '#A855F7',
  violet: '#8B5CF6',
  cyan: '#06B6D4',
  teal: '#14B8A6',
  aqua: '#06B6D4',
  gray: '#94A3B8',
  grey: '#94A3B8',
  silver: '#CBD5E1',
  brown: '#92400E',
};

function normalizeHexColor(raw: string, fallback = '#FFFFFF'): string {
  const trimmed = (raw || '').trim();
  if (!trimmed) return fallback;
  const named = NAMED_COLOR_TO_HEX[trimmed.toLowerCase()];
  if (named) return named;
  const hex = trimmed.replace('#', '');
  if (/^[0-9a-fA-F]{3}$/.test(hex)) {
    return `#${hex[0]}${hex[0]}${hex[1]}${hex[1]}${hex[2]}${hex[2]}`.toUpperCase();
  }
  if (/^[0-9a-fA-F]{6}$/.test(hex)) {
    return `#${hex.toUpperCase()}`;
  }
  return fallback;
}

function isDarkHexColor(raw: string): boolean {
  const hex = normalizeHexColor(raw, '#FFFFFF').replace('#', '');
  const r = parseInt(hex.slice(0, 2), 16);
  const g = parseInt(hex.slice(2, 4), 16);
  const b = parseInt(hex.slice(4, 6), 16);
  if (Number.isNaN(r) || Number.isNaN(g) || Number.isNaN(b)) return false;
  const lum = 0.299 * r + 0.587 * g + 0.114 * b;
  return lum < 65;
}

function hexToRgba(hex: string, alpha: number): string {
  const cleaned = normalizeHexColor(hex, '#000000').replace('#', '');
  if (cleaned.length !== 6) return `rgba(0,0,0,${alpha})`;
  const r = parseInt(cleaned.slice(0, 2), 16);
  const g = parseInt(cleaned.slice(2, 4), 16);
  const b = parseInt(cleaned.slice(4, 6), 16);
  if (Number.isNaN(r) || Number.isNaN(g) || Number.isNaN(b)) {
    return `rgba(0,0,0,${alpha})`;
  }
  return `rgba(${r},${g},${b},${alpha})`;
}

const OVERLAY_POSITION_CLASSES: Record<OverlayPosition, string> = {
  'bottom-left': 'bottom-[3%] left-[3.5%]',
  'bottom-center': 'bottom-[3%] left-1/2 -translate-x-1/2',
  'bottom-right': 'bottom-[3%] right-[3.5%]',
  'top-left': 'top-[10%] left-[3.5%]',
  'top-center': 'top-[3.5%] left-1/2 -translate-x-1/2',
  'top-right': 'top-[3.5%] right-[3.5%]',
};

function formatClock(sec: number): string {
  const s = Math.max(0, sec);
  const mins = Math.floor(s / 60);
  const rem = (s % 60).toFixed(2).padStart(5, '0');
  return `${String(mins).padStart(2, '0')}:${rem}`;
}

function mapTimelineToSource(
  clips: ClipItem[],
  timelinePos: number,
): { clip: ClipItem; sourceTime: number; index: number } | null {
  if (clips.length === 0) return null;
  for (let i = 0; i < clips.length; i++) {
    const c = clips[i];
    const isLast = i === clips.length - 1;
    const endBoundary = isLast
      ? c.timelineStart + c.duration
      : clips[i + 1].timelineStart;
    const withinUpper = isLast
      ? timelinePos <= endBoundary + 0.001
      : timelinePos < endBoundary;
    if (timelinePos >= c.timelineStart && withinUpper) {
      const speed = Math.max(0.25, Math.min(4.0, c.speed ?? 1));
      const offset = Math.max(0, Math.min(c.duration, timelinePos - c.timelineStart));
      return { clip: c, sourceTime: c.sourceStart + offset * speed, index: i };
    }
  }
  const last = clips[clips.length - 1];
  return { clip: last, sourceTime: last.sourceEnd, index: clips.length - 1 };
}

function getVideoAudioGainAtTime(
  audioEdits: AudioEditItem[],
  tlPos: number,
): { gain: number; activeEdit: AudioEditItem | null } {
  for (let i = audioEdits.length - 1; i >= 0; i--) {
    const ae = audioEdits[i];
    if (tlPos >= ae.start && tlPos < ae.end) {
      const gain = ae.muted ? 0 : Math.max(0, Math.min(2, ae.volume ?? 1));
      return { gain, activeEdit: ae };
    }
  }
  for (let i = audioEdits.length - 1; i >= 0; i--) {
    const ae = audioEdits[i];
    if (tlPos >= ae.start && tlPos <= ae.end) {
      const gain = ae.muted ? 0 : Math.max(0, Math.min(2, ae.volume ?? 1));
      return { gain, activeEdit: ae };
    }
  }
  return { gain: 1, activeEdit: null };
}

function computeActiveZoom(
  zooms: ZoomEffectItem[],
  playhead: number,
): { scale: number; focusX: number; focusY: number } {
  for (let i = zooms.length - 1; i >= 0; i--) {
    const z = zooms[i];
    if (playhead >= z.start && playhead <= z.end) {
      if (z.kind === 'punch_in' || z.easing === 'instant') {
        return { scale: z.endScale, focusX: z.focusX, focusY: z.focusY };
      }
      const span = Math.max(0.05, z.end - z.start);
      const frac = Math.max(0, Math.min(1, (playhead - z.start) / span));
      const eased =
        z.easing === 'ease_in_out' ? 0.5 - 0.5 * Math.cos(Math.PI * frac) : frac;
      return {
        scale: z.startScale + (z.endScale - z.startScale) * eased,
        focusX: z.focusX,
        focusY: z.focusY,
      };
    }
  }
  return { scale: 1, focusX: 0.5, focusY: 0.5 };
}

function interpolateCropAtTime(crop: VideoCropRect, t: number): VideoCropRect {
  const rawKfs = crop.keyframes;
  if (!rawKfs || rawKfs.length < 2) {
    return crop;
  }
  let isSorted = true;
  for (let i = 1; i < rawKfs.length; i++) {
    if (rawKfs[i].t < rawKfs[i - 1].t) {
      isSorted = false;
      break;
    }
  }
  const kfs = isSorted ? rawKfs : [...rawKfs].sort((a, b) => a.t - b.t);
  if (t <= kfs[0].t) {
    const first = kfs[0];
    return { ...crop, x: first.x, y: first.y, w: first.w, h: first.h };
  }
  const last = kfs[kfs.length - 1];
  if (t >= last.t) {
    return { ...crop, x: last.x, y: last.y, w: last.w, h: last.h };
  }
  for (let i = 0; i < kfs.length - 1; i++) {
    const a = kfs[i];
    const b = kfs[i + 1];
    if (t >= a.t && t <= b.t) {
      const dt = b.t - a.t;
      const alpha = dt > 1e-4 ? (t - a.t) / dt : 0;
      return {
        ...crop,
        x: a.x + (b.x - a.x) * alpha,
        y: a.y + (b.y - a.y) * alpha,
        w: a.w + (b.w - a.w) * alpha,
        h: a.h + (b.h - a.h) * alpha,
      };
    }
  }
  return crop;
}

function interpolateDrawingPoints(d: DrawingItem, t: number): DrawingPoint[] {
  const rawKfs = d.keyframes;
  if (!rawKfs || rawKfs.length < 2) {
    return d.points;
  }
  let isSorted = true;
  for (let i = 1; i < rawKfs.length; i++) {
    if (rawKfs[i].t < rawKfs[i - 1].t) {
      isSorted = false;
      break;
    }
  }
  const kfs = isSorted ? rawKfs : [...rawKfs].sort((a, b) => a.t - b.t);
  if (t <= kfs[0].t) {
    return kfs[0].points.length > 0 ? kfs[0].points : d.points;
  }
  const last = kfs[kfs.length - 1];
  if (t >= last.t) {
    return last.points.length > 0 ? last.points : d.points;
  }
  for (let i = 0; i < kfs.length - 1; i++) {
    const a = kfs[i];
    const b = kfs[i + 1];
    if (t >= a.t && t <= b.t) {
      if (a.points.length !== b.points.length || a.points.length === 0) {
        return a.points.length > 0 ? a.points : d.points;
      }
      const dt = b.t - a.t;
      const alpha = dt > 1e-4 ? Math.max(0, Math.min(1, (t - a.t) / dt)) : 0;
      return a.points.map((pa, idx) => {
        const pb = b.points[idx];
        return {
          x: pa.x + (pb.x - pa.x) * alpha,
          y: pa.y + (pb.y - pa.y) * alpha,
        };
      });
    }
  }
  return d.points;
}

function renderSvgDrawing(
  key: string,
  tool: DrawingTool,
  points: DrawingPoint[],
  color: string,
  strokeWidth: number,
  opacity: number,
  isSelected = false,
  vbW = 1000,
  vbH = 1000,
) {
  if (points.length === 0) return null;
  const sw = Math.max(2, strokeWidth * 2.2);
  const p0 = { x: points[0].x * vbW, y: points[0].y * vbH };
  const last = points[points.length - 1];
  const p1 = { x: last.x * vbW, y: last.y * vbH };

  if (tool === 'freehand' || tool === 'highlight') {
    const ptsStr = points
      .map((pt) => `${(pt.x * vbW).toFixed(1)},${(pt.y * vbH).toFixed(1)}`)
      .join(' ');
    return (
      <polyline
        key={key}
        points={ptsStr}
        fill="none"
        stroke={color}
        strokeWidth={tool === 'highlight' ? Math.max(sw * 2.5, 28) : sw}
        strokeLinecap="round"
        strokeLinejoin="round"
        strokeOpacity={tool === 'highlight' ? Math.min(opacity, 0.45) : opacity}
        className={isSelected ? 'drop-shadow-[0_0_6px_rgba(255,255,255,0.9)]' : undefined}
      />
    );
  }

  if (tool === 'line') {
    return (
      <line
        key={key}
        x1={p0.x}
        y1={p0.y}
        x2={p1.x}
        y2={p1.y}
        stroke={color}
        strokeWidth={sw}
        strokeLinecap="round"
        strokeOpacity={opacity}
      />
    );
  }

  if (tool === 'arrow') {
    const dx = p1.x - p0.x;
    const dy = p1.y - p0.y;
    const len = Math.hypot(dx, dy) || 1;
    const headLen = Math.min(len * 0.45, Math.max(26, sw * 2.8));
    const headHalfW = headLen * 0.55;
    const ux = dx / len;
    const uy = dy / len;
    const baseX = p1.x - ux * headLen;
    const baseY = p1.y - uy * headLen;
    const leftX = baseX - uy * headHalfW;
    const leftY = baseY + ux * headHalfW;
    const rightX = baseX + uy * headHalfW;
    const rightY = baseY - ux * headHalfW;
    return (
      <g key={key} opacity={opacity}>
        <line
          x1={p0.x}
          y1={p0.y}
          x2={baseX}
          y2={baseY}
          stroke={color}
          strokeWidth={sw}
          strokeLinecap="round"
        />
        <polygon
          points={`${p1.x},${p1.y} ${leftX},${leftY} ${rightX},${rightY}`}
          fill={color}
        />
      </g>
    );
  }

  if (tool === 'circle') {
    const cx = (p0.x + p1.x) / 2;
    const cy = (p0.y + p1.y) / 2;
    const rx = Math.max(4, Math.abs(p1.x - p0.x) / 2);
    const ry = Math.max(4, Math.abs(p1.y - p0.y) / 2);
    return (
      <ellipse
        key={key}
        cx={cx}
        cy={cy}
        rx={rx}
        ry={ry}
        fill="none"
        stroke={color}
        strokeWidth={sw}
        strokeOpacity={opacity}
      />
    );
  }

  // rect
  return (
    <rect
      key={key}
      x={Math.min(p0.x, p1.x)}
      y={Math.min(p0.y, p1.y)}
      width={Math.max(8, Math.abs(p1.x - p0.x))}
      height={Math.max(8, Math.abs(p1.y - p0.y))}
      fill="none"
      stroke={color}
      strokeWidth={sw}
      strokeOpacity={opacity}
      rx={6}
    />
  );
}

export const CenterVideoPlayer: React.FC = () => {
  const project = useEditorStore((s) => s.project);
  const isPlaying = useEditorStore((s) => s.isPlaying);
  const setIsPlaying = useEditorStore((s) => s.setIsPlaying);
  const setPlayheadPosition = useEditorStore((s) => s.setPlayheadPosition);
  const activeDrawTool = useEditorStore((s) => s.activeDrawTool);
  const setActiveDrawTool = useEditorStore((s) => s.setActiveDrawTool);
  const drawColor = useEditorStore((s) => s.drawColor);
  const setDrawColor = useEditorStore((s) => s.setDrawColor);
  const drawStrokeWidth = useEditorStore((s) => s.drawStrokeWidth);
  const setDrawStrokeWidth = useEditorStore((s) => s.setDrawStrokeWidth);
  const isCropMode = useEditorStore((s) => s.isCropMode);
  const setIsCropMode = useEditorStore((s) => s.setIsCropMode);
  const editingSplitPanel = useEditorStore((s) => s.editingSplitPanel);
  const setEditingSplitPanel = useEditorStore((s) => s.setEditingSplitPanel);
  const set_video_crop = useEditorStore((s) => s.set_video_crop);
  const reset_video_crop = useEditorStore((s) => s.reset_video_crop);
  const update_split_panel = useEditorStore((s) => s.update_split_panel);
  const selectedDrawingId = useEditorStore((s) => s.selectedDrawingId);
  const add_drawing = useEditorStore((s) => s.add_drawing);
  const add_zoom_effect = useEditorStore((s) => s.add_zoom_effect);
  const change_caption_style = useEditorStore((s) => s.change_caption_style);
  const ingestYoutubeUrl = useEditorStore((s) => s.ingestYoutubeUrl);
  const isIngesting = useEditorStore((s) => s.isIngesting);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const bottomVideoRef = useRef<HTMLVideoElement | null>(null);
  const topAuxVideoRef = useRef<HTMLVideoElement | null>(null);
  const previewBoxRef = useRef<HTMLDivElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const cropContainerRef = useRef<HTMLDivElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastTickPlayheadRef = useRef<number>(0);
  const sfxAudiosRef = useRef<Map<string, HTMLAudioElement>>(new Map());
  const [isMuted, setIsMuted] = useState(false);
  const isMutedRef = useRef(isMuted);
  const [draftPoints, setDraftPoints] = useState<DrawingPoint[] | null>(null);
  const [draftCrop, setDraftCrop] = useState<VideoCropRect | null>(null);
  const [dragCaptionPos, setDragCaptionPos] = useState<{ x: number; y: number } | null>(null);
  const [previewDims, setPreviewDims] = useState<{ w: number; h: number }>({ w: 640, h: 360 });
  const [naturalDims, setNaturalDims] = useState<{ w: number; h: number }>({
    w: 16,
    h: 9,
  });
  const [secondaryDimsMap, setSecondaryDimsMap] = useState<
    Record<string, { w: number; h: number }>
  >({});

  useEffect(() => {
    const el = previewBoxRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const updateDims = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setPreviewDims({ w: rect.width, h: rect.height });
      }
    };
    updateDims();
    const ro = new ResizeObserver(updateDims);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const stopAllSfx = () => {
    for (const audio of sfxAudiosRef.current.values()) {
      audio.pause();
    }
    sfxAudiosRef.current.clear();
  };

  useEffect(() => {
    isMutedRef.current = isMuted;
    const sfxList = useEditorStore.getState().project.tracks.sfx ?? [];
    for (const [id, audio] of sfxAudiosRef.current.entries()) {
      const sc = sfxList.find((item) => item.id === id);
      audio.volume = isMuted ? 0 : Math.min(1, Math.max(0, sc?.volume ?? 0.85));
    }
  }, [isMuted]);

  useEffect(() => {
    return () => {
      for (const audio of sfxAudiosRef.current.values()) {
        audio.pause();
      }
      sfxAudiosRef.current.clear();
    };
  }, []);

  const clips = project.tracks.clips;
  const playhead = project.workspaceState.playheadPosition;
  const activeAudioState = useMemo(
    () => getVideoAudioGainAtTime(project.tracks.audioEdits ?? [], playhead),
    [project.tracks.audioEdits, playhead],
  );
  const effectiveVideoMuted = isMuted || activeAudioState.gain <= 0.001;

  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    v.muted = effectiveVideoMuted;
    v.volume = Math.min(1, Math.max(0, activeAudioState.gain));
  }, [
    effectiveVideoMuted,
    activeAudioState.gain,
    isCropMode,
    project.workspaceState.splitScreen?.enabled,
    project.sourceVideo.videoUrl,
  ]);
  const totalDuration = useMemo(
    () => clips.reduce((acc, c) => acc + c.duration, 0),
    [clips],
  );

  const activeMapping = useMemo(
    () => mapTimelineToSource(clips, playhead),
    [clips, playhead],
  );

  const currentSourceTime = activeMapping?.sourceTime ?? 0;

  // Sync <video> time and playbackRate when paused, scrubbed externally, or toggling crop view
  useEffect(() => {
    const activeSpeed = activeMapping
      ? Math.max(0.25, Math.min(4.0, activeMapping.clip.speed ?? 1))
      : 1.0;
    const syncRate = (el: HTMLVideoElement | null, targetRate: number) => {
      if (!el) return;
      if (Math.abs(el.playbackRate - targetRate) > 0.01) {
        el.playbackRate = targetRate;
      }
    };
    if (!isPlaying) {
      syncRate(videoRef.current, activeSpeed);
      syncRate(topAuxVideoRef.current, activeSpeed);
      syncRate(bottomVideoRef.current, activeSpeed);
    } else if (activeSpeed === 1.0) {
      syncRate(videoRef.current, 1.0);
      syncRate(topAuxVideoRef.current, 1.0);
      syncRate(bottomVideoRef.current, 1.0);
    }

    if (isPlaying) return;
    const video = videoRef.current;
    if (!video || !activeMapping) return;
    if (Math.abs(video.currentTime - activeMapping.sourceTime) > 0.08) {
      video.currentTime = activeMapping.sourceTime;
    }
    const ss = project.workspaceState.splitScreen;
    const topSrcId = ss?.topPanel?.sourceId ?? 'primary';
    const botSrcId = ss?.bottomPanel?.sourceId ?? 'primary';
    const syncAux = (el: HTMLVideoElement | null, srcId: string) => {
      if (!el) return;
      if (srcId === 'primary') {
        if (Math.abs(el.currentTime - activeMapping.sourceTime) > 0.08) {
          el.currentTime = activeMapping.sourceTime;
        }
      } else {
        const dur = Number.isFinite(el.duration) && el.duration > 0.2 ? el.duration : 10;
        const target = playhead % dur;
        if (Math.abs(el.currentTime - target) > 0.12) {
          el.currentTime = target;
        }
      }
    };
    syncAux(topAuxVideoRef.current, topSrcId);
    syncAux(bottomVideoRef.current, botSrcId);
  }, [activeMapping, isPlaying, isCropMode, editingSplitPanel, playhead, project.workspaceState.splitScreen]);

  // Play / Pause control + Virtual Playback Controller across edited EDL clips
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    if (!isPlaying || clips.length === 0) {
      video.pause();
      topAuxVideoRef.current?.pause();
      bottomVideoRef.current?.pause();
      stopAllSfx();
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      return;
    }

    const getEffectiveSfxDuration = (sc: { name: string; url: string; duration: number }) => {
      const urlLow = (sc.url || '').toLowerCase();
      const nameLow = (sc.name || '').toLowerCase();
      const isTts =
        urlLow.includes('/media/tts/') ||
        urlLow.includes('/tts_') ||
        nameLow.startsWith('tts:') ||
        nameLow.includes('intro hook tts') ||
        nameLow.includes('voiceover');
      if (isTts) return Math.max(0.15, sc.duration);
      let cap = 1.5;
      if (/(whoosh|whip|snap|swish|pop|ding|glitch|click|tick|transition|synth)/i.test(nameLow)) {
        cap = 1.2;
      } else if (/(laugh|laughter|chuckle|giggle|applause|cheer)/i.test(nameLow)) {
        cap = 2.0;
      }
      return Math.max(0.15, Math.min(sc.duration, cap));
    };

    const syncSfxAtTime = (headPos: number) => {
      const curSfx = useEditorStore.getState().project.tracks.sfx ?? [];
      const activeIds = new Set<string>();
      const muted = isMutedRef.current;
      for (const sc of curSfx) {
        const effDur = getEffectiveSfxDuration(sc);
        if (headPos >= sc.start && headPos < sc.start + effDur - 0.03) {
          activeIds.add(sc.id);
          const trimStart = Math.max(0, sc.trimStart ?? 0);
          const offset = trimStart + Math.max(0, headPos - sc.start);
          const urlLow = (sc.url || '').toLowerCase();
          const nameLow = (sc.name || '').toLowerCase();
          const isTts =
            urlLow.includes('/media/tts/') ||
            urlLow.includes('/tts_') ||
            nameLow.includes('voiceover') ||
            nameLow.includes('tts');
          const remaining = sc.start + effDur - headPos;
          const fadeScale = !isTts && effDur > 0.25 && remaining < 0.18 ? Math.max(0, remaining / 0.18) : 1;
          const targetVol = muted ? 0 : Math.min(1, Math.max(0, sc.volume * fadeScale));
          let audio = sfxAudiosRef.current.get(sc.id);
          if (!audio) {
            audio = new Audio(sc.url);
            audio.volume = targetVol;
            sfxAudiosRef.current.set(sc.id, audio);
            if (offset > 0.03 && audio.readyState < 1) {
              const pendingAudio = audio;
              pendingAudio.addEventListener(
                'loadedmetadata',
                () => {
                  if (sfxAudiosRef.current.get(sc.id) !== pendingAudio) return;
                  const store = useEditorStore.getState();
                  if (!store.isPlaying) {
                    pendingAudio.pause();
                    sfxAudiosRef.current.delete(sc.id);
                    return;
                  }
                  const liveHead = store.project.workspaceState.playheadPosition;
                  const liveSc =
                    (store.project.tracks.sfx ?? []).find((item) => item.id === sc.id) ?? sc;
                  const liveEffDur = getEffectiveSfxDuration(liveSc);
                  if (
                    liveHead < liveSc.start ||
                    liveHead >= liveSc.start + liveEffDur - 0.03
                  ) {
                    pendingAudio.pause();
                    sfxAudiosRef.current.delete(sc.id);
                    return;
                  }
                  const liveOffset =
                    Math.max(0, liveSc.trimStart ?? 0) + Math.max(0, liveHead - liveSc.start);
                  pendingAudio.currentTime = liveOffset;
                  pendingAudio.play().catch(() => {});
                },
                { once: true },
              );
            } else {
              audio.currentTime = offset;
              audio.play().catch(() => {});
            }
          } else {
            audio.volume = targetVol;
            if (audio.readyState >= 1 && Math.abs(audio.currentTime - offset) > 0.35) {
              audio.currentTime = offset;
            }
            if (audio.paused && audio.readyState >= 1) {
              audio.play().catch(() => {});
            }
          }
        }
      }
      for (const [id, audio] of sfxAudiosRef.current.entries()) {
        if (!activeIds.has(id)) {
          audio.pause();
          sfxAudiosRef.current.delete(id);
        }
      }
    };

    const syncVideoAudioAtTime = (headPos: number) => {
      const st = useEditorStore.getState();
      const { gain } = getVideoAudioGainAtTime(st.project.tracks.audioEdits ?? [], headPos);
      video.muted = isMutedRef.current || gain <= 0.001;
      video.volume = Math.min(1, Math.max(0, gain));
    };

    const startState = useEditorStore.getState();
    const startClips = startState.project.tracks.clips;
    let initHead = startState.project.workspaceState.playheadPosition;
    const startTotalDur = startClips.reduce((acc, c) => acc + c.duration, 0);
    const startMap = mapTimelineToSource(startClips, initHead);
    if (startMap) {
      video.playbackRate = Math.max(0.25, Math.min(4.0, startMap.clip.speed ?? 1));
      if (initHead >= startTotalDur - 0.05) {
        initHead = 0;
        setPlayheadPosition(0);
        video.currentTime = startClips[0].sourceStart;
      } else if (Math.abs(video.currentTime - startMap.sourceTime) > 0.15) {
        video.currentTime = startMap.sourceTime;
      }
    }
    syncVideoAudioAtTime(initHead);
    lastTickPlayheadRef.current = initHead;

    video.play().catch(() => {
      setIsPlaying(false);
    });
    const syncAuxPlay = (auxEl: HTMLVideoElement | null, srcId: string, vol: number) => {
      if (!auxEl) return;
      auxEl.playbackRate = video.playbackRate;
      if (srcId === 'primary') {
        auxEl.muted = true;
        if (Math.abs(auxEl.currentTime - video.currentTime) > 0.12) {
          auxEl.currentTime = video.currentTime;
        }
      } else {
        auxEl.muted = isMutedRef.current || vol <= 0.01;
        auxEl.volume = Math.min(1, Math.max(0, vol));
        const dur = Number.isFinite(auxEl.duration) && auxEl.duration > 0.2 ? auxEl.duration : 10;
        const target = initHead % dur;
        if (Math.abs(auxEl.currentTime - target) > 0.15) {
          auxEl.currentTime = target;
        }
      }
      auxEl.play().catch(() => {});
    };
    const initSplit = useEditorStore.getState().project.workspaceState.splitScreen;
    syncAuxPlay(
      topAuxVideoRef.current,
      initSplit?.topPanel?.sourceId ?? 'primary',
      initSplit?.topPanel?.volume ?? 0,
    );
    syncAuxPlay(
      bottomVideoRef.current,
      initSplit?.bottomPanel?.sourceId ?? 'primary',
      initSplit?.bottomPanel?.volume ?? 0,
    );

    const tick = () => {
      const v = videoRef.current;
      if (!v) return;
      const storeState = useEditorStore.getState();
      if (!storeState.isPlaying) return;

      if (v.seeking) {
        rafRef.current = requestAnimationFrame(tick);
        return;
      }

      const curSplit = storeState.project.workspaceState.splitScreen;
      const curHeadNow = storeState.project.workspaceState.playheadPosition;
      const syncAuxTick = (auxEl: HTMLVideoElement | null, srcId: string, vol: number) => {
        if (!auxEl) return;
        if (Math.abs(auxEl.playbackRate - v.playbackRate) > 0.01) {
          auxEl.playbackRate = v.playbackRate;
        }
        if (auxEl.paused && !v.paused) {
          auxEl.play().catch(() => {});
        }
        if (srcId === 'primary') {
          auxEl.muted = true;
          if (!auxEl.seeking && Math.abs(auxEl.currentTime - v.currentTime) > 0.15) {
            auxEl.currentTime = v.currentTime;
          }
        } else {
          auxEl.muted = isMutedRef.current || vol <= 0.01;
          auxEl.volume = Math.min(1, Math.max(0, vol));
          const dur = Number.isFinite(auxEl.duration) && auxEl.duration > 0.2 ? auxEl.duration : 10;
          const target = curHeadNow % dur;
          if (!auxEl.seeking && Math.abs(auxEl.currentTime - target) > 0.25) {
            auxEl.currentTime = target;
          }
        }
      };
      syncAuxTick(
        topAuxVideoRef.current,
        curSplit?.topPanel?.sourceId ?? 'primary',
        curSplit?.topPanel?.volume ?? 0,
      );
      syncAuxTick(
        bottomVideoRef.current,
        curSplit?.bottomPanel?.sourceId ?? 'primary',
        curSplit?.bottomPanel?.volume ?? 0,
      );

      const curClips = storeState.project.tracks.clips;
      const curHead = storeState.project.workspaceState.playheadPosition;
      const mapped = mapTimelineToSource(curClips, curHead);
      if (!mapped) {
        v.pause();
        stopAllSfx();
        storeState.setIsPlaying(false);
        return;
      }

      const { clip, index } = mapped;
      const clipSpeed = Math.max(0.25, Math.min(4.0, clip.speed ?? 1));
      if (Math.abs(v.playbackRate - clipSpeed) > 0.01) {
        v.playbackRate = clipSpeed;
      }
      const srcTime = v.currentTime;
      const externalSeek = Math.abs(curHead - lastTickPlayheadRef.current) > 0.15;

      // Recover if <video> is outside current clip bounds or playhead jumped externally (e.g. +/-2s)
      if (
        externalSeek ||
        srcTime < clip.sourceStart - 0.25 ||
        srcTime > clip.sourceEnd + 0.25 ||
        Math.abs(srcTime - mapped.sourceTime) > Math.max(0.45, 0.35 * clipSpeed)
      ) {
        v.currentTime = mapped.sourceTime;
        lastTickPlayheadRef.current = curHead;
        syncVideoAudioAtTime(curHead);
        syncSfxAtTime(curHead);
      } else if (v.ended || srcTime >= clip.sourceEnd - 0.03) {
        // Reached end of current virtual clip -> jump seamlessly to next clip or stop
        const nextClip = curClips[index + 1];
        if (nextClip) {
          const nextSpeed = Math.max(0.25, Math.min(4.0, nextClip.speed ?? 1));
          v.playbackRate = nextSpeed;
          if (topAuxVideoRef.current) topAuxVideoRef.current.playbackRate = nextSpeed;
          if (bottomVideoRef.current) bottomVideoRef.current.playbackRate = nextSpeed;
          v.currentTime = nextClip.sourceStart;
          if (v.paused) v.play().catch(() => {});
          lastTickPlayheadRef.current = nextClip.timelineStart;
          storeState.setPlayheadPosition(nextClip.timelineStart);
          syncVideoAudioAtTime(nextClip.timelineStart);
          syncSfxAtTime(nextClip.timelineStart);
        } else {
          v.pause();
          v.playbackRate = 1.0;
          if (topAuxVideoRef.current) topAuxVideoRef.current.playbackRate = 1.0;
          if (bottomVideoRef.current) bottomVideoRef.current.playbackRate = 1.0;
          stopAllSfx();
          const finalDur = curClips.reduce((acc, c) => acc + c.duration, 0);
          lastTickPlayheadRef.current = finalDur;
          storeState.setIsPlaying(false);
          storeState.setPlayheadPosition(finalDur);
          return;
        }
      } else {
        const newHead = Number(
          (
            clip.timelineStart +
            Math.max(0, srcTime - clip.sourceStart) / clipSpeed
          ).toFixed(3),
        );
        lastTickPlayheadRef.current = newHead;
        storeState.setPlayheadPosition(newHead);
        syncVideoAudioAtTime(newHead);
        syncSfxAtTime(newHead);
      }

      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      stopAllSfx();
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [isPlaying, isCropMode, project.sourceVideo.videoUrl, clips.length === 0]);

  // Active speech & commentary captions at current source time (rendered in separate non-overlapping lanes)
  const { activeSpeechCaption, activeCommentaryCaption } = useMemo(() => {
    const matches = project.tracks.captions.filter(
      (c) => currentSourceTime >= c.start && currentSourceTime <= c.end,
    );
    const isCommentary = (c: (typeof matches)[number]) =>
      c.kind === 'commentary' || c.captionKind === 'commentary';
    const speechMatches = matches.filter((c) => !isCommentary(c));
    const commentaryMatches = matches.filter(isCommentary);
    return {
      activeSpeechCaption:
        speechMatches.find((c) => c.captionKind === 'intro_hook') ??
        speechMatches[0] ??
        null,
      activeCommentaryCaption: commentaryMatches[0] ?? null,
    };
  }, [project.tracks.captions, currentSourceTime]);
  const activeCaption = activeSpeechCaption;

  const overlayText = project.workspaceState.overlayText?.trim() || '';
  const overlayStyle = project.workspaceState.overlayStyle ?? DEFAULT_OVERLAY_STYLE;
  const overlayPos = overlayStyle.position || 'bottom-left';
  const overlayIsBottom = overlayPos.startsWith('bottom');
  const targetRatio = project.workspaceState.targetAspectRatio;
  const savedCrop: VideoCropRect = project.workspaceState.crop ?? {
    x: 0,
    y: 0,
    w: 1,
    h: 1,
  };
  const hasActiveCrop = Boolean(
    project.workspaceState.crop &&
      (savedCrop.x > 0.005 ||
        savedCrop.y > 0.005 ||
        savedCrop.w < 0.99 ||
        savedCrop.h < 0.99 ||
        savedCrop.fitMode === 'cover' ||
        (savedCrop.keyframes?.length ?? 0) >= 2),
  );
  const isTimedCrop = Boolean(
    hasActiveCrop &&
      savedCrop.start != null &&
      savedCrop.end != null &&
      savedCrop.end > savedCrop.start,
  );
  const isCropActiveAtPlayhead =
    !isTimedCrop ||
    (playhead >= (savedCrop.start ?? 0) && playhead <= (savedCrop.end ?? totalDuration));

  const activeTimedCropItem = useMemo(() => {
    const list = project.workspaceState.timedCrops ?? [];
    for (let i = list.length - 1; i >= 0; i--) {
      const tc = list[i];
      if (
        tc.start != null &&
        tc.end != null &&
        tc.end > tc.start &&
        playhead >= tc.start &&
        playhead <= tc.end
      ) {
        return tc;
      }
    }
    return null;
  }, [project.workspaceState.timedCrops, playhead]);

  const hasActiveTimedCrop = Boolean(
    activeTimedCropItem || (isTimedCrop && isCropActiveAtPlayhead),
  );

  const rawPlaybackCrop: VideoCropRect = activeTimedCropItem
    ? activeTimedCropItem
    : hasActiveCrop && isCropActiveAtPlayhead
      ? savedCrop
      : { x: 0, y: 0, w: 1, h: 1, fitMode: 'contain' };
  const playbackCrop: VideoCropRect = interpolateCropAtTime(rawPlaybackCrop, playhead);
  const activeCrop = draftCrop ?? savedCrop;

  const splitScreen = project.workspaceState.splitScreen;
  const isSplitActive = Boolean(
    !hasActiveTimedCrop &&
      splitScreen?.enabled &&
      (splitScreen.start == null ||
        splitScreen.end == null ||
        (playhead >= splitScreen.start && playhead <= splitScreen.end)),
  );
  const splitTopRatio = Math.max(0.15, Math.min(0.85, splitScreen?.topRatio ?? 0.5));

  const targetAspectNum =
    targetRatio === '9:16' ? 9 / 16 : targetRatio === '1:1' ? 1 : 16 / 9;
  const effNatW =
    naturalDims.w > 16
      ? naturalDims.w
      : (project.sourceVideo.width && project.sourceVideo.width > 0
          ? project.sourceVideo.width
          : 16);
  const effNatH =
    naturalDims.h > 9
      ? naturalDims.h
      : (project.sourceVideo.height && project.sourceVideo.height > 0
          ? project.sourceVideo.height
          : 9);
  const natAspect = Math.max(1, effNatW) / Math.max(1, effNatH);
  const computeFitPct = (
    contentAspect: number,
    containerAspect = targetAspectNum,
    fitMode: 'contain' | 'cover' = 'contain',
  ) => {
    if (fitMode === 'cover') {
      if (contentAspect >= containerAspect) {
        return { wPct: (contentAspect / containerAspect) * 100, hPct: 100 };
      }
      return { wPct: 100, hPct: (containerAspect / contentAspect) * 100 };
    }
    if (contentAspect >= containerAspect) {
      return { wPct: 100, hPct: (containerAspect / contentAspect) * 100 };
    }
    return { wPct: (contentAspect / containerAspect) * 100, hPct: 100 };
  };
  const uncropFit = computeFitPct(natAspect, targetAspectNum, 'contain');
  const clampedPlaybackCrop: VideoCropRect = {
    x: Math.max(0, Math.min(0.95, playbackCrop.x)),
    y: Math.max(0, Math.min(0.95, playbackCrop.y)),
    w: Math.max(0.05, Math.min(1 - Math.max(0, Math.min(0.95, playbackCrop.x)), playbackCrop.w)),
    h: Math.max(0.05, Math.min(1 - Math.max(0, Math.min(0.95, playbackCrop.y)), playbackCrop.h)),
    fitMode:
      playbackCrop.fitMode === 'cover'
        ? 'cover'
        : playbackCrop.fitMode === 'contain'
          ? 'contain'
          : targetRatio === '9:16' && hasActiveCrop && isCropActiveAtPlayhead
            ? 'cover'
            : 'contain',
  };
  const singlePanelCropStyles = computePanelCropStyles(
    clampedPlaybackCrop,
    natAspect,
    targetAspectNum,
  );
  const splitTopPanel = splitScreen?.topPanel ?? {
    sourceId: 'primary',
    cropEnabled: Boolean(splitScreen?.topCrop),
    crop: splitScreen?.topCrop ?? { x: 0, y: 0, w: 1, h: 0.5, fitMode: 'cover' },
    volume: 1.0,
  };
  const splitBottomPanel = splitScreen?.bottomPanel ?? {
    sourceId: 'primary',
    cropEnabled: Boolean(splitScreen?.bottomCrop),
    crop: splitScreen?.bottomCrop ?? { x: 0, y: 0.5, w: 1, h: 0.5, fitMode: 'cover' },
    volume: 1.0,
  };
  const secondaryVideos = project.secondaryVideos ?? [];
  const resolvePanelSource = (sourceId: string) => {
    if (sourceId === 'primary') {
      return {
        url: project.sourceVideo.videoUrl,
        aspect: natAspect,
        isPrimary: true,
        duration: totalDuration,
      };
    }
    const sec = secondaryVideos.find((v) => v.id === sourceId);
    if (!sec) {
      return {
        url: project.sourceVideo.videoUrl,
        aspect: natAspect,
        isPrimary: true,
        duration: totalDuration,
      };
    }
    const dims = secondaryDimsMap[sec.id] ?? {
      w: sec.width && sec.width > 0 ? sec.width : 16,
      h: sec.height && sec.height > 0 ? sec.height : 9,
    };
    return {
      url: sec.mediaUrl,
      aspect: Math.max(1, dims.w) / Math.max(1, dims.h),
      isPrimary: false,
      duration: sec.duration > 0.2 ? sec.duration : 10,
    };
  };
  const topSourceInfo = resolvePanelSource(splitTopPanel.sourceId);
  const bottomSourceInfo = resolvePanelSource(splitBottomPanel.sourceId);
  const splitIsHoriz = splitScreen?.mode === 'horizontal';

  const splitTopCrop: VideoCropRect = splitTopPanel.cropEnabled
    ? splitTopPanel.crop
    : { x: 0, y: 0, w: 1, h: 1, fitMode: splitTopPanel.crop?.fitMode ?? 'contain' };
  const splitBottomCrop: VideoCropRect = splitBottomPanel.cropEnabled
    ? splitBottomPanel.crop
    : { x: 0, y: 0, w: 1, h: 1, fitMode: splitBottomPanel.crop?.fitMode ?? 'contain' };

  const splitTopPanelAspect = splitIsHoriz
    ? targetAspectNum * splitTopRatio
    : targetAspectNum / splitTopRatio;
  const splitBottomPanelAspect = splitIsHoriz
    ? targetAspectNum * Math.max(0.15, 1 - splitTopRatio)
    : targetAspectNum / Math.max(0.15, 1 - splitTopRatio);

  const splitTopCropStyles = computePanelCropStyles(
    interpolateCropAtTime(splitTopCrop, playhead),
    topSourceInfo.aspect,
    splitTopPanelAspect,
  );
  const splitBottomCropStyles = computePanelCropStyles(
    interpolateCropAtTime(splitBottomCrop, playhead),
    bottomSourceInfo.aspect,
    splitBottomPanelAspect,
  );

  const editingPanelObj =
    editingSplitPanel === 'top'
      ? splitTopPanel
      : editingSplitPanel === 'bottom'
        ? splitBottomPanel
        : null;
  const editingPanelSource =
    editingSplitPanel === 'top'
      ? topSourceInfo
      : editingSplitPanel === 'bottom'
        ? bottomSourceInfo
        : null;
  const editingPanelUncropFit = editingPanelSource
    ? computeFitPct(editingPanelSource.aspect, targetAspectNum, 'contain')
    : uncropFit;
  const editingPanelSavedCrop: VideoCropRect = editingPanelObj
    ? editingPanelObj.crop
    : { x: 0, y: 0, w: 1, h: 1, fitMode: 'cover' };
  const activeEditingPanelCrop = draftCrop ?? editingPanelSavedCrop;

  type CropHandleMode = 'move' | 'nw' | 'ne' | 'sw' | 'se' | 'n' | 's' | 'w' | 'e';

  const startCropDrag = (e: React.MouseEvent, mode: CropHandleMode) => {
    e.stopPropagation();
    e.preventDefault();
    const container = cropContainerRef.current;
    if (!container) return;
    const rect = container.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const startClientX = e.clientX;
    const startClientY = e.clientY;
    const orig = editingSplitPanel ? { ...editingPanelSavedCrop } : { ...savedCrop };
    let latest: VideoCropRect = { ...orig };
    const minSize = 0.1;

    const onMove = (ev: MouseEvent) => {
      const dx = (ev.clientX - startClientX) / rect.width;
      const dy = (ev.clientY - startClientY) / rect.height;

      let { x, y, w, h } = orig;
      if (mode === 'move') {
        x = Math.max(0, Math.min(1 - w, orig.x + dx));
        y = Math.max(0, Math.min(1 - h, orig.y + dy));
      } else {
        let left = orig.x;
        let top = orig.y;
        let right = orig.x + orig.w;
        let bottom = orig.y + orig.h;

        if (mode.includes('w')) {
          left = Math.max(0, Math.min(right - minSize, orig.x + dx));
        }
        if (mode.includes('e')) {
          right = Math.min(1, Math.max(left + minSize, orig.x + orig.w + dx));
        }
        if (mode.includes('n')) {
          top = Math.max(0, Math.min(bottom - minSize, orig.y + dy));
        }
        if (mode.includes('s')) {
          bottom = Math.min(1, Math.max(top + minSize, orig.y + orig.h + dy));
        }
        x = left;
        y = top;
        w = right - left;
        h = bottom - top;
      }

      latest = {
        x: Number(x.toFixed(4)),
        y: Number(y.toFixed(4)),
        w: Number(w.toFixed(4)),
        h: Number(h.toFixed(4)),
        ...(orig.fitMode ? { fitMode: orig.fitMode } : {}),
        ...(!editingSplitPanel && orig.start != null && orig.end != null
          ? { start: orig.start, end: orig.end }
          : {}),
      };
      setDraftCrop(latest);
    };

    const onUp = () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
      setDraftCrop(null);
      if (editingSplitPanel) {
        update_split_panel(editingSplitPanel, {
          cropEnabled: true,
          crop: { ...latest, fitMode: latest.fitMode ?? 'cover' },
        });
      } else {
        set_video_crop(latest);
      }
    };

    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  const activeZoom = useMemo(
    () => computeActiveZoom(project.tracks.zooms ?? [], playhead),
    [project.tracks.zooms, playhead],
  );

  const visibleDrawings = useMemo(
    () =>
      (project.tracks.drawings ?? []).filter(
        (d) => playhead >= d.start && playhead <= d.end,
      ),
    [project.tracks.drawings, playhead],
  );

  const getNormPoint = (clientX: number, clientY: number): DrawingPoint | null => {
    const svg = svgRef.current;
    if (!svg) return null;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    return {
      x: Math.max(0, Math.min(1, Number(((clientX - rect.left) / rect.width).toFixed(4)))),
      y: Math.max(0, Math.min(1, Number(((clientY - rect.top) / rect.height).toFixed(4)))),
    };
  };

  const handleQuickZoom = (kind: ZoomEffectItem['kind']) => {
    if (clips.length === 0) return;
    const endPos = Math.min(totalDuration, Math.max(playhead + 0.6, Math.min(totalDuration, playhead + 2.5)));
    if (endPos - playhead < 0.2) return;
    add_zoom_effect({
      start: playhead,
      end: endPos,
      kind,
      startScale: kind === 'zoom_out' ? 1.45 : 1.0,
      endScale: kind === 'zoom_out' ? 1.0 : 1.45,
      focusX: 0.5,
      focusY: 0.5,
      easing: kind === 'punch_in' ? 'instant' : 'ease_in_out',
    });
  };

  const previewBoxStyle: React.CSSProperties =
    targetRatio === '9:16'
      ? {
          width: 'min(100cqw, calc(100cqh * 9 / 16))',
          height: 'min(100cqh, calc(100cqw * 16 / 9))',
        }
      : targetRatio === '1:1'
        ? {
            width: 'min(100cqw, 100cqh)',
            height: 'min(100cqw, 100cqh)',
          }
        : {
            width: 'min(100cqw, calc(100cqh * 16 / 9))',
            height: 'min(100cqh, calc(100cqw * 9 / 16))',
          };

  const style = project.captionStyle;
  const maxWordsPerLine = Math.max(2, Math.min(8, style.maxWordsPerLine ?? 4));
  const canvasDims = resolveCanvasDimensions(targetRatio);
  const assFontScale =
    targetRatio === '9:16' ? 2.05 : targetRatio === '1:1' ? 1.6 : 1.75;
  const assFontSize = Math.max(24, Math.round(style.fontSize * assFontScale));
  const previewCaptionFontPx = Math.max(
    11,
    Math.round((assFontSize / canvasDims.height) * Math.max(180, previewDims.h)),
  );

  const effectiveCaptionPos = dragCaptionPos
    ? dragCaptionPos
    : style.posX != null || style.posY != null
      ? {
          x: Math.max(0.08, Math.min(0.92, style.posX ?? 0.5)),
          y: Math.max(
            0.06,
            Math.min(
              0.94,
              style.posY ??
                (style.position === 'top' ? 0.14 : style.position === 'middle' ? 0.5 : 0.85),
            ),
          ),
        }
      : null;

  const posClass =
    style.position === 'top'
      ? 'top-[8%]'
      : style.position === 'middle'
        ? 'top-1/2 -translate-y-1/2'
        : overlayText && overlayIsBottom
          ? 'bottom-[12%]'
          : 'bottom-[9%]';

  const commentaryPos = useMemo(() => {
    if (!activeCommentaryCaption) return { x: 0.5, y: 0.16 };
    const speechIsTop = effectiveCaptionPos
      ? effectiveCaptionPos.y < 0.35
      : style.position === 'top';
    const defaultY = speechIsTop ? 0.84 : 0.16;
    const rawY =
      activeCommentaryCaption.posY != null
        ? activeCommentaryCaption.posY
        : activeCommentaryCaption.position === 'top'
          ? 0.16
          : activeCommentaryCaption.position === 'middle'
            ? 0.5
            : activeCommentaryCaption.position === 'bottom'
              ? 0.84
              : defaultY;
    const rawX = activeCommentaryCaption.posX ?? 0.5;
    return {
      x: Math.max(0.08, Math.min(0.92, rawX)),
      y: Math.max(0.06, Math.min(0.94, rawY)),
    };
  }, [activeCommentaryCaption, effectiveCaptionPos, style.position]);

  const startCaptionDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    if (activeDrawTool || isCropMode) return;
    const box = previewBoxRef.current;
    if (!box) return;
    const rect = box.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    e.stopPropagation();
    e.preventDefault();
    const targetEl = e.currentTarget;
    targetEl.setPointerCapture(e.pointerId);

    const clampPoint = (cx: number, cy: number) => ({
      x: Math.max(0.08, Math.min(0.92, Number(((cx - rect.left) / rect.width).toFixed(4)))),
      y: Math.max(0.06, Math.min(0.94, Number(((cy - rect.top) / rect.height).toFixed(4)))),
    });

    const initial = clampPoint(e.clientX, e.clientY);
    setDragCaptionPos(initial);

    const onMove = (ev: PointerEvent) => {
      setDragCaptionPos(clampPoint(ev.clientX, ev.clientY));
    };

    const finishDrag = (ev: PointerEvent) => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', finishDrag);
      window.removeEventListener('pointercancel', finishDrag);
      if (targetEl.hasPointerCapture(ev.pointerId)) {
        targetEl.releasePointerCapture(ev.pointerId);
      }
      const finalPos = clampPoint(ev.clientX, ev.clientY);
      setDragCaptionPos(null);
      change_caption_style({ pos_x: finalPos.x, pos_y: finalPos.y });
    };

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', finishDrag);
    window.addEventListener('pointercancel', finishDrag);
  };

  const cleanCaptionText = (raw: string): string =>
    (raw || '')
      .replace(/&gt;/gi, '>')
      .replace(/&lt;/gi, '<')
      .replace(/&amp;/gi, '&')
      .replace(/&#39;/gi, "'")
      .replace(/&quot;/gi, '"')
      .replace(/[♪♫]+/g, ' ')
      .replace(/\[(?:music|applause|laughter|laughing|cheering|cheers|silence|inaudible|crosstalk|singing|sound|sfx|noise|bell|beep|bleep|gasps?|sighs?|groans?|clapping|booing|_+\s*|[^\]]{1,28}\b(?:music|playing|sfx|applause|laughter)\b[^\]]*)\]/gi, ' ')
      .replace(/\((?:music|applause|laughter|laughing|cheering|cheers|silence|inaudible|singing)\)/gi, ' ')
      .replace(/(?:^|\s)>{2,}\s*/g, ' ')
      .replace(/^\s*>\s+/g, '')
      .replace(/\s+/g, ' ')
      .trim();

  const renderCaptionContent = () => {
    if (!activeCaption) return null;

    const cleanWord = (w: string) => w.replace(/[^\p{L}\p{N}']/gu, '').toLowerCase();
    const hlSet = new Set(
      activeCaption.highlightedWords
        .map(cleanWord)
        .filter(Boolean),
    );

    const normTextColor = normalizeHexColor(style.textColor, '#FFFFFF');
    const normHighlightColor = normalizeHexColor(style.highlightColor, '#FACC15');
    const assToPreviewScale = previewCaptionFontPx / Math.max(1, assFontSize);
    const stdStrokePx = Math.max(
      1,
      Math.min(4, Number((3 * assToPreviewScale * 2).toFixed(2))),
    );
    const boldStrokePx = Math.max(
      1.5,
      Math.min(6, Number((5 * assToPreviewScale * 2).toFixed(2))),
    );
    const boldShadowY = Math.max(
      1,
      Math.min(3.5, Number((2.5 * assToPreviewScale).toFixed(2))),
    );
    const boldShadowBlur = Math.max(
      2,
      Math.min(6, Number((4 * assToPreviewScale).toFixed(2))),
    );
    const getWordShadow = (colorHex: string) =>
      isDarkHexColor(colorHex)
        ? '0 1px 0 rgba(255,255,255,0.95), 0 -1px 0 rgba(255,255,255,0.95), 1px 0 0 rgba(255,255,255,0.95), -1px 0 0 rgba(255,255,255,0.95), 0 2px 6px rgba(255,255,255,0.75)'
        : '0 2px 6px rgba(0,0,0,0.95)';

    const cleanedWords = activeCaption.words
      .map((w) => ({ ...w, word: cleanCaptionText(w.word) }))
      .filter((w) => w.word.length > 0);

    if (style.preset === 'karaoke' && cleanedWords.length > 0) {
      const wordChunks: Array<typeof cleanedWords> = [];
      for (let i = 0; i < cleanedWords.length; i += maxWordsPerLine) {
        wordChunks.push(cleanedWords.slice(i, i + maxWordsPerLine));
      }
      return (
        <span className="inline-flex flex-col items-center gap-y-0.5 leading-tight">
          {wordChunks.map((chunk, chunkIdx) => (
            <span
              key={`${activeCaption.id}_kline_${chunkIdx}`}
              className="inline-flex flex-wrap justify-center gap-x-1.5"
            >
              {chunk.map((w, idx) => {
                const clean = cleanWord(w.word);
                const isManualHl = clean !== '' && hlSet.has(clean);
                const isActiveWord =
                  currentSourceTime >= w.start && currentSourceTime <= w.end + 0.1;
                const wordColor =
                  isActiveWord || isManualHl ? normHighlightColor : normTextColor;
                const strokeCol = isDarkHexColor(wordColor) ? '#FFFFFF' : '#000000';
                return (
                  <span
                    key={`${activeCaption.id}_kw_${chunkIdx}_${idx}`}
                    style={{
                      color: wordColor,
                      WebkitTextFillColor: wordColor,
                      WebkitTextStroke: `${stdStrokePx}px ${strokeCol}`,
                      paintOrder: 'stroke fill',
                      transform: isActiveWord ? 'scale(1.08)' : 'scale(1)',
                      textShadow: getWordShadow(wordColor),
                    }}
                    className="inline-block transition-transform duration-75"
                  >
                    {w.word}
                  </span>
                );
              })}
            </span>
          ))}
        </span>
      );
    }

    const rawLines = cleanCaptionText(activeCaption.text)
      .replace(/\r\n/g, '\n')
      .replace(/\r/g, '\n')
      .split('\n');
    const lines: string[] = [];
    for (const rawLine of rawLines) {
      const tokens = rawLine.trim().split(/\s+/).filter(Boolean);
      if (tokens.length === 0) continue;
      for (let i = 0; i < tokens.length; i += maxWordsPerLine) {
        lines.push(tokens.slice(i, i + maxWordsPerLine).join(' '));
      }
    }
    if (lines.length === 0 && activeCaption.text.trim()) {
      lines.push(activeCaption.text.trim());
    }

    const renderHighlightedLines = (
      getExtraStyle?: (wordColor: string) => React.CSSProperties,
    ) => (
      <span className="inline-flex flex-col items-center">
        {lines.map((line, lineIdx) => (
          <span
            key={lineIdx}
            className="inline-flex flex-wrap justify-center gap-x-1.5"
          >
            {line
              .split(/\s+/)
              .filter(Boolean)
              .map((tok, idx) => {
                const clean = cleanWord(tok);
                const isHl = clean !== '' && hlSet.has(clean);
                const wordColor = isHl ? normHighlightColor : normTextColor;
                return (
                  <span
                    key={`${lineIdx}_${idx}`}
                    style={{
                      ...(getExtraStyle ? getExtraStyle(wordColor) : {}),
                      color: wordColor,
                    }}
                  >
                    {tok}
                  </span>
                );
              })}
          </span>
        ))}
      </span>
    );

    if (style.preset === 'yellow_highlight' || style.preset === 'karaoke') {
      return (
        <span className="leading-tight">
          {renderHighlightedLines((wordColor) => {
            const dark = isDarkHexColor(wordColor);
            const strokeCol = dark ? '#FFFFFF' : '#000000';
            return {
              WebkitTextFillColor: wordColor,
              WebkitTextStroke: `${stdStrokePx}px ${strokeCol}`,
              paintOrder: 'stroke fill',
              textShadow: getWordShadow(wordColor),
            };
          })}
        </span>
      );
    }

    if (style.preset === 'bold_social') {
      return (
        <span className="uppercase tracking-tight leading-tight">
          {renderHighlightedLines((wordColor) => {
            const dark = isDarkHexColor(wordColor);
            const strokeCol = dark ? '#FFFFFF' : '#000000';
            const shadowCol = dark
              ? 'rgba(255,255,255,0.85)'
              : 'rgba(0,0,0,0.85)';
            return {
              WebkitTextStroke: `${boldStrokePx}px ${strokeCol}`,
              paintOrder: 'stroke fill',
              WebkitTextFillColor: wordColor,
              textShadow: `0 ${boldShadowY}px ${boldShadowBlur}px ${shadowCol}`,
            };
          })}
        </span>
      );
    }

    // minimal
    const minimalDarkText = isDarkHexColor(normTextColor);
    return (
      <span
        className={`px-3 py-1 rounded backdrop-blur-sm leading-snug ${
          minimalDarkText ? 'bg-white/90 shadow-md' : 'bg-black/75'
        }`}
      >
        {renderHighlightedLines()}
      </span>
    );
  };

  return (
    <main className="flex-1 bg-[#0f1218] flex flex-col items-center justify-between p-3 sm:p-4 min-w-0 min-h-0 overflow-hidden">
      {/* Canvas Tools Bar: Grouped & Progressive Disclosure */}
      <div className="w-full max-w-3xl mb-2.5 shrink-0 space-y-1.5">
        <div className="bg-[#151922] border border-[#272f40] rounded-xl px-3 py-1.5 flex flex-wrap items-center justify-between gap-2">
          {/* Group 1: Frame & Crop */}
          <div className="flex items-center gap-1.5">
            <span className="text-[11px] font-medium text-slate-400 hidden xl:inline">
              Frame
            </span>
            <div className="bg-[#0f1218] p-0.5 rounded-lg border border-[#272f40] flex items-center gap-0.5">
              <button
                type="button"
                onClick={() => {
                  setIsCropMode(false);
                  setActiveDrawTool(null);
                }}
                title="Select / Playback mode"
                className={`px-2.5 py-1 rounded-md text-xs flex items-center gap-1.5 transition cursor-pointer ${
                  activeDrawTool === null && !isCropMode
                    ? 'bg-amber-400 text-slate-950 font-semibold shadow-sm'
                    : 'text-slate-300 hover:text-slate-100 hover:bg-[#1c212d]'
                }`}
              >
                <MousePointer className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Select</span>
              </button>
              <button
                type="button"
                disabled={clips.length === 0}
                onClick={() => setIsCropMode(!isCropMode)}
                title="Crop video region (drag corners or edges on video)"
                className={`px-2.5 py-1 rounded-md text-xs flex items-center gap-1.5 transition disabled:opacity-40 cursor-pointer ${
                  isCropMode
                    ? 'bg-amber-400 text-slate-950 font-semibold shadow-sm'
                    : hasActiveCrop
                      ? 'bg-amber-500/20 text-amber-300 font-medium'
                      : 'text-slate-300 hover:text-slate-100 hover:bg-[#1c212d]'
                }`}
              >
                <Crop className="w-3.5 h-3.5" />
                <span>{isCropMode ? 'Done Crop' : 'Crop'}</span>
              </button>
            </div>
          </div>

          {/* Group 2: Quick Zooms */}
          <div className="flex items-center gap-1.5">
            <span className="text-[11px] font-medium text-slate-400 hidden xl:inline">
              Zoom
            </span>
            <div className="bg-[#0f1218] p-0.5 rounded-lg border border-[#272f40] flex items-center gap-0.5">
              <button
                type="button"
                disabled={clips.length === 0}
                onClick={() => handleQuickZoom('punch_in')}
                title="Add 2.5s Punch-In Zoom at playhead"
                className="px-2 py-1 rounded-md hover:bg-sky-500/15 disabled:opacity-40 text-xs text-sky-300 flex items-center gap-1 transition cursor-pointer"
              >
                <Zap className="w-3.5 h-3.5" />
                Punch
              </button>
              <button
                type="button"
                disabled={clips.length === 0}
                onClick={() => handleQuickZoom('zoom_in')}
                title="Add 2.5s Smooth Zoom In at playhead"
                className="px-2 py-1 rounded-md hover:bg-sky-500/15 disabled:opacity-40 text-xs text-sky-300 flex items-center gap-1 transition cursor-pointer"
              >
                <ZoomIn className="w-3.5 h-3.5" />
                In
              </button>
              <button
                type="button"
                disabled={clips.length === 0}
                onClick={() => handleQuickZoom('zoom_out')}
                title="Add 2.5s Zoom Out at playhead"
                className="px-2 py-1 rounded-md hover:bg-sky-500/15 disabled:opacity-40 text-xs text-sky-300 flex items-center gap-1 transition cursor-pointer"
              >
                <ZoomOut className="w-3.5 h-3.5" />
                Out
              </button>
            </div>
          </div>

          {/* Group 3: Video Drawings */}
          <div className="flex items-center gap-1.5">
            <span className="text-[11px] font-medium text-slate-400 hidden xl:inline">
              Draw
            </span>
            <div className="bg-[#0f1218] p-0.5 rounded-lg border border-[#272f40] flex items-center gap-0.5">
              {(
                [
                  { id: 'freehand', label: 'Draw', Icon: PenTool },
                  { id: 'line', label: 'Line', Icon: Minus },
                  { id: 'arrow', label: 'Arrow', Icon: ArrowUpRight },
                  { id: 'circle', label: 'Circle', Icon: Circle },
                  { id: 'rect', label: 'Box', Icon: Square },
                  { id: 'highlight', label: 'Highlight', Icon: Highlighter },
                ] as Array<{ id: DrawingTool; label: string; Icon: React.FC<{ className?: string }> }>
              ).map(({ id, label, Icon }) => (
                <button
                  key={id}
                  type="button"
                  disabled={clips.length === 0}
                  onClick={() => setActiveDrawTool(activeDrawTool === id ? null : id)}
                  title={`${label} on video`}
                  className={`px-2 py-1 rounded-md text-xs flex items-center gap-1 transition disabled:opacity-40 cursor-pointer ${
                    activeDrawTool === id
                      ? 'bg-rose-500 text-white font-semibold shadow-sm'
                      : 'text-slate-300 hover:text-slate-100 hover:bg-[#1c212d]'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span className="hidden lg:inline">{label}</span>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Progressive Disclosure: Draw Color & Size Options (only shown while drawing) */}
        {activeDrawTool !== null && (
          <div className="bg-[#151922] border border-[#272f40] rounded-xl px-3 py-1.5 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2">
              <span className="text-[11px] text-slate-400 font-medium">Ink</span>
              <div className="flex items-center gap-1.5">
                {['#EF4444', '#FACC15', '#22C55E', '#38BDF8', '#FFFFFF'].map((c) => (
                  <button
                    key={c}
                    type="button"
                    onClick={() => setDrawColor(c)}
                    className={`w-4 h-4 rounded-full border transition cursor-pointer ${
                      drawColor.toLowerCase() === c.toLowerCase()
                        ? 'border-white scale-110'
                        : 'border-[#333c4e]'
                    }`}
                    style={{ backgroundColor: c }}
                    title={`Color ${c}`}
                  />
                ))}
                <input
                  type="color"
                  value={drawColor}
                  onChange={(e) => setDrawColor(e.target.value)}
                  className="w-5 h-5 rounded bg-transparent cursor-pointer"
                  title="Custom drawing color"
                />
              </div>
              <div className="w-px h-4 bg-[#272f40] mx-1" />
              <label className="flex items-center gap-1.5 text-[11px] text-slate-400">
                <span>Size</span>
                <select
                  value={drawStrokeWidth}
                  onChange={(e) => setDrawStrokeWidth(Number(e.target.value))}
                  className="bg-[#1c212d] border border-[#272f40] rounded-md px-2 py-0.5 text-xs text-slate-200 outline-none cursor-pointer"
                  title="Brush thickness"
                >
                  <option value={4}>Thin</option>
                  <option value={6}>Medium</option>
                  <option value={11}>Bold</option>
                </select>
              </label>
            </div>
            <span className="text-[11px] text-slate-400">
              Drag on video to draw · Click Select when finished
            </span>
          </div>
        )}
      </div>

      {/* Aspect-Ratio Preview Viewport (strictly contained above transport controls) */}
      <div
        className="flex-1 w-full min-h-0 flex items-center justify-center overflow-hidden"
        style={{ containerType: 'size' }}
      >
        <div
          ref={previewBoxRef}
          style={previewBoxStyle}
          className="relative bg-[#0b0d12] rounded-xl overflow-hidden border border-[#272f40] shadow-2xl flex items-center justify-center"
        >
          {project.sourceVideo.videoUrl ? (
            isCropMode || editingSplitPanel ? (
              <>
                <div
                  ref={cropContainerRef}
                  style={{
                    width: `${(editingSplitPanel ? editingPanelUncropFit : uncropFit).wPct}%`,
                    height: `${(editingSplitPanel ? editingPanelUncropFit : uncropFit).hPct}%`,
                  }}
                  className="relative overflow-hidden select-none"
                >
                  <video
                    ref={videoRef}
                    src={editingSplitPanel && editingPanelSource ? editingPanelSource.url : project.sourceVideo.videoUrl}
                    muted={effectiveVideoMuted}
                    playsInline
                    preload="metadata"
                    onLoadedMetadata={(e) => {
                      const v = e.currentTarget;
                      if (v.videoWidth > 0 && v.videoHeight > 0) {
                        if (!editingSplitPanel || editingPanelSource?.isPrimary) {
                          setNaturalDims({ w: v.videoWidth, h: v.videoHeight });
                        } else if (editingPanelObj) {
                          setSecondaryDimsMap((prev) => ({
                            ...prev,
                            [editingPanelObj.sourceId]: { w: v.videoWidth, h: v.videoHeight },
                          }));
                        }
                      }
                      if (!editingSplitPanel || editingPanelSource?.isPrimary) {
                        if (Math.abs(v.currentTime - currentSourceTime) > 0.08) {
                          v.currentTime = currentSourceTime;
                        }
                      }
                    }}
                    className="w-full h-full object-fill"
                  />
                  {/* Interactive Crop Frame */}
                  <div
                    onMouseDown={(e) => startCropDrag(e, 'move')}
                    style={{
                      left: `${(editingSplitPanel ? activeEditingPanelCrop : activeCrop).x * 100}%`,
                      top: `${(editingSplitPanel ? activeEditingPanelCrop : activeCrop).y * 100}%`,
                      width: `${(editingSplitPanel ? activeEditingPanelCrop : activeCrop).w * 100}%`,
                      height: `${(editingSplitPanel ? activeEditingPanelCrop : activeCrop).h * 100}%`,
                    }}
                    className="absolute border-2 border-amber-400 shadow-[0_0_0_9999px_rgba(0,0,0,0.62)] cursor-move z-20"
                  >
                    {/* Grid thirds */}
                    <div className="absolute inset-0 pointer-events-none grid grid-cols-3 grid-rows-3 opacity-35">
                      {Array.from({ length: 9 }).map((_, idx) => (
                        <div key={idx} className="border border-white/25" />
                      ))}
                    </div>
                    <div
                      onMouseDown={(e) => startCropDrag(e, 'nw')}
                      className="absolute top-0 left-0 w-3.5 h-3.5 bg-amber-400 border border-zinc-950 rounded-sm cursor-nwse-resize"
                    />
                    <div
                      onMouseDown={(e) => startCropDrag(e, 'ne')}
                      className="absolute top-0 right-0 w-3.5 h-3.5 bg-amber-400 border border-zinc-950 rounded-sm cursor-nesw-resize"
                    />
                    <div
                      onMouseDown={(e) => startCropDrag(e, 'sw')}
                      className="absolute bottom-0 left-0 w-3.5 h-3.5 bg-amber-400 border border-zinc-950 rounded-sm cursor-nesw-resize"
                    />
                    <div
                      onMouseDown={(e) => startCropDrag(e, 'se')}
                      className="absolute bottom-0 right-0 w-3.5 h-3.5 bg-amber-400 border border-zinc-950 rounded-sm cursor-nwse-resize"
                    />
                    <div
                      onMouseDown={(e) => startCropDrag(e, 'n')}
                      className="absolute top-0 left-1/2 -translate-x-1/2 w-6 h-2 bg-amber-400 rounded-full cursor-ns-resize"
                    />
                    <div
                      onMouseDown={(e) => startCropDrag(e, 's')}
                      className="absolute bottom-0 left-1/2 -translate-x-1/2 w-6 h-2 bg-amber-400 rounded-full cursor-ns-resize"
                    />
                    <div
                      onMouseDown={(e) => startCropDrag(e, 'w')}
                      className="absolute top-1/2 left-0 -translate-y-1/2 w-2 h-6 bg-amber-400 rounded-full cursor-ew-resize"
                    />
                    <div
                      onMouseDown={(e) => startCropDrag(e, 'e')}
                      className="absolute top-1/2 right-0 -translate-y-1/2 w-2 h-6 bg-amber-400 rounded-full cursor-ew-resize"
                    />
                  </div>
                </div>
                {/* Crop Floating Controls positioned outside crop frame */}
                <div className="absolute bottom-2.5 left-1/2 -translate-x-1/2 z-30 flex items-center gap-2 bg-[#151922]/95 border border-[#272f40] rounded-xl px-3 py-1.5 text-xs shadow-xl">
                  {editingSplitPanel && (
                    <span className="text-cyan-300 font-semibold capitalize">
                      {editingSplitPanel} Panel:
                    </span>
                  )}
                  <span className="font-mono text-slate-300 tabular-nums">
                    {Math.round((editingSplitPanel ? activeEditingPanelCrop : activeCrop).w * 100)}% ×{' '}
                    {Math.round((editingSplitPanel ? activeEditingPanelCrop : activeCrop).h * 100)}%
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      if (editingSplitPanel) {
                        update_split_panel(editingSplitPanel, {
                          cropEnabled: false,
                          crop: { x: 0, y: 0, w: 1, h: 1, fitMode: 'contain' },
                        });
                      } else {
                        reset_video_crop();
                      }
                    }}
                    className="px-2 py-0.5 rounded-md bg-[#1c212d] hover:bg-[#242b3b] border border-[#272f40] text-slate-200 cursor-pointer"
                  >
                    {editingSplitPanel ? 'Crop OFF' : 'Reset'}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (editingSplitPanel) {
                        setEditingSplitPanel(null);
                      } else {
                        setIsCropMode(false);
                      }
                    }}
                    className="px-2.5 py-0.5 rounded-md bg-amber-400 hover:bg-amber-300 text-slate-950 font-semibold cursor-pointer"
                  >
                    Done
                  </button>
                </div>
              </>
            ) : isSplitActive ? (
              <div
                style={{
                  transform: `scale(${activeZoom.scale})`,
                  transformOrigin: `${activeZoom.focusX * 100}% ${activeZoom.focusY * 100}%`,
                }}
                className={`w-full h-full flex ${splitIsHoriz ? 'flex-row' : 'flex-col'} transition-transform duration-75 will-change-transform`}
              >
                {!topSourceInfo.isPrimary && !bottomSourceInfo.isPrimary && (
                  <video
                    ref={videoRef}
                    src={project.sourceVideo.videoUrl}
                    muted={effectiveVideoMuted}
                    playsInline
                    preload="metadata"
                    className="hidden"
                  />
                )}
                <div
                  style={
                    splitIsHoriz
                      ? { width: `${splitTopRatio * 100}%`, height: '100%' }
                      : { height: `${splitTopRatio * 100}%`, width: '100%' }
                  }
                  className="relative overflow-hidden"
                >
                  <div style={splitTopCropStyles.viewportStyle}>
                    <video
                      ref={topSourceInfo.isPrimary ? videoRef : topAuxVideoRef}
                      src={topSourceInfo.url}
                      loop={!topSourceInfo.isPrimary}
                      muted={
                        topSourceInfo.isPrimary
                          ? effectiveVideoMuted
                          : isMuted || splitTopPanel.volume <= 0.01
                      }
                      playsInline
                      preload="metadata"
                      onLoadedMetadata={(e) => {
                        const v = e.currentTarget;
                        if (v.videoWidth > 0 && v.videoHeight > 0) {
                          if (topSourceInfo.isPrimary) {
                            setNaturalDims({ w: v.videoWidth, h: v.videoHeight });
                          } else {
                            setSecondaryDimsMap((prev) => ({
                              ...prev,
                              [splitTopPanel.sourceId]: { w: v.videoWidth, h: v.videoHeight },
                            }));
                          }
                        }
                        if (topSourceInfo.isPrimary && Math.abs(v.currentTime - currentSourceTime) > 0.08) {
                          v.currentTime = currentSourceTime;
                        }
                      }}
                      onSeeked={(e) => {
                        if (topSourceInfo.isPrimary) {
                          const v = e.currentTarget;
                          v.muted = effectiveVideoMuted;
                          v.volume = Math.min(1, Math.max(0, activeAudioState.gain));
                        }
                      }}
                      onClick={() => {
                        if (!activeDrawTool && clips.length > 0) setIsPlaying(!isPlaying);
                      }}
                      style={splitTopCropStyles.videoStyle}
                      className="cursor-pointer"
                    />
                  </div>
                </div>
                <div
                  style={
                    splitIsHoriz
                      ? { width: `${(1 - splitTopRatio) * 100}%`, height: '100%' }
                      : { height: `${(1 - splitTopRatio) * 100}%`, width: '100%' }
                  }
                  className="relative overflow-hidden"
                >
                  <div style={splitBottomCropStyles.viewportStyle}>
                    <video
                      ref={!topSourceInfo.isPrimary && bottomSourceInfo.isPrimary ? videoRef : bottomVideoRef}
                      src={bottomSourceInfo.url}
                      loop={!bottomSourceInfo.isPrimary}
                      muted={
                        bottomSourceInfo.isPrimary
                          ? (topSourceInfo.isPrimary ? true : effectiveVideoMuted)
                          : isMuted || splitBottomPanel.volume <= 0.01
                      }
                      playsInline
                      preload="metadata"
                      onLoadedMetadata={(e) => {
                        const v = e.currentTarget;
                        if (v.videoWidth > 0 && v.videoHeight > 0 && !bottomSourceInfo.isPrimary) {
                          setSecondaryDimsMap((prev) => ({
                            ...prev,
                            [splitBottomPanel.sourceId]: { w: v.videoWidth, h: v.videoHeight },
                          }));
                        }
                        if (bottomSourceInfo.isPrimary && Math.abs(v.currentTime - currentSourceTime) > 0.08) {
                          v.currentTime = currentSourceTime;
                        }
                      }}
                      onSeeked={(e) => {
                        if (!topSourceInfo.isPrimary && bottomSourceInfo.isPrimary) {
                          const v = e.currentTarget;
                          v.muted = effectiveVideoMuted;
                          v.volume = Math.min(1, Math.max(0, activeAudioState.gain));
                        }
                      }}
                      onClick={() => {
                        if (!activeDrawTool && clips.length > 0) setIsPlaying(!isPlaying);
                      }}
                      style={splitBottomCropStyles.videoStyle}
                      className="cursor-pointer"
                    />
                  </div>
                </div>
              </div>
            ) : (
              <div
                style={{
                  transform: `scale(${activeZoom.scale})`,
                  transformOrigin: `${activeZoom.focusX * 100}% ${activeZoom.focusY * 100}%`,
                }}
                className="relative w-full h-full overflow-hidden transition-transform duration-75 will-change-transform"
              >
                <div style={singlePanelCropStyles.viewportStyle}>
                  <video
                    ref={videoRef}
                    src={project.sourceVideo.videoUrl}
                    muted={effectiveVideoMuted}
                    playsInline
                    preload="metadata"
                    onLoadedMetadata={(e) => {
                      const v = e.currentTarget;
                      if (v.videoWidth > 0 && v.videoHeight > 0) {
                        setNaturalDims({ w: v.videoWidth, h: v.videoHeight });
                      }
                      if (Math.abs(v.currentTime - currentSourceTime) > 0.08) {
                        v.currentTime = currentSourceTime;
                      }
                    }}
                    onSeeked={(e) => {
                      const v = e.currentTarget;
                      v.muted = effectiveVideoMuted;
                      v.volume = Math.min(1, Math.max(0, activeAudioState.gain));
                    }}
                    onClick={() => {
                      if (!activeDrawTool && clips.length > 0) setIsPlaying(!isPlaying);
                    }}
                    style={singlePanelCropStyles.videoStyle}
                    className="cursor-pointer"
                  />
                </div>
              </div>
            )
          ) : (
            <div className="max-w-sm mx-auto rounded-2xl bg-[#151922]/95 border border-[#272f40] p-5 sm:p-6 text-left space-y-4 shadow-xl m-4">
              <div className="space-y-1">
                <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
                  <Sparkles className="w-4 h-4 text-amber-400 shrink-0" />
                  Start a New Clip Edit
                </div>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Import a YouTube link or try our demo clip to test captions, crop, zooms, drawings, SFX, and AI editing.
                </p>
              </div>
              <ol className="space-y-2 text-xs text-slate-300">
                <li className="flex items-start gap-2">
                  <span className="w-4 h-4 rounded-full bg-[#1c212d] border border-[#272f40] text-amber-400 font-semibold text-[10px] flex items-center justify-center shrink-0 mt-0.5">
                    1
                  </span>
                  <span>Paste any YouTube URL in the top bar and click Import</span>
                </li>
                <li className="flex items-start gap-2">
                  <span className="w-4 h-4 rounded-full bg-[#1c212d] border border-[#272f40] text-amber-400 font-semibold text-[10px] flex items-center justify-center shrink-0 mt-0.5">
                    2
                  </span>
                  <span>Adjust Crop, Zoom, Draw, Speed, or ask AI Editor on the right</span>
                </li>
                <li className="flex items-start gap-2">
                  <span className="w-4 h-4 rounded-full bg-[#1c212d] border border-[#272f40] text-amber-400 font-semibold text-[10px] flex items-center justify-center shrink-0 mt-0.5">
                    3
                  </span>
                  <span>Export your finished MP4 whenever it looks right</span>
                </li>
              </ol>
              <button
                type="button"
                disabled={isIngesting}
                onClick={() => void ingestYoutubeUrl('demo://sample')}
                className="w-full py-2 px-3 rounded-xl bg-amber-400 hover:bg-amber-300 disabled:opacity-50 text-slate-950 font-semibold text-xs flex items-center justify-center gap-1.5 transition cursor-pointer"
              >
                <Sparkles className="w-3.5 h-3.5" />
                {isIngesting ? 'Preparing Demo Clip...' : 'Try Demo Clip'}
              </button>
            </div>
          )}

          {/* Interactive SVG Drawing Overlay Layer (hidden while editing crop handles) */}
          {!isCropMode && (() => {
            const vbW = canvasDims.width;
            const vbH = canvasDims.height;
            return (
              <svg
                ref={svgRef}
                viewBox={`0 0 ${vbW} ${vbH}`}
                preserveAspectRatio="xMidYMid meet"
                onPointerDown={(e) => {
                  if (!activeDrawTool || clips.length === 0) return;
                  const pt = getNormPoint(e.clientX, e.clientY);
                  if (!pt) return;
                  e.currentTarget.setPointerCapture(e.pointerId);
                  setDraftPoints([pt, pt]);
                }}
                onPointerMove={(e) => {
                  if (!activeDrawTool || !draftPoints) return;
                  const pt = getNormPoint(e.clientX, e.clientY);
                  if (!pt) return;
                  if (activeDrawTool === 'freehand' || activeDrawTool === 'highlight') {
                    const lastPt = draftPoints[draftPoints.length - 1];
                    if (Math.hypot(pt.x - lastPt.x, pt.y - lastPt.y) > 0.006) {
                      setDraftPoints([...draftPoints, pt]);
                    }
                  } else {
                    setDraftPoints([draftPoints[0], pt]);
                  }
                }}
                onPointerCancel={() => setDraftPoints(null)}
                onPointerUp={(e) => {
                  if (!activeDrawTool || !draftPoints) return;
                  if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                    e.currentTarget.releasePointerCapture(e.pointerId);
                  }
                  const pts = draftPoints;
                  setDraftPoints(null);
                  if (pts.length >= 2) {
                    const span = Math.hypot(
                      pts[pts.length - 1].x - pts[0].x,
                      pts[pts.length - 1].y - pts[0].y,
                    );
                    if (span > 0.015 || pts.length > 3) {
                      const clampedEnd = Math.min(totalDuration, playhead + 2.5);
                      const endPos = Math.min(totalDuration, Math.max(playhead + 0.5, clampedEnd));
                      if (endPos - playhead >= 0.2) {
                        add_drawing({
                          start: playhead,
                          end: endPos,
                          tool: activeDrawTool,
                          points: pts,
                          color: drawColor,
                          strokeWidth: drawStrokeWidth,
                          opacity: activeDrawTool === 'highlight' ? 0.45 : 1.0,
                        });
                      }
                    }
                  }
                }}
                className={`absolute inset-0 w-full h-full z-10 ${
                  activeDrawTool
                    ? 'pointer-events-auto cursor-crosshair touch-none'
                    : 'pointer-events-none'
                }`}
              >
                {visibleDrawings.map((d) =>
                  renderSvgDrawing(
                    d.id,
                    d.tool,
                    interpolateDrawingPoints(d, playhead),
                    d.color,
                    d.strokeWidth,
                    d.opacity,
                    d.id === selectedDrawingId,
                    vbW,
                    vbH,
                  ),
                )}
                {draftPoints &&
                  activeDrawTool &&
                  renderSvgDrawing(
                    'draft_stroke',
                    activeDrawTool,
                    draftPoints,
                    drawColor,
                    drawStrokeWidth,
                    activeDrawTool === 'highlight' ? 0.45 : 1.0,
                    false,
                    vbW,
                    vbH,
                  )}
              </svg>
            );
          })()}

          {/* Aspect Ratio Badge */}
          <div className="absolute top-2.5 left-2.5 px-2 py-0.5 rounded bg-black/75 border border-white/15 text-[10px] font-mono text-zinc-200 pointer-events-none">
            {project.workspaceState.targetAspectRatio}
            {hasActiveCrop ? ' • Crop' : ''}
          </div>

          {/* Campaign On-Screen Overlay Preview */}
          {!isCropMode && overlayText && (
            <div
              className={`absolute ${OVERLAY_POSITION_CLASSES[overlayPos] ?? OVERLAY_POSITION_CLASSES['bottom-left']} z-10 pointer-events-none select-none uppercase tracking-widest font-black leading-none transition-all ${
                overlayStyle.showBackground
                  ? 'border border-white/25 rounded-md px-2.5 py-1 shadow-lg'
                  : ''
              }`}
              style={{
                fontFamily: style.fontFamily,
                color: overlayStyle.textColor,
                backgroundColor: overlayStyle.showBackground
                  ? hexToRgba(overlayStyle.backgroundColor, 0.85)
                  : 'transparent',
                fontSize: `${Math.max(
                  11,
                  Math.round(overlayStyle.fontSize * (targetRatio === '9:16' ? 0.54 : 0.65)),
                )}px`,
                textShadow: overlayStyle.showBackground
                  ? '0 1px 2px rgba(0,0,0,0.9)'
                  : '0 2px 4px rgba(0,0,0,0.95), -1.5px -1.5px 0 #000, 1.5px -1.5px 0 #000, -1.5px 1.5px 0 #000, 1.5px 1.5px 0 #000',
              }}
            >
              {overlayText}
            </div>
          )}

          {/* 60fps Real-Time CSS Commentary Caption Overlay (non-overlapping top/bottom lane) */}
          {!isCropMode && activeCommentaryCaption && (
            <div
              className="absolute z-20 flex justify-center text-center px-2 pointer-events-none select-none"
              style={{
                left: `${commentaryPos.x * 100}%`,
                top: `${commentaryPos.y * 100}%`,
                transform: 'translate(-50%, -50%)',
                maxWidth: '84%',
                fontFamily: style.fontFamily,
                fontSize: `${Math.max(11, Math.round(previewCaptionFontPx * 0.86))}px`,
                fontWeight: 800,
              }}
            >
              <span className="px-3.5 py-1.5 rounded-xl bg-black/75 backdrop-blur-sm border border-white/15 text-white leading-tight shadow-lg">
                {activeCommentaryCaption.text}
              </span>
            </div>
          )}

          {/* 60fps Real-Time CSS Caption Overlay (draggable when draw mode is inactive) */}
          {!isCropMode && activeCaption && (
            <div
              onPointerDown={startCaptionDrag}
              title={activeDrawTool ? undefined : 'Drag to reposition captions'}
              className={`absolute z-20 flex justify-center text-center px-2 ${
                effectiveCaptionPos ? '' : `left-[8%] right-[8%] ${posClass}`
              } ${
                activeDrawTool
                  ? 'pointer-events-none'
                  : 'pointer-events-auto cursor-grab active:cursor-grabbing select-none touch-none'
              }`}
              style={{
                ...(effectiveCaptionPos
                  ? {
                      left: `${effectiveCaptionPos.x * 100}%`,
                      top: `${effectiveCaptionPos.y * 100}%`,
                      transform: 'translate(-50%, -50%)',
                      maxWidth: '84%',
                    }
                  : {}),
                fontFamily: style.fontFamily,
                fontSize: `${previewCaptionFontPx}px`,
                fontWeight: style.isBold || style.preset === 'bold_social' ? 800 : 500,
              }}
            >
              {renderCaptionContent()}
            </div>
          )}
        </div>
      </div>

      {/* Transport Controls */}
      <div className="w-full max-w-2xl mt-2.5 bg-[#151922] border border-[#272f40] rounded-xl px-4 py-2 flex items-center justify-between gap-4 shrink-0">
        <div className="flex items-center gap-2 font-mono text-xs tabular-nums">
          <span className="text-amber-400 font-semibold">{formatClock(playhead)}</span>
          <span className="text-slate-600">/</span>
          <span className="text-slate-300">{formatClock(totalDuration)}</span>
          {activeMapping && (
            <span className="ml-1.5 text-[11px] text-slate-400 hidden sm:inline">
              src {formatClock(currentSourceTime)}
            </span>
          )}
          {activeMapping && activeMapping.clip.speed != null && activeMapping.clip.speed !== 1 && (
            <span className="px-1.5 py-0.5 rounded bg-indigo-500/15 border border-indigo-400/30 text-indigo-300 text-[11px] font-sans font-medium">
              {activeMapping.clip.speed}x
            </span>
          )}
          {activeAudioState.activeEdit && Math.abs(activeAudioState.gain - 1) > 0.01 && (
            <span
              className={`px-1.5 py-0.5 rounded border text-[11px] font-sans font-medium ${
                activeAudioState.gain <= 0.001
                  ? 'bg-rose-500/15 border-rose-400/40 text-rose-300'
                  : 'bg-amber-500/15 border-amber-400/40 text-amber-200'
              }`}
            >
              {activeAudioState.gain <= 0.001
                ? 'Audio Muted'
                : `Audio ${Math.round(activeAudioState.gain * 100)}%`}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={clips.length === 0}
            onClick={() => setPlayheadPosition(Math.max(0, playhead - 2))}
            className="p-1.5 rounded-lg hover:bg-[#1c212d] disabled:opacity-40 text-slate-300 hover:text-slate-100 transition cursor-pointer"
            title="Back 2s"
          >
            <SkipBack className="w-4 h-4" />
          </button>
          <button
            type="button"
            disabled={clips.length === 0}
            onClick={() => setIsPlaying(!isPlaying)}
            className="w-9 h-9 rounded-full bg-amber-400 hover:bg-amber-300 disabled:opacity-40 text-slate-950 flex items-center justify-center transition shadow-sm cursor-pointer"
            title="Play / Pause (Space)"
          >
            {isPlaying ? (
              <Pause className="w-4 h-4 fill-current" />
            ) : (
              <Play className="w-4 h-4 fill-current ml-0.5" />
            )}
          </button>
          <button
            type="button"
            disabled={clips.length === 0}
            onClick={() => setPlayheadPosition(Math.min(totalDuration, playhead + 2))}
            className="p-1.5 rounded-lg hover:bg-[#1c212d] disabled:opacity-40 text-slate-300 hover:text-slate-100 transition cursor-pointer"
            title="Forward 2s"
          >
            <SkipForward className="w-4 h-4" />
          </button>
        </div>

        <button
          type="button"
          onClick={() => setIsMuted(!isMuted)}
          className="px-2 py-1.5 rounded-lg hover:bg-[#1c212d] text-slate-300 hover:text-slate-100 flex items-center gap-1.5 text-xs transition cursor-pointer"
          title={isMuted ? 'Unmute audio' : 'Mute audio'}
        >
          {isMuted ? (
            <>
              <VolumeX className="w-4 h-4 text-rose-400" />
              <span className="hidden sm:inline text-rose-300">Muted</span>
            </>
          ) : (
            <>
              <Volume2 className="w-4 h-4" />
              <span className="hidden sm:inline text-slate-400">Audio</span>
            </>
          )}
        </button>
      </div>
    </main>
  );
};
