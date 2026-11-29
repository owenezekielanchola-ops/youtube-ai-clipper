import type {
  AspectRatio,
  DrawingItem,
  DrawingPoint,
  SplitScreenLayout,
  VideoCropRect,
} from '../types/editor';

export interface CanvasDimensions {
  width: number;
  height: number;
}

export interface CanvasLayoutContext {
  aspectRatio: AspectRatio;
  sourceWidth?: number | null;
  sourceHeight?: number | null;
  crop?: VideoCropRect | null;
  splitScreen?: SplitScreenLayout | null;
}

export function resolveCanvasDimensions(aspectRatio: AspectRatio): CanvasDimensions {
  if (aspectRatio === '9:16') {
    return { width: 1080, height: 1920 };
  }
  if (aspectRatio === '1:1') {
    return { width: 1080, height: 1080 };
  }
  return { width: 1920, height: 1080 };
}

function clamp01(val: number): number {
  return Math.max(0, Math.min(1, val));
}

function normalizedCropBox(crop?: VideoCropRect | null): {
  x: number;
  y: number;
  w: number;
  h: number;
  fitMode: 'contain' | 'cover';
} {
  if (!crop) {
    return { x: 0, y: 0, w: 1, h: 1, fitMode: 'contain' };
  }
  const x = Math.max(0, Math.min(0.95, Number(crop.x ?? 0)));
  const y = Math.max(0, Math.min(0.95, Number(crop.y ?? 0)));
  const w = Math.max(0.05, Math.min(1 - x, Number(crop.w ?? 1)));
  const h = Math.max(0.05, Math.min(1 - y, Number(crop.h ?? 1)));
  const fitMode = crop.fitMode === 'cover' ? 'cover' : 'contain';
  return { x, y, w, h, fitMode };
}

function fitBoxInPane(
  contentAspect: number,
  paneX: number,
  paneY: number,
  paneW: number,
  paneH: number,
  panePixelAspect: number,
  fitMode: 'contain' | 'cover',
): { bx: number; by: number; bw: number; bh: number } {
  const safeContent = Math.max(1e-4, contentAspect);
  const safePane = Math.max(1e-4, panePixelAspect);
  let bw = paneW;
  let bh = paneH;

  if (fitMode === 'cover') {
    if (safeContent >= safePane) {
      bw = paneW * (safeContent / safePane);
    } else {
      bh = paneH * (safePane / safeContent);
    }
  } else if (safeContent >= safePane) {
    bh = paneH * (safePane / safeContent);
  } else {
    bw = paneW * (safeContent / safePane);
  }

  return {
    bx: paneX + (paneW - bw) * 0.5,
    by: paneY + (paneH - bh) * 0.5,
    bw,
    bh,
  };
}

function resolveFitRectForLayout(
  ctx: CanvasLayoutContext,
  srcAspect: number,
  preferBottomPane: boolean,
): {
  cx: number;
  cy: number;
  cw: number;
  ch: number;
  bx: number;
  by: number;
  bw: number;
  bh: number;
} {
  const dims = resolveCanvasDimensions(ctx.aspectRatio);
  const split = ctx.splitScreen;
  if (split?.enabled) {
    const topRatio = Math.max(0.15, Math.min(0.85, split.topRatio || 0.5));
    const useBottom = preferBottomPane;
    const isHorizontal = split.mode === 'horizontal';
    const paneX = isHorizontal && useBottom ? topRatio : 0;
    const paneY = !isHorizontal && useBottom ? topRatio : 0;
    const paneW = isHorizontal ? (useBottom ? 1 - topRatio : topRatio) : 1;
    const paneH = isHorizontal ? 1 : (useBottom ? 1 - topRatio : topRatio);
    const panel = useBottom ? split.bottomPanel : split.topPanel;
    const rawCrop = panel
      ? panel.cropEnabled
        ? panel.crop
        : { x: 0, y: 0, w: 1, h: 1, fitMode: panel.crop?.fitMode ?? 'contain' }
      : (useBottom ? split.bottomCrop : split.topCrop);
    const crop = normalizedCropBox(rawCrop);
    const paneAspect = (dims.width * paneW) / Math.max(1, dims.height * paneH);
    const contentAspect = srcAspect * (crop.w / crop.h);
    const box = fitBoxInPane(
      contentAspect,
      paneX,
      paneY,
      paneW,
      paneH,
      paneAspect,
      crop.fitMode,
    );
    return { cx: crop.x, cy: crop.y, cw: crop.w, ch: crop.h, ...box };
  }

  const crop = normalizedCropBox(ctx.crop);
  const canvasAspect = dims.width / Math.max(1, dims.height);
  const contentAspect = srcAspect * (crop.w / crop.h);
  const box = fitBoxInPane(contentAspect, 0, 0, 1, 1, canvasAspect, crop.fitMode);
  return { cx: crop.x, cy: crop.y, cw: crop.w, ch: crop.h, ...box };
}

export function transformDrawingPoints(
  points: DrawingPoint[],
  prev: CanvasLayoutContext,
  next: CanvasLayoutContext,
): DrawingPoint[] {
  if (points.length === 0) return [];
  const srcW =
    next.sourceWidth && next.sourceWidth > 0
      ? next.sourceWidth
      : prev.sourceWidth && prev.sourceWidth > 0
        ? prev.sourceWidth
        : 16;
  const srcH =
    next.sourceHeight && next.sourceHeight > 0
      ? next.sourceHeight
      : prev.sourceHeight && prev.sourceHeight > 0
        ? prev.sourceHeight
        : 9;
  const srcAspect = srcW / Math.max(1, srcH);

  const isPrevHoriz = prev.splitScreen?.mode === 'horizontal';
  const avgAxis = isPrevHoriz
    ? points.reduce((acc, pt) => acc + pt.x, 0) / points.length
    : points.reduce((acc, pt) => acc + pt.y, 0) / points.length;
  const prevTopRatio = Math.max(0.15, Math.min(0.85, prev.splitScreen?.topRatio ?? 0.5));
  const preferBottom = Boolean(prev.splitScreen?.enabled && avgAxis > prevTopRatio);

  const prevFit = resolveFitRectForLayout(prev, srcAspect, preferBottom);
  const nextFit = resolveFitRectForLayout(next, srcAspect, preferBottom);

  return points.map((pt) => {
    const u = (pt.x - prevFit.bx) / Math.max(1e-6, prevFit.bw);
    const v = (pt.y - prevFit.by) / Math.max(1e-6, prevFit.bh);
    const sx = clamp01(prevFit.cx + u * prevFit.cw);
    const sy = clamp01(prevFit.cy + v * prevFit.ch);

    const nu = (sx - nextFit.cx) / Math.max(1e-6, nextFit.cw);
    const nv = (sy - nextFit.cy) / Math.max(1e-6, nextFit.ch);
    return {
      x: Number(clamp01(nextFit.bx + nu * nextFit.bw).toFixed(4)),
      y: Number(clamp01(nextFit.by + nv * nextFit.bh).toFixed(4)),
    };
  });
}

export interface PanelCropStyles {
  viewportStyle: {
    position: 'absolute';
    left: string;
    top: string;
    width: string;
    height: string;
    overflow: 'hidden';
  };
  videoStyle: {
    position: 'absolute';
    left: string;
    top: string;
    width: string;
    height: string;
    maxWidth: 'none';
    maxHeight: 'none';
    objectFit: 'fill';
  };
}

/**
 * Computes exact CSS positioning for rendering normalized source sub-rectangle {x, y, w, h}
 * inside an overflow:hidden panel container, matching FFmpeg's `crop` + `scale` + `crop/pad`
 * geometry 1:1 without flex-center distortion.
 */
export function computePanelCropStyles(
  crop: VideoCropRect | null | undefined,
  sourceAspect: number,
  panelAspect: number,
): PanelCropStyles {
  const x = Math.max(0, Math.min(0.95, Number(crop?.x ?? 0)));
  const y = Math.max(0, Math.min(0.95, Number(crop?.y ?? 0)));
  const w = Math.max(0.05, Math.min(1 - x, Number(crop?.w ?? 1)));
  const h = Math.max(0.05, Math.min(1 - y, Number(crop?.h ?? 1)));
  const fitMode = crop?.fitMode === 'contain' ? 'contain' : 'cover';

  const safeSrc = Math.max(1e-4, sourceAspect);
  const safePanel = Math.max(1e-4, panelAspect);
  const cropAspect = safeSrc * (w / h);

  let vpW = 100;
  let vpH = 100;
  if (fitMode === 'cover') {
    if (cropAspect >= safePanel) {
      vpW = (cropAspect / safePanel) * 100;
      vpH = 100;
    } else {
      vpW = 100;
      vpH = (safePanel / cropAspect) * 100;
    }
  } else if (cropAspect >= safePanel) {
    vpW = 100;
    vpH = (safePanel / cropAspect) * 100;
  } else {
    vpW = (cropAspect / safePanel) * 100;
    vpH = 100;
  }

  const vpLeft = (100 - vpW) * 0.5;
  const vpTop = (100 - vpH) * 0.5;

  return {
    viewportStyle: {
      position: 'absolute',
      left: `${vpLeft}%`,
      top: `${vpTop}%`,
      width: `${vpW}%`,
      height: `${vpH}%`,
      overflow: 'hidden',
    },
    videoStyle: {
      position: 'absolute',
      left: `${-(x / w) * 100}%`,
      top: `${-(y / h) * 100}%`,
      width: `${100 / w}%`,
      height: `${100 / h}%`,
      maxWidth: 'none',
      maxHeight: 'none',
      objectFit: 'fill',
    },
  };
}

export function transformDrawingsForLayoutChange(
  drawings: DrawingItem[],
  prev: CanvasLayoutContext,
  next: CanvasLayoutContext,
): DrawingItem[] {
  if (drawings.length === 0) return drawings;
  return drawings.map((d) => ({
    ...d,
    points: transformDrawingPoints(d.points, prev, next),
    ...(d.keyframes && d.keyframes.length > 0
      ? {
          keyframes: d.keyframes.map((kf) => ({
            t: kf.t,
            points: transformDrawingPoints(kf.points, prev, next),
          })),
        }
      : {}),
  }));
}
