import { Show, createEffect, createMemo } from 'solid-js';
import { formatPercent } from '../utils/format';

export interface MandelbrotTile {
  tileX: number;
  tileY: number;
  width: number;
  height: number;
  previewRgbaBase64: string;
}

export interface MandelbrotMosaicProps {
  tiles: MandelbrotTile[];
  tilesX?: number;
  tilesY?: number;
}

function decodeBase64Rgba(
  base64: string,
  expectedLength: number
): Uint8ClampedArray<ArrayBuffer> | null {
  if (!base64 || expectedLength <= 0 || typeof atob !== 'function') {
    return null;
  }
  try {
    const binary = atob(base64);
    if (binary.length !== expectedLength) {
      return null;
    }
    const bytes = new Uint8ClampedArray(new ArrayBuffer(expectedLength));
    for (let i = 0; i < expectedLength; i += 1) {
      bytes[i] = binary.charCodeAt(i) & 0xff;
    }
    return bytes;
  } catch {
    return null;
  }
}

export function MandelbrotMosaic(props: MandelbrotMosaicProps) {
  let canvasRef: HTMLCanvasElement | undefined;

  const uniqueTiles = createMemo(() => {
    const byCoord = new Map<string, MandelbrotTile>();
    for (const tile of props.tiles) {
      if (
        !Number.isFinite(tile.tileX) ||
        !Number.isFinite(tile.tileY) ||
        !Number.isFinite(tile.width) ||
        !Number.isFinite(tile.height) ||
        tile.tileX < 0 ||
        tile.tileY < 0 ||
        tile.width <= 0 ||
        tile.height <= 0
      ) {
        continue;
      }
      byCoord.set(`${tile.tileX}:${tile.tileY}`, tile);
    }
    return Array.from(byCoord.values());
  });

  const gridDims = createMemo(() => {
    const tiles = uniqueTiles();
    let maxX = 0;
    let maxY = 0;
    let tileW = 96;
    let tileH = 96;
    let foundDims = false;

    for (const tile of tiles) {
      if (tile.tileX + 1 > maxX) maxX = tile.tileX + 1;
      if (tile.tileY + 1 > maxY) maxY = tile.tileY + 1;
      if (!foundDims) {
        tileW = Math.round(tile.width);
        tileH = Math.round(tile.height);
        foundDims = true;
      }
    }

    const tilesX = Math.max(
      1,
      Math.round(props.tilesX && props.tilesX > 0 ? props.tilesX : maxX || 1)
    );
    const tilesY = Math.max(
      1,
      Math.round(props.tilesY && props.tilesY > 0 ? props.tilesY : maxY || 1)
    );

    return {
      tilesX,
      tilesY,
      tileW: Math.max(1, tileW),
      tileH: Math.max(1, tileH),
      totalTiles: tilesX * tilesY
    };
  });

  const decodedTiles = createMemo(() => {
    const dims = gridDims();
    const out: Array<{
      tile: MandelbrotTile;
      w: number;
      h: number;
      rgba: Uint8ClampedArray<ArrayBuffer>;
    }> = [];
    for (const tile of uniqueTiles()) {
      if (tile.tileX >= dims.tilesX || tile.tileY >= dims.tilesY) {
        continue;
      }
      const w = Math.round(tile.width);
      const h = Math.round(tile.height);
      const rgba = decodeBase64Rgba(tile.previewRgbaBase64, w * h * 4);
      if (!rgba) {
        continue;
      }
      out.push({ tile, w, h, rgba });
    }
    return out;
  });

  const renderedCount = createMemo(() => decodedTiles().length);

  const progress = createMemo(() => {
    const total = gridDims().totalTiles;
    if (total <= 0) {
      return 0;
    }
    return Math.max(0, Math.min(1, renderedCount() / total));
  });

  const badgeToneClass = createMemo(() => {
    const count = renderedCount();
    const total = gridDims().totalTiles;
    if (count === 0) {
      return 'border-border bg-subtle text-muted';
    }
    if (count >= total && total > 0) {
      return 'border-ok/35 bg-ok/10 text-ok';
    }
    return 'border-accent/35 bg-accent/10 text-accent';
  });

  createEffect(() => {
    const entries = decodedTiles();
    const dims = gridDims();
    const canvas = canvasRef;
    if (!canvas) {
      return;
    }

    const canvasW = dims.tilesX * dims.tileW;
    const canvasH = dims.tilesY * dims.tileH;
    if (canvas.width !== canvasW) canvas.width = canvasW;
    if (canvas.height !== canvasH) canvas.height = canvasH;

    let ctx: CanvasRenderingContext2D | null = null;
    try {
      ctx = canvas.getContext('2d');
    } catch {
      return;
    }
    if (!ctx) {
      return;
    }

    // Dark observatory viewport for crisp fractal tile contrast across themes.
    ctx.fillStyle = '#0a1222';
    ctx.fillRect(0, 0, canvasW, canvasH);

    // Subtle dashed grid for pending tile slots.
    ctx.save();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.24)';
    ctx.lineWidth = 1;
    if (typeof ctx.setLineDash === 'function') {
      ctx.setLineDash([4, 4]);
    }
    for (let tx = 0; tx < dims.tilesX; tx += 1) {
      for (let ty = 0; ty < dims.tilesY; ty += 1) {
        const x = tx * dims.tileW;
        const y = ty * dims.tileH;
        ctx.strokeRect(
          x + 0.5,
          y + 0.5,
          Math.max(0, dims.tileW - 1),
          Math.max(0, dims.tileH - 1)
        );
      }
    }
    ctx.restore();

    for (const { tile, w, h, rgba } of entries) {
      let imageData: ImageData | null = null;
      if (typeof ImageData !== 'undefined') {
        try {
          imageData = new ImageData(rgba, w, h);
        } catch {
          imageData = null;
        }
      }
      if (!imageData && typeof ctx.createImageData === 'function') {
        try {
          const created = ctx.createImageData(w, h);
          created.data.set(rgba);
          imageData = created;
        } catch {
          imageData = null;
        }
      }
      if (!imageData) {
        continue;
      }

      const destX = tile.tileX * dims.tileW;
      const destY = tile.tileY * dims.tileH;
      if (typeof ctx.putImageData === 'function') {
        ctx.putImageData(imageData, destX, destY);
      }
    }
  });

  return (
    <div
      class="tg-mosaic flex flex-col gap-2.5 rounded-xl border border-border bg-elevated/60 p-3"
      data-rendered-tiles={renderedCount()}
      data-total-tiles={gridDims().totalTiles}
    >
      <div class="tg-mosaic-header flex flex-wrap items-center justify-between gap-2">
        <div class="tg-mosaic-title text-sm font-semibold text-ink">
          Mandelbrot Mosaic Preview
          <span class="ml-2 font-mono text-xs font-medium text-muted">
            ({gridDims().tilesX}x{gridDims().tilesY} grid)
          </span>
        </div>
        <span
          class={`tg-mosaic-badge inline-flex items-center rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold tabular-nums ${badgeToneClass()}`}
        >
          {renderedCount()} / {gridDims().totalTiles} tiles rendered
        </span>
      </div>

      <div class="tg-mosaic-frame relative w-full max-w-[560px] overflow-hidden rounded-lg border border-border-strong bg-subtle">
        <canvas
          ref={canvasRef}
          class="tg-mosaic-canvas block h-auto w-full [image-rendering:pixelated]"
          width={gridDims().tilesX * gridDims().tileW}
          height={gridDims().tilesY * gridDims().tileH}
          role="img"
          aria-label={`Mandelbrot mosaic canvas: ${renderedCount()} of ${gridDims().totalTiles} tiles rendered`}
        />
        <Show when={renderedCount() === 0}>
          <div class="tg-mosaic-empty pointer-events-none absolute inset-0 flex items-center justify-center bg-canvas/30 p-3 text-center text-xs font-medium text-muted">
            Awaiting completed Mandelbrot tiles from volunteer devices
          </div>
        </Show>
      </div>

      <div class="tg-mosaic-footer flex items-center gap-2.5">
        <div
          class="tg-mosaic-progress h-1.5 flex-1 overflow-hidden rounded-full border border-border bg-subtle"
          role="progressbar"
          aria-label="Mandelbrot mosaic tile completion"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(progress() * 100)}
        >
          <div
            class="h-full rounded-full bg-gradient-to-r from-accent to-ok transition-[width] duration-300"
            style={{ width: `${Math.round(progress() * 100)}%` }}
          />
        </div>
        <span class="font-mono text-xs tabular-nums text-muted">
          {formatPercent(progress())}
        </span>
      </div>
    </div>
  );
}
