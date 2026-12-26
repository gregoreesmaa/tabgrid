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

  const badgeClass = createMemo(() => {
    const count = renderedCount();
    const total = gridDims().totalTiles;
    if (count === 0) return 'badge-muted';
    if (count >= total && total > 0) return 'badge-success';
    return 'badge-accent';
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

    // Background placeholder for pending tiles.
    ctx.fillStyle = '#0a1222';
    ctx.fillRect(0, 0, canvasW, canvasH);

    // Subtle dashed grid for pending tile slots.
    ctx.save();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.lineWidth = 1;
    if (typeof ctx.setLineDash === 'function') {
      ctx.setLineDash([4, 4]);
    }
    for (let tx = 0; tx < dims.tilesX; tx += 1) {
      for (let ty = 0; ty < dims.tilesY; ty += 1) {
        const x = tx * dims.tileW;
        const y = ty * dims.tileH;
        ctx.strokeRect(x + 0.5, y + 0.5, Math.max(0, dims.tileW - 1), Math.max(0, dims.tileH - 1));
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
      class="tg-mosaic"
      data-rendered-tiles={renderedCount()}
      data-total-tiles={gridDims().totalTiles}
      style={{
        display: 'flex',
        'flex-direction': 'column',
        gap: '10px'
      }}
    >
      <div
        class="tg-mosaic-header"
        style={{
          display: 'flex',
          'align-items': 'center',
          'justify-content': 'space-between',
          gap: '10px',
          'flex-wrap': 'wrap'
        }}
      >
        <div
          class="tg-mosaic-title"
          style={{
            'font-size': '0.86rem',
            'font-weight': 700,
            color: 'var(--text)'
          }}
        >
          Mandelbrot Mosaic Preview
          <span
            style={{
              'margin-left': '8px',
              'font-weight': 500,
              'font-size': '0.78rem',
              color: 'var(--text-muted)'
            }}
          >
            ({gridDims().tilesX}x{gridDims().tilesY} grid)
          </span>
        </div>
        <span
          class={`badge tg-mosaic-badge ${badgeClass()}`}
          style={{ 'font-variant-numeric': 'tabular-nums' }}
        >
          {renderedCount()} / {gridDims().totalTiles} tiles rendered
        </span>
      </div>

      <div
        class="tg-mosaic-frame"
        style={{
          position: 'relative',
          width: '100%',
          'max-width': '560px',
          'border-radius': 'var(--radius-sm)',
          overflow: 'hidden',
          border: '1px solid var(--border-strong)',
          background: '#070b14'
        }}
      >
        <canvas
          ref={canvasRef}
          class="tg-mosaic-canvas"
          width={gridDims().tilesX * gridDims().tileW}
          height={gridDims().tilesY * gridDims().tileH}
          role="img"
          aria-label={`Mandelbrot mosaic canvas: ${renderedCount()} of ${gridDims().totalTiles} tiles rendered`}
          style={{
            display: 'block',
            width: '100%',
            height: 'auto',
            'image-rendering': 'pixelated'
          }}
        />
        <Show when={renderedCount() === 0}>
          <div
            class="tg-mosaic-empty"
            style={{
              position: 'absolute',
              inset: 0,
              display: 'flex',
              'align-items': 'center',
              'justify-content': 'center',
              'font-size': '0.8rem',
              color: 'var(--text-dim)',
              'pointer-events': 'none',
              padding: '12px',
              'text-align': 'center'
            }}
          >
            Awaiting completed Mandelbrot tiles from volunteer devices
          </div>
        </Show>
      </div>

      <div
        class="tg-mosaic-footer"
        style={{
          display: 'flex',
          'align-items': 'center',
          gap: '10px'
        }}
      >
        <div
          class="progress-track tg-mosaic-progress"
          role="progressbar"
          aria-label="Mandelbrot mosaic tile completion"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(progress() * 100)}
          style={{ flex: 1, height: '6px' }}
        >
          <div
            class="progress-fill"
            style={{ width: `${Math.round(progress() * 100)}%` }}
          />
        </div>
        <span
          class="mono"
          style={{
            'font-size': '0.76rem',
            'font-variant-numeric': 'tabular-nums',
            color: 'var(--text-muted)'
          }}
        >
          {formatPercent(progress())}
        </span>
      </div>
    </div>
  );
}
