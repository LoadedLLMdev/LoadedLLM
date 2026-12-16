import { useEffect, useRef } from 'react';

const palettes = [
  { bg: '#151a26', line: '131,169,250', tint: '#29395d' },
  { bg: '#141d21', line: '117,184,215', tint: '#233b46' },
  { bg: '#1b1a22', line: '190,161,231', tint: '#343045' },
  { bg: '#141a27', line: '113,156,255', tint: '#263860' },
  { bg: '#191d22', line: '174,193,227', tint: '#303844' },
  { bg: '#162023', line: '118,202,181', tint: '#243b3e' }
];

export function artIndex(key: string) {
  let hash = 2166136261;
  for (const char of key.toLowerCase()) hash = Math.imul(hash ^ char.codePointAt(0)!, 16777619);
  return hash >>> 0;
}

export function ModelArt({ seed = '', mode = 'card' }: { seed?: string; mode?: 'card' | 'empty' | 'strip' }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const signature = artIndex(seed);
  const index = signature % palettes.length;
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const palette = palettes[index];
    function draw() {
      if (!canvas) return;
      const { width, height } = canvas.getBoundingClientRect();
      if (!width || !height) return;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = width * ratio;
      canvas.height = height * ratio;
      const context = canvas.getContext('2d');
      if (!context) return;
      context.scale(ratio, ratio);
      const empty = mode === 'empty';
      const strip = mode === 'strip';
      const cx = width * (empty ? .5 : strip ? .63 : .58);
      const cy = height * (empty ? .52 : .53);
      const size = Math.min(width * (empty ? .34 : strip ? .57 : .25), height * (empty ? .57 : strip ? 1.67 : .65));
      if (!strip) {
        context.fillStyle = empty ? '#161e25' : palette.bg;
        context.fillRect(0, 0, width, height);
        const light = context.createRadialGradient(cx, height * .16, 0, cx, height * .16, width * .55);
        light.addColorStop(0, palette.tint);
        light.addColorStop(1, '#11171900');
        context.fillStyle = light;
        context.fillRect(0, 0, width, height);
      }
      context.fillStyle = `rgba(${palette.line},${strip ? .13 : .14})`;
      for (let x = 15; x < width; x += 14) {
        for (let y = 9; y < height; y += 14) {
          context.fillRect(x, y, x % 4 === 1 ? 1.15 : .8, 1);
        }
      }
      const phase = ((signature >>> 12) % 80) * .055;
      const shape = (signature >>> 22) % 4;
      const strands = empty ? 17 : 16;
      function point(u: number, v: number) {
        const twist = shape === 1 ? 2 : shape > 1 ? 3 : 1;
        const wave = Math.cos(v + twist * u + phase);
        const ring = (.74 + (shape === 3 ? .23 : .10) * Math.cos((shape + 2) * u + phase) + .24 * wave);
        const x = ring * Math.cos(u);
        const y = ring * Math.sin(u);
        const z = .24 * Math.sin(v + twist * u + phase) + .1 * Math.sin(u * 2 + phase);
        const projectedX = x * .89 - y * .31;
        const projectedY = x * .22 + y * .47 - z * .77;
        return [cx + projectedX * size, cy + projectedY * size, y];
      }
      if (shape === 2 && !empty) {
        for (let layer = 0; layer < 6; layer++) {
          const scale = 1 - layer * .13;
          context.beginPath();
          for (let i = 0; i <= 8; i++) {
            const a = i * Math.PI / 4;
            const radius = size * (i % 2 ? .59 : .91) * scale;
            const x = cx + Math.cos(a + layer * .22) * radius;
            const y = cy + Math.sin(a + layer * .22) * radius * .7;
            if (i) context.lineTo(x, y); else context.moveTo(x, y);
          }
          context.fillStyle = `rgba(${palette.line},${.055 + layer * .015})`;
          context.strokeStyle = `rgba(${palette.line},${.47 - layer * .051})`;
          context.lineWidth = .9;
          context.fill(); context.stroke();
        }
      } else for (let i = 0; i < strands; i++) {
        context.beginPath();
        for (let j = 0; j <= 120; j++) {
          const [x, y] = point(j * Math.PI / 60, i * 2 * Math.PI / strands);
          if (j) context.lineTo(x, y); else context.moveTo(x, y);
        }
        context.lineWidth = .65;
        context.strokeStyle = `rgba(${palette.line},${strip ? .16 : .29 + (i % 4) * .085})`;
        context.stroke();
      }
      for (let i = 0; i < 27; i++) {
        const [x, y, depth] = point((i * 2.39996) % (2 * Math.PI), (i % 9) * .78);
        context.fillStyle = `rgba(${palette.line},${strip ? .18 : depth > 0 ? .68 : .32})`;
        context.beginPath();
        context.arc(x, y, i % 4 === 0 ? 1.3 : .72, 0, 2 * Math.PI);
        context.fill();
      }
      context.strokeStyle = `rgba(${palette.line},${strip ? .10 : .18})`;
      context.setLineDash([4, 5]);
      context.beginPath();
      context.ellipse(cx, cy, size * 1.15, size * .62, -.20, 0, 2 * Math.PI);
      context.stroke();
      context.setLineDash([]);
    }
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    draw();
    return () => observer.disconnect();
  }, [signature, index, mode]);
  return <canvas ref={ref} className={`model-art art-${mode}`} aria-hidden="true" />;
}
