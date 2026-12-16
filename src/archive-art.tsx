import { useEffect, useRef } from 'react';

// Cross-sections of a trefoil tube. Precompute the local frames, then rotate
// the mesh and draw its rings from back to front with perspective projection.
function makeKnot() {
  const tau = 2 * Math.PI;
  function point(t: number) {
    return [Math.sin(t) + 2*Math.sin(2*t), Math.cos(t) - 2*Math.cos(2*t), -Math.sin(3*t)];
  }
  return Array.from({length: 216}, (_, i) => {
    const t = tau*i/216;
    const center = point(t);
    const tangent = point(t+.001).map((x,k) => (x-center[k]) * 1000);
    const [x,y,z] = tangent.map(v => v/Math.hypot(...tangent));
    const r = Math.hypot(x,y);
    const u = [-y/r,x/r,0], v = [-x*z/r,-y*z/r,r];
    const ring = Array.from({length: 36}, (_, j) => {
      const a = tau*j/36;
      return center.map((c,k) => c + .61*(u[k]*Math.cos(a) + v[k]*Math.sin(a)));
    });
    return {center,ring,t,depth:0};
  });
}

export function ArchiveArt({running}: {running:boolean}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const speed = useRef(1);
  useEffect(() => { speed.current = running ? 2.3 : 1; }, [running]);
  useEffect(() => {
    const el = canvas.current!;
    const context = el.getContext('2d');
    if (!context) return;
    const ctx = context;
    const rings = makeKnot();
    const motion = matchMedia('(prefers-reduced-motion: reduce)');
    let frame = 0, last = 0, time = 0, width = 0, height = 0, visible = false;
    let dx = 0, dy = 0, yaw = 0, pitch = 0;
    function draw(now: number) {
      frame = 0;
      if (!visible || !width || !height || document.hidden) return;
      if (!motion.matches) frame = requestAnimationFrame(draw);
      if (last && now-last < 32 && !motion.matches) return;
      time += Math.min(65,now-last)*.001*speed.current;
      last = now;
      yaw += (dx-yaw)*.1;
      pitch += (dy-pitch)*.1;
      const a = .26 + yaw + .42*Math.sin(time*.42), b = -.29 + pitch + .18*Math.cos(time*.6);
      const ca=Math.cos(a), sa=Math.sin(a), cb=Math.cos(b), sb=Math.sin(b);
      const scale = Math.min(width,height)*.113;
      const depth = ([x,y,z]:number[]) => (z*ca-x*sa)*cb+y*sb;
      for (const ring of rings) ring.depth = depth(ring.center);
      rings.sort((a,b)=>a.depth-b.depth);
      ctx.clearRect(0,0,width,height);
      ctx.save();
      ctx.translate(width*.5,height*.5);
      ctx.rotate(.31 + time*.085);
      for (const ring of rings) {
        const light = Math.max(0,Math.min(1,.54+ring.depth*.24));
        const pulse = Math.pow(.5+.5*Math.cos(3*ring.t-time*1.9),9);
        ctx.beginPath();
        for(const p of ring.ring) {
          const [x,y,z] = p;
          const k = scale*12/(12-depth(p));
          ctx.lineTo((x*ca+z*sa)*k,(y*cb-(z*ca-x*sa)*sb)*k);
        }
        ctx.closePath();
        ctx.fillStyle='rgba(29,2,9,.32)';
        ctx.fill();
        ctx.lineWidth=Math.max(.85,scale*.028);
        ctx.strokeStyle=`rgba(${120+light*135},${12+light*40+pulse*114},${28+light*38+pulse*96},${.48+light*.47})`;
        ctx.stroke();
      }
      ctx.restore();
    }
    function schedule() {
      cancelAnimationFrame(frame);
      last = 0;
      frame = requestAnimationFrame(draw);
    }
    const resize = new ResizeObserver(() => {
      width=el.clientWidth; height=el.clientHeight;
      const ratio=Math.min(2,devicePixelRatio);
      el.width=Math.round(width*ratio); el.height=Math.round(height*ratio);
      ctx.setTransform(ratio,0,0,ratio,0,0);
      schedule();
    });
    const observer=new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;schedule()});
    function move(event: PointerEvent) {
      if (motion.matches) return;
      dx=(event.offsetX/width-.5)*1.3;
      dy=(event.offsetY/height-.5)*1.1;
    }
    function reset() { dx=dy=0; }
    observer.observe(el); resize.observe(el);
    el.addEventListener('pointermove',move);
    el.addEventListener('pointerleave',reset);
    motion.addEventListener('change',schedule);
    document.addEventListener('visibilitychange',schedule);
    return () => {
      cancelAnimationFrame(frame); observer.disconnect(); resize.disconnect();
      el.removeEventListener('pointermove',move);
      el.removeEventListener('pointerleave',reset);
      motion.removeEventListener('change',schedule);
      document.removeEventListener('visibilitychange',schedule);
    };
  },[]);
  return <canvas ref={canvas} className={`archive-art ${running?'processing':''}`} aria-hidden="true"/>;
}
