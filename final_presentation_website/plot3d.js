"use strict";

class ProjectionView {
  constructor(canvas, tooltip) {
    this.canvas = canvas;
    this.tooltip = tooltip;
    this.initial();
    this.items = [];
    this.axes = ["z₁", "z₂", "z₃"];
    this.hover = [];
    this.canvas.addEventListener("pointerdown", e => {
      this.drag = [e.clientX, e.clientY];
      this.canvas.setPointerCapture(e.pointerId);
      this.tooltip.hidden = true;
    });
    this.canvas.addEventListener("pointerup", () => { this.drag = null; });
    this.canvas.addEventListener("pointercancel", () => { this.drag = null; });
    this.canvas.addEventListener("pointerleave", () => { this.tooltip.hidden = true; });
    this.canvas.addEventListener("pointermove", e => this.move(e));
    this.canvas.addEventListener("wheel", e => {
      e.preventDefault();
      this.zoom = Math.max(.56, Math.min(2.8, this.zoom * Math.exp(-e.deltaY / 600)));
      this.draw();
    }, {passive:false});
    this.canvas.addEventListener("dblclick", () => { this.initial(); this.draw(); });
    canvas.tabIndex = 0;
    canvas.addEventListener("keydown", e => {
      if (!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown","Home"].includes(e.key)) return;
      e.preventDefault();
      if (e.key === "Home") this.initial();
      this.yaw += e.key === "ArrowLeft" ? -.12 : e.key === "ArrowRight" ? .12 : 0;
      this.pitch = Math.max(.12, Math.min(1.42, this.pitch +
        (e.key === "ArrowUp" ? .1 : e.key === "ArrowDown" ? -.1 : 0)));
      this.draw();
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  initial() {
    this.yaw = -.63;
    this.pitch = .74;
    this.zoom = 1;
  }

  frame(items, axes, options = {}) {
    this.items = items;
    this.axes = axes;
    this.options = options;
    this.draw();
  }

  move(e) {
    if (this.drag) {
      this.yaw += (e.clientX - this.drag[0]) * .011;
      this.pitch = Math.min(1.52, Math.max(.08, this.pitch - (e.clientY - this.drag[1]) * .010));
      this.drag = [e.clientX, e.clientY];
      this.draw();
      return;
    }
    const rect = this.canvas.getBoundingClientRect(), x = e.clientX - rect.left, y = e.clientY - rect.top;
    let closest, distance = 15;
    for (const hit of this.hover) {
      const gap = Math.hypot(hit.point[0] - x, hit.point[1] - y);
      if (gap < distance) { closest = hit; distance = gap; }
    }
    this.tooltip.hidden = !closest;
    if (closest) {
      this.tooltip.textContent = closest.label;
      this.tooltip.style.left = Math.max(3, Math.min(x + 12, rect.width - this.tooltip.offsetWidth - 3)) + "px";
      this.tooltip.style.top = Math.max(4, y - 38) + "px";
    }
  }

  draw() {
    if (!this.options || !this.canvas.clientWidth || !this.canvas.clientHeight) return;
    const {ctx, width, height} = canvasFrame(this.canvas);
    const span = Math.max(.12, this.options.span || 1);
    const scale = .34 * Math.min(width, height) * this.zoom / span;
    const cx = Math.cos(this.yaw), sx = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const proj = ([x,y,z]) => {
      const horizontal = x * cx - y * sx;
      const depth = x * sx + y * cx;
      return [width * .51 + horizontal * scale,
        height * .56 - (z * cp - depth * sp) * scale, depth * cp + z * sp];
    };
    this.hover = [];
    ctx.fillStyle = chartColor("#5a6d89");
    ctx.textAlign = "left";
    for (const [i, label] of this.axes.entries()) {
      const a = [0,0,0], b = [0,0,0];
      if (i < 2 || !this.options.surface) a[i] = -span;
      b[i] = span * 1.05;
      stroke(ctx, [proj(a),proj(b)], "#a6b7d4", 1);
      const [x,y] = proj(b);
      ctx.fillText(label, Math.max(8, Math.min(width - ctx.measureText(label).width - 7, x + 5)),
        Math.max(10, Math.min(height - 10, y)));
    }
    if (this.options.surface) {
      const grid = this.items;
      const mapped = grid.map(row => row.map(cell => proj(cell.p)));
      const tiles = [];
      for (let i = 0; i < grid.length - 1; i++) {
        for (let j = 0; j < grid[i].length - 1; j++) {
          const vertices = [mapped[i][j],mapped[i+1][j],mapped[i+1][j+1],mapped[i][j+1]];
          const height = (grid[i][j].p[2] + grid[i+1][j+1].p[2]) / 2;
          tiles.push({vertices,height,depth:vertices.reduce((s,p) => s + p[2],0)});
        }
      }
      tiles.sort((a,b) => a.depth - b.depth);
      for (const tile of tiles) {
        const t = Math.max(0, Math.min(1, tile.height / span));
        ctx.fillStyle = "hsl(" + (220 - 30 * t) + " 70% " + (87 - 45 * t) + "%)";
        ctx.strokeStyle = "#719dd44d";
        ctx.lineWidth = .5;
        ctx.beginPath();
        tile.vertices.forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
      grid.forEach((row,i) => row.forEach((cell,j) => this.hover.push({point:mapped[i][j],label:cell.label})));
    } else {
      const ordered = this.items.slice().sort((a,b) => Number(a.primary) - Number(b.primary));
      for (const item of ordered) {
        const points = item.points.map(v => proj(v.xyz));
        stroke(ctx, points, item.color, item.primary ? 2.45 : 1.4, item.dashed ? [5,4] : []);
        points.forEach((p,i) => {
          if (item.hover !== false) this.hover.push({point:p,label:item.points[i].label});
        });
        if (points.length > 1 && item.arrow !== false) {
          const tip = points.at(-1), start = item.tangentStart ? proj(item.tangentStart) : points.at(-2);
          const dx = tip[0]-start[0], dy = tip[1]-start[1], length = Math.hypot(dx,dy);
          if (length > .25) {
            const d = item.primary ? 11 : 8, u = dx / length, v = dy / length;
            ctx.fillStyle = item.color;
            ctx.beginPath();
            ctx.moveTo(tip[0],tip[1]); ctx.lineTo(tip[0]-d*u+d*.45*v,tip[1]-d*v-d*.45*u);
            ctx.lineTo(tip[0]-d*u-d*.45*v,tip[1]-d*v+d*.45*u); ctx.closePath(); ctx.fill();
          }
        }
        if (points.length && item.primary) {
          const [x,y] = points.at(-1);
          ctx.fillStyle = item.color;
          ctx.beginPath();ctx.arc(x,y,4,0,2*Math.PI);ctx.fill();
          ctx.fillText(item.name,x+8,y-7);
        }
      }
    }
    ctx.fillStyle = chartColor("#52627b");
    ctx.textAlign = "left";
    ctx.fillText("Drag to rotate · Scroll to zoom · Double-click to reset", 12, height - 13);
  }
}
