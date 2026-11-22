function plotCleanedTrace(displayed) {
  if (!displayed || document.getElementById("recording").hidden) return;
  const canvas = document.getElementById("trace");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const left = 54, right = width - 20, bottom = height - 24;
  const traces = displayed.traces;
  const amplitude = Math.max(1, ...traces.flat().map(Math.abs));
  ctx.font = "11px monospace";
  ctx.lineWidth = 1;
  for (let second = 0; second <= 5; second++) {
    const x = left + second / 5 * (right - left);
    ctx.strokeStyle = "#31505a";
    ctx.beginPath();
    ctx.moveTo(x, 12);
    ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.fillStyle = "#c4d6db";
    ctx.textAlign = "center";
    ctx.fillText(second + "s", x, height - 7);
  }
  traces.forEach((series, index) => {
    const center = 17 + (index + 0.5) * (bottom - 17) / traces.length;
    ctx.fillStyle = "#c4d6db";
    ctx.textAlign = "left";
    ctx.fillText(displayed.trace_channels[index], 11, center + 3);
    ctx.strokeStyle = ["#8cebd0", "#78c9ed", "#e5ca91"][index];
    ctx.beginPath();
    series.forEach((value, sampleIndex) => {
      const x = left + sampleIndex / displayed.trace_rate / 5 * (right - left);
      const y = center - value / amplitude * 25;
      if (sampleIndex === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}
