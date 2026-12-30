'use strict';

/* Draws the network as circles and lines, with activity recorded from the real one. */

const INK = { text: '#eaf2ff', muted: '#aab7ca', dark: '#24344d', active: '94 227 154', own: '#d28e05', other: '#338ced' };
const FORWARD_MS = 3600;
const BACKWARD_MS = 2200;
const DISC_INPUTS = 144;

/* Every layer is a list of { x, y, r, level }, where level 0 is silent and 1 is fully active. */
function placeLayers(cells, state, width, height, narrow) {
  const point = (main, cross) => (narrow ? { x: cross, y: main } : { x: main, y: cross });
  const length = narrow ? height : width;
  const breadth = narrow ? width : height - 54;
  const offset = narrow ? 0 : 54;
  const spread = (count, index, from = 0, to = breadth) => offset + from + ((index + 0.5) * (to - from)) / count;

  const step = narrow ? 11 : 12;
  const plane = (player, left, top, color) => cells.flatMap((line, r) => line.map((value, c) => ({
    x: left + c * step, y: top + r * step, r: 4, level: value === player ? 1 : 0, color,
  })));
  const second = narrow ? [width / 2 + 24, 54] : [8, 196];
  const open = narrow ? [40, 12] : [8, 38];
  const input = [
    ...plane(1, narrow ? width / 2 - 24 - 8 * step : 8, narrow ? 54 : 70, INK.own),
    ...plane(-1, second[0], second[1], INK.other),
    ...cells[0].map((value, c) => ({ x: open[0] + c * step, y: open[1], r: 4, level: value ? 0 : 1 })),
  ];

  const start = narrow ? 200 : 178;
  const gap = (length - start - (narrow ? 60 : 104)) / (state.layers.length + 1);
  const row = (levels, order, from, to) => levels.map((level, i) => ({
    ...point(start + order * gap, spread(levels.length, i, from, to)), r: narrow ? 6 : 8, level,
  }));
  const split = breadth * 0.84;
  const depth = state.layers.length;
  const answers = state.policy.map((level, i) => ({ ...point(start + (depth + 1) * gap, spread(9, i, 0, split)), r: 10, level }));
  answers.push({ ...point(start + (depth + 1) * gap, spread(1, 0, split, breadth)), r: 10, level: Math.abs(state.value) });
  return [
    input,
    ...state.layers.map((levels, order) => row(levels, order, 0, breadth)),
    [...row(state.policyHead, depth, 0, split), ...row(state.valueHead, depth, split, breadth)],
    answers,
  ];
}

/* The discs feed the first layer. At the end, one head serves the columns and one the outlook. */
function isConnected(layers, order, from, to, policyNodes) {
  if (order === 0) return from < DISC_INPUTS;
  return order !== layers.length - 2 || (from < policyNodes) === (to < 9);
}

function drawNetwork(canvas, cells, state, { target = null, direction = 'still' } = {}) {
  const width = canvas.clientWidth;
  const narrow = width < 600;
  const height = narrow ? 700 : 400;
  const ratio = Math.max(1, window.devicePixelRatio);
  [canvas.width, canvas.height] = [width * ratio, height * ratio];
  const context = canvas.getContext('2d');
  context.scale(ratio, ratio);
  const layers = placeLayers(cells, state, width, height, narrow);
  const last = layers.length - 1;
  const heads = layers[last - 1].slice(0, state.policyHead.length);
  const [open, head] = [layers[0][narrow ? DISC_INPUTS : layers[0].length - 1], heads[0]];
  const shortcut = narrow
    ? [open, { x: 4, y: open.y }, { x: 4, y: head.y - 24 }]
    : [open, { x: head.x - 34, y: open.y }];

  const line = (a, b, share, style, thickness) => {
    context.strokeStyle = style;
    context.lineWidth = thickness;
    context.beginPath();
    context.moveTo(a.x, a.y);
    context.lineTo(a.x + (b.x - a.x) * share, a.y + (b.y - a.y) * share);
    context.stroke();
  };
  const circle = ({ x, y }, radius, fill, stroke) => {
    context.beginPath();
    context.arc(x, y, radius, 0, 2 * Math.PI);
    if (fill) {
      context.fillStyle = fill;
      context.fill();
    }
    if (stroke) {
      context.strokeStyle = stroke;
      context.lineWidth = 2;
      context.stroke();
    }
  };
  const write = (text, x, y, align, color = INK.muted, size = 13, weight = 400) => {
    context.font = `${weight} ${size}px system-ui, sans-serif`;
    context.fillStyle = color;
    context.textAlign = align;
    context.fillText(text, x, y);
  };

  /* reached: how many layers the signal has passed; returning: the same for the correction. */
  const paint = (reached, returning) => {
    context.clearRect(0, 0, width, height);
    for (let order = 0; order < last; order++) {
      const share = Math.max(0, Math.min(1, reached - order));
      const back = Math.max(0, Math.min(1, returning - (last - 1 - order)));
      layers[order].forEach((a, i) => layers[order + 1].forEach((b, j) => {
        if (!isConnected(layers, order, i, j, state.policyHead.length)) return;
        if (order > 0) line(a, b, 1, 'rgb(48 67 95 / .35)', 1);
        const strength = a.level * (order + 1 === last ? Math.sqrt(b.level) : b.level);
        if (share > 0 && strength > 0.03) line(a, b, share, `rgb(${INK.active} / ${(order ? 0.75 : 0.22) * strength})`, 1 + strength);
        if (order > 0 && back > 0 && back < 1) line(b, a, back, `rgb(234 242 255 / ${0.12 + 0.4 * strength})`, 1);
      }));
    }
    drawShortcut(reached);
    layers.forEach((layer, order) => layer.forEach((node, i) => {
      const lit = Math.max(0, Math.min(1, (reached - order) * 3 + (order === 0 ? 1 : 0)));
      circle(node, node.r, order === 0 && node.level === 0 ? '#1a2740' : INK.dark);
      if (node.level * lit > 0) circle(node, node.r, node.color ?? `rgb(${INK.active} / ${node.level * lit})`);
      if (order === last) labelAnswer(node, i, lit);
    }));
    if (!narrow) {
      write('Input', 0, 14, 'left', INK.text, 14, 600);
      write('First layer and 8 blocks', (layers[1][0].x + layers[last - 2][0].x) / 2, 14, 'center', INK.text, 14, 600);
      write('2 heads', layers[last - 1][0].x, 14, 'center', INK.text, 14, 600);
      write('Answer', width, 14, 'right', INK.text, 14, 600);
      write('orange discs', 4, 174, 'left');
      write('blue discs', 4, 300, 'left');
      write('open columns', 116, 32, 'left');
    } else {
      write('orange discs', width / 2 - 24, 42, 'right');
      write('blue discs', width / 2 + 20, 42, 'left');
      write('open columns', 140, 16, 'left');
    }
  };

  /* The open columns skip the layers and go straight to the head that picks a column. */
  const drawShortcut = (reached) => {
    const end = shortcut.at(-1);
    shortcut.slice(1).forEach((b, i) => {
      line(shortcut[i], b, 1, '#30435f', 1.5);
      const share = Math.min(1, reached / (last - 1.5) * (shortcut.length - 1) - i);
      if (share > 0) line(shortcut[i], b, share, `rgb(${INK.active} / .8)`, 1.5);
    });
    heads.forEach((node) => {
      line(end, node, 1, 'rgb(48 67 95 / .6)', 1);
      const share = Math.max(0, Math.min(1, (reached - last + 1.5) * 2));
      if (share > 0) line(end, node, share, `rgb(${INK.active} / .35)`, 1);
    });
  };

  const labelAnswer = (node, i, lit) => {
    const outlook = i === 9;
    const wanted = target && (outlook ? target.value : target.policy[i]);
    if (target && Math.abs(wanted) > 0.5) circle(node, node.r + 4, null, INK.text);
    const value = outlook ? `${state.value > 0 ? '+' : ''}${state.value.toFixed(1)}` : `${Math.round(state.policy[i] * 100)}%`;
    const name = outlook ? 'win?' : String(i + 1);
    const color = target && Math.abs(wanted) > 0.5 ? INK.text : INK.muted;
    if (narrow) {
      write(name, node.x, node.y + 28, 'center', INK.muted, 12);
      if (lit > 0) write(value, node.x, node.y + 44, 'center', color, 11, 600);
    } else {
      write(name, node.x + 20, node.y + 5, 'left', INK.muted);
      if (lit > 0) write(value, width, node.y + 5, 'right', color, 14, 600);
    }
  };

  if (direction === 'still') return paint(last + 1, 0);
  const begin = performance.now();
  const tick = (now) => {
    if (!canvas.isConnected) return;
    const progress = Math.max(0, now - begin) / (direction === 'forward' ? FORWARD_MS : BACKWARD_MS);
    if (direction === 'forward') paint(Math.min(1, progress) * (last + 0.4), 0);
    else paint(last + 1, Math.min(1, progress) * last);
    if (progress < 1) requestAnimationFrame(tick);
  };
  tick(begin);
}
