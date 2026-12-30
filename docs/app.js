'use strict';

const DATA = window.LINE4_DATA;
const COLUMNS = 9;
const ROWS = 8;
const GAMES = 288;
const PUBLISHED_SCORE = 75.1;
const byId = (id) => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

/* Board: cells[row][column] is 1 for the network, -1 for the other side, row 0 on top. */

function readBoard(rows, toMove) {
  return rows.map((row) => [...row].map((c) => (c === '.' ? 0 : (c === 'X' ? 1 : -1) * toMove)));
}

function drop(cells, column, player) {
  const row = cells.findLastIndex((line) => line[column] === 0);
  const next = cells.map((line) => [...line]);
  next[row][column] = player;
  return { cells: next, row };
}

function winningCells(cells) {
  const found = new Set();
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLUMNS; c++) {
      for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
        const line = [0, 1, 2, 3].map((i) => [r + dr * i, c + dc * i]);
        if (cells[r][c] && line.every(([y, x]) => cells[y]?.[x] === cells[r][c])) {
          line.forEach(([y, x]) => found.add(y * COLUMNS + x));
        }
      }
    }
  }
  return found;
}

function drawBoard(element, cells, { imagined = [], last = null, animate = false } = {}) {
  const wins = winningCells(cells);
  const discs = cells.flatMap((line, r) => line.map((player, c) => {
    const disc = document.createElement('i');
    if (player) disc.className = player > 0 ? 'own' : 'other';
    if (wins.has(r * COLUMNS + c)) disc.classList.add('win');
    if (last && last.row === r && last.column === c) {
      disc.classList.add('last');
      if (animate) {
        disc.classList.add('drop');
        disc.style.setProperty('--row', r + 1);
      }
    }
    const order = imagined.findIndex((m) => m.row === r && m.column === c);
    if (order >= 0) {
      disc.className = `imagined ${imagined[order].player > 0 ? 'own' : 'other'}`;
      disc.textContent = order + 1;
    }
    return disc;
  }));
  element.replaceChildren(...discs);
  element.setAttribute('role', 'img');
  const count = (player) => cells.flat().filter((value) => value === player).length;
  element.setAttribute('aria-label', `Board with ${count(1)} discs of the network and ${count(-1)} of the other side`);
}

/* Shared by all animations: step through frames by hand or automatically. */

function makePlayer(name, frameCount, delay, show, onEnd = () => false) {
  const [play, back, next] = ['play', 'back', 'next'].map((action) => byId(`${name}-${action}`));
  let frame = 0;
  let timer = null;
  const atEnd = () => frame === frameCount() - 1;
  const label = () => {
    if (timer) play.textContent = 'Pause';
    else play.textContent = atEnd() ? 'Replay' : 'Play';
    back.disabled = frame === 0;
    next.disabled = atEnd();
  };
  const go = (target) => {
    const forward = target === frame + 1;
    frame = Math.max(0, Math.min(frameCount() - 1, target));
    show(frame, forward);
  };
  const stop = () => {
    clearTimeout(timer);
    timer = null;
  };
  const schedule = () => {
    timer = setTimeout(() => {
      timer = null;
      if (atEnd() && onEnd()) return;
      if (!atEnd()) {
        go(frame + 1);
        schedule();
      }
      label();
    }, delay(frame));
  };
  const jump = (target) => {
    stop();
    go(target);
    label();
  };
  const start = () => {
    jump(atEnd() ? 0 : frame);
    schedule();
    label();
  };
  play.addEventListener('click', () => (timer ? jump(frame) : start()));
  back.addEventListener('click', () => jump(frame - 1));
  next.addEventListener('click', () => jump(frame + 1));
  return { jump, start };
}

/* Training loop: one real position on its way through the four steps */

const { lesson, learning } = DATA;
const lessonFrames = framesOf(lesson, 1);
const lessonMove = lesson.policy.indexOf(Math.max(...lesson.policy));
const lessonCells = lessonFrames[lesson.turn].cells;
const PHASES = 3;

function make(tag, className = '', text = '') {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

function boardOf(cells, options) {
  const board = make('div', 'board');
  drawBoard(board, cells, options);
  return board;
}

function showPlay(stage, frame, forward) {
  const { cells, last } = lessonFrames[frame];
  stage.append(boardOf(cells, { last, animate: forward }));
  if (frame === 0) return 'A few random moves set up the board. From here on, the same network plays both colors.';
  if (frame === lessonFrames.length - 1) return `Four in a row: ${last.player > 0 ? 'orange' : 'blue'} wins. The game is over and its positions are ready to learn from.`;
  if (frame === lesson.turn) return `Remember this position. Orange is to move, and blue threatens to win in ${columnName(lessonMove)}.`;
  return `Move ${frame} of ${lesson.moves.length}: ${last.player > 0 ? 'orange' : 'blue'} plays ${columnName(last.column)}.`;
}

function showRemember(stage, frame) {
  const side = make('div', 'facts');
  const facts = [
    `Lesson 1: the search chose ${columnName(lessonMove)}.`,
    `Lesson 2: orange, the player to move, ${lesson.value > 0 ? 'won' : 'lost'} the game.`,
  ];
  facts.slice(0, frame).forEach((fact) => side.append(make('p', 'fact', fact)));
  if (frame < 3) {
    stage.append(boardOf(lessonCells), side);
    return ['This is the position from the game. What can it teach?', 'The search looked ahead and found the block. The network should learn to see it at once.', 'The end of the game shows who was really better here. The network should learn to predict it.'][frame];
  }
  const mirrored = boardOf(lessonCells.map((line) => [...line].reverse()));
  mirrored.classList.add('mirrored');
  stage.append(boardOf(lessonCells), mirrored);
  return `The mirror image is just as true: there the block is in ${columnName(COLUMNS - 1 - lessonMove)}. Two examples for the price of one.`;
}

function showLearn(stage, frame, forward) {
  const now = learning[Math.floor(frame / PHASES)];
  const phase = frame % PHASES;
  const network = make('div', 'network');
  const input = make('div');
  input.append(make('h4', '', 'Position'), boardOf(lessonCells));
  const canvas = make('canvas', 'graph');
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', 'Drawing of the network: signals pass from the input through the layers to the answers');
  network.append(input, canvas);
  stage.append(network);
  const direction = phase === 0 ? 'forward' : 'backward';
  drawNetwork(canvas, lessonCells, now, {
    target: phase > 0 ? lesson : null,
    direction: forward && !calm && phase !== 1 ? direction : 'still',
  });

  const share = percent(now.policy[lessonMove]);
  const seen = now.examples === 0 ? 'Before any training' : `After ${now.examples.toLocaleString('en')} example positions`;
  const overall = now === learning.at(-1) ? ` Of ${DATA.blocks} such blocks in games it never saw, it now finds ${percent(now.blocksFound)}, up from ${percent(learning[0].blocksFound)}.` : '';
  if (phase === 0) return `${seen}: the position enters as 153 zeros and ones and passes through every layer. At the end, the block in ${columnName(lessonMove)} gets ${share}.${overall}`;
  if (phase === 1) return `Compare: the white rings mark the right answers from the game. The block in ${columnName(lessonMove)} should get 100%, not ${share}. That gap is the error.`;
  return 'Correct: the error flows back, and each of the 969,152 weights is changed a little to make it smaller. Then come the next examples.';
}

function showMeasure(stage, frame) {
  const { wins, draws, losses, points, round } = DATA.progress[frame];
  const dots = make('div', 'dots');
  const kinds = [...Array(wins).fill('own'), ...Array(draws).fill('draw'), ...Array(losses).fill('other')];
  dots.append(...kinds.map((kind) => make('i', kind)));
  const side = make('div', 'facts');
  side.append(make('p', 'big', `${((100 * points) / GAMES).toFixed(1)}%`));
  [['own', `${wins} wins`], ['draw', `${draws} draws`], ['other', `${losses} losses`]].forEach(([kind, text]) => {
    const line = make('p', 'key');
    line.append(make('i', `disc ${kind}`), text);
    side.append(line);
  });
  stage.append(dots, side);
  return round === 0 ? 'Each dot is one game. Without training, the network loses almost all of them.' : `After ${round} ${round === 1 ? 'round' : 'rounds'} of training.`;
}

const STEPS = [
  { title: 'Play', hint: 'against itself', delay: () => 420, frames: lessonFrames.length, show: showPlay,
    about: 'The network plays both sides of thousands of games. Before every move, a search looks ahead and usually finds something better than the first guess.' },
  { title: 'Remember', hint: 'every position', delay: () => 3600, frames: 4, show: showRemember,
    about: 'Every position is saved with two lessons: what the search preferred and who won in the end.' },
  { title: 'Learn', hint: 'on a graphics card', delay: (frame) => [5600, 4200, 3600][frame % PHASES], frames: (learning.length - 1) * PHASES + 1, show: showLearn,
    about: 'Here a new network learns from the saved games. This game is a clear example from the ones kept out of its lessons, so it cannot simply memorize the answer. The drawing shows 8 of the 80 detectors at each step. Bright circles are active, and a line lights up when both its ends are.' },
  { title: 'Measure', hint: 'against an outsider', delay: () => 1300, frames: DATA.progress.length, show: showMeasure,
    about: 'The network plays 288 games against a classic program that never learns. This shows whether it really became stronger, and not just better at beating itself.' },
];
let loopStep = 0;

function showLoop(frame, forward) {
  const stage = byId('loop-stage');
  stage.replaceChildren();
  byId('loop-text').textContent = STEPS[loopStep].show(stage, frame, forward);
}

function chooseStep(index) {
  loopStep = index;
  [...byId('loop').children].forEach((button, i) => button.setAttribute('aria-pressed', i === index));
  byId('loop-title').textContent = `${STEPS[index].title} ${STEPS[index].hint}`;
  byId('loop-about').textContent = STEPS[index].about;
  loopPlayer.jump(0);
}

function continueLoop() {
  if (loopStep === STEPS.length - 1) return false;
  chooseStep(loopStep + 1);
  loopPlayer.start();
  return true;
}

/* Search */

const search = DATA.search;
const searchCells = readBoard(search.rows, search.toMove);
const columnName = (column) => `column ${column + 1}`;
const percent = (share) => `${Math.round(share * 100)}%`;
const signed = (value) => (value > 0 ? '+' : '') + value.toFixed(1).replace('-0.0', '0.0');
const favourite = search.moves[search.guess.indexOf(Math.max(...search.guess))];

function searchStory(frame) {
  if (frame === 0) {
    return `The network's first guess is ${columnName(favourite)}, with ${percent(Math.max(...search.guess))}. Is that really the best move?`;
  }
  if (frame > search.steps.length) {
    return `Decision: ${columnName(search.chosen)}, not ${columnName(favourite)}. This choice is what the network will learn from.`;
  }
  const { line } = search.steps[frame - 1];
  const first = line[0];
  if (line.length === 1) return `What if I play ${columnName(first)}? The network judges the new position.`;
  const replies = line.slice(1).map((column) => column + 1).join(', then ');
  return `What if I play ${columnName(first)}, and the game continues with ${replies}?`;
}

function showSearch(frame, forward) {
  const total = search.steps.length;
  const step = search.steps[Math.min(frame, total) - 1];
  const done = frame > total;
  if (done) {
    const { cells, row } = drop(searchCells, search.chosen, 1);
    drawBoard(byId('search-board'), cells, { last: { row, column: search.chosen }, animate: forward });
  } else {
    let cells = searchCells;
    const imagined = (step?.line ?? []).map((column, index) => {
      const player = index % 2 ? -1 : 1;
      const result = drop(cells, column, player);
      cells = result.cells;
      return { row: result.row, column, player };
    });
    drawBoard(byId('search-board'), searchCells, { imagined });
  }
  const rows = [
    ['First guess', (i) => percent(search.guess[i]), favourite],
    ['Tries', (i) => step?.visits[i] ?? 0, done ? search.chosen : null],
    ['Outlook', (i) => (step?.visits[i] ? signed(step.values[i]) : ''), done ? search.chosen : null],
  ];
  byId('search-table').replaceChildren(...rows.flatMap(([title, value, best]) => {
    const heading = document.createElement('h4');
    heading.textContent = title;
    const cells = Array.from({ length: COLUMNS }, (_, column) => {
      const cell = document.createElement('span');
      const index = search.moves.indexOf(column);
      cell.textContent = index < 0 ? '' : value(index);
      cell.classList.toggle('best', column === best);
      return cell;
    });
    return [heading, ...cells];
  }));
  byId('search-count').textContent = done ? 'Finished' : `Try ${frame} of ${total}`;
  byId('search-text').textContent = searchStory(frame);
  byId('search-range').value = frame;
}

/* Progress chart */

function svg(name, attributes, text) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', name);
  Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value));
  if (text !== undefined) element.textContent = text;
  return element;
}

function drawChart() {
  const width = Math.max(320, byId('chart').clientWidth);
  const height = width < 600 ? 260 : 320;
  const [left, right, top, bottom] = [46, width - 52, 34, height - 48];
  const points = DATA.progress.map((entry) => ({ ...entry, score: (100 * entry.points) / GAMES }));
  const x = (round) => left + ((right - left) * round) / (points.length - 1);
  const y = (score) => bottom - ((bottom - top) * score) / 100;
  const root = svg('svg', { viewBox: `0 0 ${width} ${height}`, role: 'group', 'aria-label': 'Line chart, score by training round' });
  for (const score of [0, 25, 50, 75, 100]) {
    root.append(
      svg('line', { x1: left, x2: right, y1: y(score), y2: y(score), stroke: '#30435f' }),
      svg('text', { x: left - 8, y: y(score) + 4, 'text-anchor': 'end' }, `${score}%`),
    );
  }
  root.append(
    svg('line', { x1: left, x2: right, y1: y(PUBLISHED_SCORE), y2: y(PUBLISHED_SCORE), stroke: '#aab7ca', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }),
    svg('text', { x: left + 6, y: y(PUBLISHED_SCORE) - 8 }, `Network in the published game: ${Math.round(PUBLISHED_SCORE)}%`),
    svg('polyline', { points: points.map((p) => `${x(p.round)},${y(p.score)}`).join(' '), fill: 'none', stroke: '#d28e05', 'stroke-width': 2, 'stroke-linejoin': 'round' }),
    svg('text', { x: (left + right) / 2, y: height - 6, 'text-anchor': 'middle' }, 'Training round (0 = random weights)'),
  );
  const tip = byId('tip');
  const every = width < 600 && points.length > 10 ? 4 : 1;
  points.forEach((p) => {
    if (p.round % every === 0) root.append(svg('text', { x: x(p.round), y: bottom + 20, 'text-anchor': 'middle' }, p.round));
    const hit = svg('rect', { class: 'hit', x: x(p.round) - 14, y: top, width: 28, height: bottom - top, tabindex: 0, role: 'img', 'aria-label': `Round ${p.round}: ${p.score.toFixed(1)}%` });
    const dot = svg('circle', { cx: x(p.round), cy: y(p.score), r: 5, fill: '#d28e05', stroke: '#121c2c', 'stroke-width': 2, 'pointer-events': 'none' });
    const show = () => {
      const value = document.createElement('b');
      value.textContent = `${p.score.toFixed(1)}%`;
      tip.replaceChildren(value, `Round ${p.round}: ${p.wins} wins, ${p.draws} draws, ${p.losses} losses`);
      tip.hidden = false;
      const box = dot.getBoundingClientRect();
      const edge = document.documentElement.clientWidth - tip.offsetWidth - 8;
      tip.style.left = `${Math.max(8, Math.min(edge, box.left - tip.offsetWidth / 2))}px`;
      tip.style.top = `${box.top + scrollY - tip.offsetHeight - 10}px`;
    };
    ['pointerenter', 'focus'].forEach((event) => hit.addEventListener(event, show));
    ['pointerleave', 'blur'].forEach((event) => hit.addEventListener(event, () => { tip.hidden = true; }));
    root.append(hit, dot);
  });
  const last = points.at(-1);
  root.append(svg('text', { class: 'value', x: x(last.round) + 10, y: y(last.score) + 5 }, `${Math.round(last.score)}%`));
  byId('chart').replaceChildren(root);

  const header = ['Round', 'Wins', 'Draws', 'Losses', 'Score'];
  const lines = points.map((p) => [p.round, p.wins, p.draws, p.losses, `${p.score.toFixed(1)}%`]);
  byId('chart-table').replaceChildren(...[header, ...lines].map((values, index) => {
    const row = document.createElement('tr');
    row.append(...values.map((value) => {
      const cell = document.createElement(index ? 'td' : 'th');
      cell.textContent = value;
      return cell;
    }));
    return row;
  }));
}

/* Match */

function framesOf(game, view = game.toMove) {
  let cells = readBoard(game.rows, view);
  const frames = [{ cells, last: null }];
  game.moves.forEach((column, index) => {
    const player = game.toMove * view * (index % 2 ? -1 : 1);
    const result = drop(cells, column, player);
    cells = result.cells;
    frames.push({ cells, last: { row: result.row, column, player } });
  });
  return frames;
}

const stageName = (round) => (round === 0 ? 'Untrained' : `After round ${round}`);
const games = DATA.match.games.map((game) => ({ rows: DATA.match.rows, toMove: DATA.match.toMove, ...game }));
let match = games[0];
let matchFrames = framesOf(match);

function showMatch(frame, forward) {
  const { cells, last } = matchFrames[frame];
  drawBoard(byId('match-board'), cells, { last, animate: forward });
  const finished = frame === matchFrames.length - 1;
  const result = { 1: 'The network wins', 0: 'The game is a draw', '-1': 'The network loses' }[match.result];
  if (frame === 0) byId('match-text').textContent = `${stageName(match.round)}. The network moves first from this position.`;
  else if (finished) byId('match-text').textContent = `${result} after ${match.moves.length} moves.`;
  else byId('match-text').textContent = `Move ${frame} of ${match.moves.length}: ${frame % 2 ? 'the network' : 'the classic program'} plays ${columnName(last.column)}.`;
}

function chooseMatch(index) {
  match = games[index];
  matchFrames = framesOf(match);
  [...byId('match-tabs').children].forEach((tab, i) => tab.setAttribute('aria-pressed', i === index));
  matchPlayer.jump(0);
}

/* Start */

byId('loop').append(...STEPS.map(({ title, hint }, index) => {
  const button = make('button', '', `${index + 1}. ${title}`);
  button.append(make('small', '', hint));
  button.addEventListener('click', () => {
    chooseStep(index);
    if (!calm) loopPlayer.start();
  });
  return button;
}));
const loopPlayer = makePlayer('loop', () => STEPS[loopStep].frames, (frame) => STEPS[loopStep].delay(frame), showLoop, continueLoop);
chooseStep(0);
if (!calm) {
  new IntersectionObserver(([entry], observer) => {
    if (!entry.isIntersecting) return;
    observer.disconnect();
    loopPlayer.start();
  }, { threshold: 0.6 }).observe(byId('loop-stage'));
}
byId('search-range').max = search.steps.length + 1;
const searchPlayer = makePlayer('search', () => search.steps.length + 2, () => 1100, showSearch);
byId('search-range').addEventListener('input', (event) => searchPlayer.jump(Number(event.target.value)));
searchPlayer.jump(0);

const matchPlayer = makePlayer('match', () => matchFrames.length, () => 650, showMatch);
byId('match-tabs').append(...games.map((game, index) => {
  const tab = document.createElement('button');
  tab.className = 'button';
  tab.textContent = stageName(game.round);
  tab.addEventListener('click', () => chooseMatch(index));
  return tab;
}));
chooseMatch(0);

drawChart();
addEventListener('resize', drawChart);

const heroFrames = framesOf(games.at(-1));
let heroFrame = calm ? heroFrames.length - 1 : 0;
const showHero = () => drawBoard(byId('hero-board'), heroFrames[Math.min(heroFrame, heroFrames.length - 1)].cells, {
  last: heroFrames[heroFrame]?.last, animate: true,
});
showHero();
if (!calm) {
  setInterval(() => {
    heroFrame = heroFrame > heroFrames.length + 3 ? 0 : heroFrame + 1;
    if (heroFrame < heroFrames.length) showHero();
  }, 800);
}
