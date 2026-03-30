const BOARD_SIZE = 20;
const TICK_MS = 140;

const boardEl = document.getElementById('board');
const overlayEl = document.getElementById('overlay');
const scoreEl = document.getElementById('score');
const bestScoreEl = document.getElementById('bestScore');
const pauseBtn = document.getElementById('pauseBtn');
const restartBtn = document.getElementById('restartBtn');
const mobileControls = document.querySelector('.mobile-controls');

const DIRECTION_VECTORS = {
  up: { x: 0, y: -1 },
  down: { x: 0, y: 1 },
  left: { x: -1, y: 0 },
  right: { x: 1, y: 0 },
};

const OPPOSITES = {
  up: 'down',
  down: 'up',
  left: 'right',
  right: 'left',
};

function createInitialState(size = BOARD_SIZE) {
  const center = Math.floor(size / 2);
  const snake = [
    { x: center, y: center },
    { x: center - 1, y: center },
    { x: center - 2, y: center },
  ];

  return {
    size,
    snake,
    direction: 'right',
    pendingDirection: 'right',
    food: placeFood(size, snake),
    score: 0,
    over: false,
    paused: false,
  };
}

function toCellKey(pos) {
  return `${pos.x},${pos.y}`;
}

function placeFood(size, snake) {
  const occupied = new Set(snake.map(toCellKey));
  const candidates = [];

  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const key = `${x},${y}`;
      if (!occupied.has(key)) {
        candidates.push({ x, y });
      }
    }
  }

  if (candidates.length === 0) {
    return null;
  }

  const idx = Math.floor(Math.random() * candidates.length);
  return candidates[idx];
}

function isOutOfBounds(pos, size) {
  return pos.x < 0 || pos.y < 0 || pos.x >= size || pos.y >= size;
}

function hitsSnake(pos, snake) {
  return snake.some((part) => part.x === pos.x && part.y === pos.y);
}

function canChangeDirection(current, next) {
  return next && next !== current && OPPOSITES[current] !== next;
}

function step(state) {
  if (state.over || state.paused) {
    return state;
  }

  const nextDirection = canChangeDirection(state.direction, state.pendingDirection)
    ? state.pendingDirection
    : state.direction;

  const head = state.snake[0];
  const vector = DIRECTION_VECTORS[nextDirection];
  const nextHead = { x: head.x + vector.x, y: head.y + vector.y };

  if (isOutOfBounds(nextHead, state.size)) {
    return { ...state, over: true, direction: nextDirection };
  }

  const grow =
    Boolean(state.food) && nextHead.x === state.food.x && nextHead.y === state.food.y;

  const bodyToCheck = grow ? state.snake : state.snake.slice(0, -1);
  if (hitsSnake(nextHead, bodyToCheck)) {
    return { ...state, over: true, direction: nextDirection };
  }

  const nextSnake = [nextHead, ...state.snake];
  if (!grow) {
    nextSnake.pop();
  }

  const nextScore = grow ? state.score + 1 : state.score;

  return {
    ...state,
    snake: nextSnake,
    direction: nextDirection,
    pendingDirection: nextDirection,
    food: grow ? placeFood(state.size, nextSnake) : state.food,
    score: nextScore,
  };
}

function setDirection(state, dir) {
  if (state.over || state.paused) {
    return state;
  }

  if (!canChangeDirection(state.direction, dir)) {
    return state;
  }

  return { ...state, pendingDirection: dir };
}

function togglePause(state) {
  if (state.over) {
    return state;
  }

  return { ...state, paused: !state.paused };
}

let game = createInitialState();
let bestScore = 0;

const cells = [];
for (let i = 0; i < BOARD_SIZE * BOARD_SIZE; i += 1) {
  const cell = document.createElement('div');
  cell.className = 'cell';
  boardEl.appendChild(cell);
  cells.push(cell);
}

function posToIndex(pos, size) {
  return pos.y * size + pos.x;
}

function render(state) {
  for (const cell of cells) {
    cell.className = 'cell';
  }

  for (let i = 0; i < state.snake.length; i += 1) {
    const part = state.snake[i];
    const idx = posToIndex(part, state.size);
    if (cells[idx]) {
      const cell = cells[idx];
      cell.classList.add('snake');
      if (i === 0) {
        cell.classList.add('snake-head', `dir-${state.direction}`);
      } else if (i === state.snake.length - 1) {
        cell.classList.add('snake-tail');
      } else {
        cell.classList.add('snake-body');
      }
    }
  }

  if (state.food) {
    const idx = posToIndex(state.food, state.size);
    if (cells[idx]) {
      cells[idx].classList.add('food');
    }
  }

  scoreEl.textContent = String(state.score);
  bestScoreEl.textContent = String(bestScore);

  if (state.over) {
    overlayEl.textContent = `Game Over. Score: ${state.score}. Press Restart.`;
    overlayEl.classList.remove('hidden');
  } else if (state.paused) {
    overlayEl.textContent = 'Paused';
    overlayEl.classList.remove('hidden');
  } else {
    overlayEl.classList.add('hidden');
  }

  pauseBtn.textContent = state.paused ? 'Resume' : 'Pause';
}

function updateAndRender(nextState) {
  game = nextState;
  if (game.score > bestScore) {
    bestScore = game.score;
  }
  render(game);
}

function mapKeyToDirection(key) {
  switch (key) {
    case 'ArrowUp':
    case 'w':
    case 'W':
      return 'up';
    case 'ArrowDown':
    case 's':
    case 'S':
      return 'down';
    case 'ArrowLeft':
    case 'a':
    case 'A':
      return 'left';
    case 'ArrowRight':
    case 'd':
    case 'D':
      return 'right';
    default:
      return null;
  }
}

document.addEventListener('keydown', (event) => {
  if (event.key === ' ') {
    event.preventDefault();
    updateAndRender(togglePause(game));
    return;
  }

  const dir = mapKeyToDirection(event.key);
  if (!dir) {
    return;
  }

  event.preventDefault();
  updateAndRender(setDirection(game, dir));
});

pauseBtn.addEventListener('click', () => {
  updateAndRender(togglePause(game));
});

restartBtn.addEventListener('click', () => {
  updateAndRender(createInitialState());
});

mobileControls.addEventListener('click', (event) => {
  const target = event.target;
  if (!(target instanceof HTMLButtonElement)) {
    return;
  }

  const dir = target.dataset.dir;
  if (!dir) {
    return;
  }

  updateAndRender(setDirection(game, dir));
});

setInterval(() => {
  const next = step(game);
  updateAndRender(next);
}, TICK_MS);

render(game);
