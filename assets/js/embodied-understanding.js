// Embodied Understanding uses the source frame number to align responses and slow motion.
(() => {
  const section = document.getElementById('embodied-understanding');
  const gallery = content.embodiedUnderstanding;
  const grid = section.querySelector('#eu-cases');
  const tabs = section.querySelector('[role="tablist"]');
  const panel = section.querySelector('[role="tabpanel"]');
  const playAll = section.querySelector('#eu-group-play');
  const status = section.querySelector('[role="status"]');
  const dialog = section.querySelector('dialog');
  const evidenceImage = dialog.querySelector('img');
  const cards = [];
  const taskIds = Object.keys(gallery.tasks);
  let generation = 0;
  let groupPlaying = false;
  let resumeGroup = false;
  let evidenceCard;
  let evidenceIndex = 0;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function button(className, text, handler) {
    const node = element('button', className, text);
    node.type = 'button';
    node.addEventListener('click', handler);
    return node;
  }

  function visibleCards() {
    return cards.filter(card => !card.el.hidden);
  }

  function syncControls() {
    const playing = groupPlaying || visibleCards().some(card => !card.video.paused);
    playAll.textContent = playing ? 'Pause all' : 'Play all';
    playAll.setAttribute('aria-pressed', String(playing));
  }

  function pauseAll() {
    generation++;
    groupPlaying = false;
    resumeGroup = false;
    cards.forEach(card => card.video.pause());
    syncControls();
  }

  async function fetchClip(card) {
    // Internal static hosting may not support HTTP byte ranges. A blob URL keeps frame seeks accurate.
    const response = await fetch(card.clip.video);
    if (!response.ok) throw new Error('Could not load video');
    const url = URL.createObjectURL(await response.blob());
    return new Promise((resolve, reject) => {
      function cleanup() {
        card.video.removeEventListener('canplay', loaded);
        card.video.removeEventListener('error', failed);
      }
      function loaded() {
        cleanup();
        resolve();
      }
      function failed() {
        cleanup();
        URL.revokeObjectURL(url);
        reject(new Error('Could not decode video'));
      }
      card.video.addEventListener('canplay', loaded);
      card.video.addEventListener('error', failed);
      card.video.src = url;
      card.video.load();
    });
  }

  function loadVideo(card) {
    if (!card.ready) card.ready = fetchClip(card).catch(error => {
      card.ready = null;
      throw error;
    });
    return card.ready;
  }

  async function startPlayback(group, rewind) {
    const attempt = generation;
    status.textContent = '';
    try {
      await Promise.all(group.map(loadVideo));
      if (attempt !== generation) return;
      if (rewind) group.forEach(card => { card.video.currentTime = 0; });
      await Promise.all(group.filter(card => !card.video.ended || rewind).map(card => card.video.play()));
    } catch (error) {
      if (generation !== attempt || error.name === 'AbortError') return;
      pauseAll();
      status.textContent = 'This video could not play. Select play to try again.';
      group.filter(card => card.video.error).forEach(card => { card.ready = null; });
    }
  }

  function startGroup() {
    const group = visibleCards();
    const rewind = !resumeGroup && group.some(card =>
      card.video.ended || Math.abs(card.video.currentTime - group[0].video.currentTime) > 0.1
    );
    pauseAll();
    groupPlaying = true;
    syncControls();
    return startPlayback(group, rewind);
  }

  playAll.addEventListener('click', () => {
    const group = visibleCards();
    if (groupPlaying || group.some(card => !card.video.paused)) {
      const wasGroup = groupPlaying;
      pauseAll();
      resumeGroup = wasGroup;
      return;
    }
    startGroup();
  });

  function toggleClip(card) {
    const wasPlaying = !card.video.paused;
    pauseAll();
    if (!wasPlaying) startPlayback([card], card.video.ended);
  }

  function responseText(card, answer) {
    return card.id === 'bread' ? answer + (answer === '1' ? ' slice' : ' slices') : answer;
  }

  function renderAnswer(node, text, terms) {
    const parts = terms ? text.split(terms) : [text];
    node.replaceChildren(...parts.map((part, index) =>
      index % 2 ? element('span', 'answer-term', part) : document.createTextNode(part)
    ));
  }

  function paint(card, index) {
    const {clip, video, output, result} = card;
    card.index = Math.max(0, Math.min(index, clip.frames.length - 1));
    const row = clip.frames[card.index];
    if (row.boxes) {
      row.boxes.forEach((box, i) => {
        const text = '[' + box.join(', ') + ']';
        if (card.coords[i].textContent !== text) card.coords[i].textContent = text;
      });
      output.firstElementChild.classList.toggle('active', card.id === 'buttons' && row.frame >= 56 && row.frame <= 70);
    } else {
      const phases = clip.info.responsePhases;
      const phase = phases.findLast(item => item.start <= row.frame);
      const source = clip.frames[phase.source - clip.first];
      const answer = responseText(card, source.answer);
      if (output.textContent !== answer) renderAnswer(output, answer, card.terms);
      result.classList.toggle('changed', phase !== phases[0]);
      output.title = 'Representative answer from frame ' + source.frame
        + '\nFrame ' + row.frame + ' original: ' + row.answer;
    }
    const slow = clip.info.slow;
    const speed = slow && row.frame >= slow[0] && row.frame <= slow[1] ? 0.25 : 1;
    if (video.playbackRate !== speed) video.playbackRate = speed;
  }

  function wireClip(card, surface) {
    const video = card.video;
    const fromTime = seconds => paint(card, Math.floor(seconds * card.clip.fps + 1e-5));
    video.addEventListener('seeked', () => fromTime(video.currentTime));
    video.addEventListener('timeupdate', () => {
      if (video.paused || !video.requestVideoFrameCallback) fromTime(video.currentTime);
    });
    if (video.requestVideoFrameCallback) {
      const tick = (_, frame) => {
        if (!video.paused && !video.seeking) fromTime(frame.mediaTime);
        video.requestVideoFrameCallback(tick);
      };
      video.requestVideoFrameCallback(tick);
    }
    function updateButton() {
      const action = video.paused || video.ended ? 'Play' : 'Pause';
      surface.dataset.action = action;
      surface.setAttribute('aria-label', action + ' ' + card.clip.info.title);
      if (groupPlaying && visibleCards().every(item => item.video.paused)) groupPlaying = false;
      syncControls();
    }
    video.addEventListener('play', updateButton);
    video.addEventListener('pause', updateButton);
    video.addEventListener('ended', () => {
      paint(card, card.clip.frames.length - 1);
      updateButton();
    });
    surface.addEventListener('keydown', async event => {
      if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      event.preventDefault();
      pauseAll();
      const attempt = generation;
      try {
        await loadVideo(card);
        if (attempt !== generation) return;
        paint(card, card.index + (event.key === 'ArrowLeft' ? -1 : 1));
        video.currentTime = (card.index + 0.2) / card.clip.fps;
      } catch {
        status.textContent = 'This video could not load.';
        card.ready = null;
      }
    });
    surface.dataset.action = 'Play';
    surface.setAttribute('aria-label', 'Play ' + card.clip.info.title);
  }

  function addResponse(card, stack) {
    const {clip, output} = card;
    if (clip.info.targets) {
      clip.info.targets.forEach((target, i) => {
        const row = element('span', 'target');
        const coords = element('span', 'bbox');
        const longest = Math.max(...clip.frames.map(r => ('[' + r.boxes[i].join(', ') + ']').length));
        coords.style.minWidth = longest + 'ch';
        row.append(element('span', 'key', i + 1), element('span', '', target), coords);
        card.coords.push(coords);
        output.append(row);
      });
      return;
    }
    // Reserve space for the displayed phases at the current viewport width.
    const answers = clip.info.responsePhases.map(phase => responseText(card, clip.frames[phase.source - clip.first].answer));
    if (answers.length > 1) for (const answer of answers) {
      const size = element('span', card.id === 'bread' ? 'answer-size count' : 'answer-size');
      size.setAttribute('aria-hidden', 'true');
      renderAnswer(size, answer, card.terms);
      stack.append(size);
    }
  }

  function buildCard(id) {
    const clip = gallery.cases[id];
    const {title, dataset, task, question, terms, slow, comparison} = clip.info;
    const el = element('article', 'case');
    el.id = 'eu-clip-' + id;
    el.dataset.task = task;
    el.hidden = true;
    el.setAttribute('aria-label', title);
    const header = element('div', 'card-head');
    const heading = element('h4', '', title);
    const seconds = (clip.frames.length + (slow ? 3 * (slow[1] - slow[0] + 1) : 0)) / clip.fps;
    heading.append(' ', element('span', 'duration', seconds.toFixed(1) + ' s'));
    const badge = element('span', 'dataset', dataset);
    if (clip.info.reference) badge.title = clip.info.reference;
    header.append(badge, heading);

    const player = element('div', 'player');
    const stage = element('div', 'stage');
    const video = element('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'none';
    whenMediaNear(video, () => { video.poster = clip.poster; });
    video.setAttribute('aria-label', title);
    const result = element('div', 'result');
    const output = element('output', id === 'bread' ? 'count' : '');
    const escaped = terms.map(term => term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    const card = {id, el, clip, video, output, result, coords: [], index: 0,
      terms: escaped.length ? new RegExp('(' + escaped.join('|') + ')', 'gi') : null};
    const surface = button('clip-toggle', '', () => toggleClip(card));
    stage.append(video, surface);
    player.append(stage);
    const stack = element('div', 'answer-stack');
    stack.append(output);
    result.append(element('span', 'label', 'HWM-0 response'), stack);
    addResponse(card, stack);

    const qa = element('div', 'qa');
    qa.append(element('span', 'label', comparison ? 'Viewing question' : 'Question'), element('p', 'question', question), result);
    const wrap = element('div', 'qa-wrap');
    wrap.append(qa);
    if (clip.evidence) {
      const links = element('div', 'links');
      links.append(button('pill outcome', 'Verify outcome', () => showEvidence(card, 0)));
      wrap.append(links);
    }
    el.append(header, player, wrap);
    grid.append(el);
    wireClip(card, surface);
    paint(card, 0);
    return card;
  }

  function fitTaskAnswers() {
    grid.style.removeProperty('--task-qa-height');
    const heights = visibleCards().map(card => card.el.querySelector('.qa').getBoundingClientRect().height);
    grid.style.setProperty('--task-qa-height', Math.max(...heights) + 'px');
  }

  const filters = taskIds.map(id => {
    const tab = element('button', 'tab', gallery.tasks[id].name);
    tab.type = 'button';
    tab.id = 'eu-tab-' + id;
    tab.setAttribute('role', 'tab');
    tab.setAttribute('aria-controls', panel.id);
    tabs.append(tab);
    return tab;
  });
  function selectTask(index, updateHash) {
    pauseAll();
    status.textContent = '';
    const id = taskIds[index];
    cards.forEach(card => { card.el.hidden = card.clip.info.task !== id; });
    activateCaseTab(filters, panel, index);
    fitTaskAnswers();
    const active = filters[index];
    const offset = active.getBoundingClientRect().left - tabs.getBoundingClientRect().left;
    if (offset < 0) tabs.scrollLeft += offset;
    else if (offset + active.offsetWidth > tabs.clientWidth) tabs.scrollLeft += offset + active.offsetWidth - tabs.clientWidth;
    if (updateHash) window.history.replaceState(null, '', '#' + active.id);
    viewportPlayback.register(grid, visibleCards().map(card => card.video), startGroup, pauseAll, [playAll]);
  }

  function showEvidence(card, index) {
    pauseAll();
    evidenceCard = card;
    const ids = card.clip.info.outcomes;
    evidenceIndex = (index + ids.length) % ids.length;
    const frame = ids[evidenceIndex];
    evidenceImage.src = card.clip.evidence[frame];
    evidenceImage.alt = card.clip.info.title + ' — recorded outcome at frame ' + frame;
    evidenceImage.classList.remove('large');
    dialog.querySelector('#e-title').textContent = card.clip.info.title + ' · recorded outcome';
    dialog.querySelector('#e-frame').textContent = 'Later source frame ' + frame;
    if (!dialog.open) dialog.showModal();
  }
  dialog.querySelector('#e-close').onclick = () => dialog.close();
  dialog.querySelector('#e-prev').onclick = () => showEvidence(evidenceCard, evidenceIndex - 1);
  dialog.querySelector('#e-next').onclick = () => showEvidence(evidenceCard, evidenceIndex + 1);
  evidenceImage.onclick = () => evidenceImage.classList.toggle('large');
  dialog.addEventListener('keydown', event => {
    if (['ArrowLeft', 'ArrowRight'].includes(event.key)) {
      event.preventDefault();
      showEvidence(evidenceCard, evidenceIndex + (event.key === 'ArrowLeft' ? -1 : 1));
    }
  });

  gallery.order.forEach(id => cards.push(buildCard(id)));
  bindCaseTabs(filters, index => selectTask(index, true));
  const linkedTab = () => filters.findIndex(tab => '#' + tab.id === location.hash);
  selectTask(Math.max(0, linkedTab()), false);
  window.addEventListener('hashchange', () => {
    const index = linkedTab();
    if (index >= 0) selectTask(index, false);
  });
  let width = grid.clientWidth;
  new ResizeObserver(() => {
    if (width !== grid.clientWidth) {
      width = grid.clientWidth;
      fitTaskAnswers();
    }
  }).observe(grid);
  document.fonts.ready.then(fitTaskAnswers);
})();
