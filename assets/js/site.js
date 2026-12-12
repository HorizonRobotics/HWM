// Each player offers only the encodes registered for that clip.
const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

const compactScreen = window.matchMedia('(max-width: 780px), (orientation: landscape) and (pointer: coarse) and (max-height: 520px)');
const STATIC_CHARTS = /[?&]static\b/.test(window.location.search);

// preload="none" does not defer a poster. Attach media only as its visible panel approaches.
const nearbyMedia = new WeakMap();
const mediaObserver = 'IntersectionObserver' in window ? new IntersectionObserver(entries => {
  for (const {target, isIntersecting} of entries) {
    if (!isIntersecting) continue;
    const load = nearbyMedia.get(target);
    mediaObserver.unobserve(target);
    nearbyMedia.delete(target);
    load?.();
  }
}, {rootMargin: '240px 0px'}) : null;

function whenMediaNear(element, load) {
  if (!element) return;
  if (!mediaObserver || STATIC_CHARTS) { load(); return; }
  nearbyMedia.set(element, load);
  mediaObserver.observe(element);
}

// One visible demonstration at a time. A comparison or gallery is one playback unit.
// Existing players retain their loading, synchronization and manual controls.
const viewportPlayback = (() => {
  const units = new Map();
  const owners = new WeakMap();
  let active = null;
  let frame = 0;
  const observer = 'IntersectionObserver' in window ? new IntersectionObserver(entries => {
    for (const entry of entries) owners.get(entry.target)?.ratios.set(entry.target, entry.intersectionRatio);
    schedule();
  }, {threshold: [0, 0.1, 0.5, 0.75, 1]}) : null;

  function stop(unit) {
    if (active === unit) active = null;
    unit.pause();
  }

  function visibility(unit) {
    return Math.max(0, ...unit.ratios.values());
  }

  function reconcile() {
    frame = 0;
    const suspended = document.hidden || !!document.querySelector('dialog[open]');
    for (const unit of units.values()) {
      if (!unit.play) {
        // A user-started film keeps playing while any part of it is visible.
        for (const video of unit.videos) {
          if (!video.paused && video !== document.pictureInPictureElement &&
              (suspended || unit.ratios.get(video) === 0)) video.pause();
        }
        continue;
      }
      // Manual playback still stops when that individual card leaves the viewport.
      for (const video of unit.manualVideos) {
        if ((unit.ratios.get(video) || 0) < 0.1) video.pause();
      }
      if (suspended || visibility(unit) < 0.1) {
        if (active === unit || unit.videos.some(video => !video.paused)) stop(unit);
      }
    }
    if (suspended) return;
    if (prefersReducedMotion.matches || navigator.connection?.saveData) {
      if (active) stop(active);
      return;
    }
    // A reader who explicitly plays a clip has priority over automatic playback.
    const manualUnit = [...units.values()].find(unit =>
      unit.videos.some(video => !video.paused && (unit.manual || unit.manualVideos.has(video)))
    );
    if (manualUnit) {
      if (active && active !== manualUnit) stop(active);
      if (manualUnit.refresh) tryPlay(manualUnit, manualUnit.refresh);
      return;
    }
    if (active) {
      if (active.refresh) tryPlay(active, active.refresh);
      return;
    }
    const candidates = [...units.values()].filter(unit => !unit.manual && visibility(unit) >= 0.5);
    const distance = unit => Math.min(...unit.videos.filter(video => unit.ratios.get(video) >= 0.5).map(video => {
      const rect = video.getBoundingClientRect();
      return Math.abs((rect.top + rect.bottom) / 2 - innerHeight / 2);
    }));
    candidates.sort((a, b) => distance(a) - distance(b));
    const unit = candidates[0];
    if (!unit) return;
    active = unit;
    unit.videos.forEach(video => { if (!unit.manualVideos.has(video)) video.muted = true; });
    tryPlay(unit, unit.play);
  }

  function tryPlay(unit, play) {
    Promise.resolve(play()).catch(error => {
      if (active !== unit || error.name === 'AbortError') return;
      unit.manual = true;
      stop(unit);
    });
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(reconcile);
  }

  function register(element, videos, play, pause, controls = [], refresh = null) {
    units.get(element)?.dispose();
    if (!observer || !videos.length) return;
    const events = new AbortController();
    // No play callback means the scheduler can pause this unit, but never start it.
    const unit = {videos, play, pause, refresh, manual: !play, manualVideos: new Set(), ratios: new Map()};
    unit.dispose = () => {
      stop(unit);
      events.abort();
      videos.forEach(video => { observer.unobserve(video); owners.delete(video); });
      units.delete(element);
    };
    function manualControl(event) {
      // Only synchronized playback controls take over the whole unit.
      const button = event.target.closest('button');
      if (!button || !(button.matches('.clip-toggle') || controls.includes(button))) return;
      if (event.type === 'keydown' && ![' ', 'Enter', 'ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      unit.manual = true;
      if (active && active !== unit) stop(active);
      // The control's own handler decides whether to play, pause or seek.
      if (active === unit) active = null;
    }
    for (const control of [element, ...controls]) {
      control.addEventListener('click', manualControl, {capture: true, signal: events.signal});
      control.addEventListener('keydown', manualControl, {capture: true, signal: events.signal});
    }
    videos.forEach(video => {
      owners.set(video, unit);
      observer.observe(video);
      if (!play) {
        for (const event of ['play', 'pause', 'ended', 'leavepictureinpicture']) {
          video.addEventListener(event, schedule, {signal: events.signal});
        }
      }
    });
    units.set(element, unit);
  }

  document.addEventListener('visibilitychange', schedule);
  document.addEventListener('toggle', schedule, true);
  prefersReducedMotion.addEventListener('change', schedule);
  navigator.connection?.addEventListener('change', schedule);
  return {
    register,
    // Ordinary players report actual playback commands, not arbitrary UI clicks.
    manualPlayback(video) {
      const unit = owners.get(video);
      if (!unit) return;
      unit.manualVideos.add(video);
      if (active && active !== unit) stop(active);
      schedule();
    },
    isManual: video => owners.get(video)?.manualVideos.has(video) || false,
    sharesGroup: (a, b) => owners.has(a) && owners.get(a) === owners.get(b)
  };
})();

function escapeHTML(value) {
  return String(value ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;'
  }[c]));
}

function mediaFor(src, alt, fallback = '', mode = 'normal', poster = null, sources = null, initialQuality = content.videoQuality?.default) {
  const qualities = content.videoQuality?.options.filter(({id}) => sources?.[id]) || [];
  const initial = qualities.find(({id}) => id === initialQuality) || qualities[0];
  const chosen = initial ? sources[initial.id] : src;
  if (!chosen) return fallback;
  const url = escapeHTML(chosen);
  const label = escapeHTML(alt);
  if (/\.(mp4|webm)(?:\?.*)?$/i.test(chosen)) {
    const posterAttr = poster ? ` data-cover="${escapeHTML(poster)}"` : '';
    if (mode === 'compare' || mode === 'task') {
      return `<video class="registered-media compare-video" aria-label="${label}" muted playsinline preload="none"${posterAttr} src="${url}"></video>`;
    }
    const preload = mode === 'deferred' ? 'none' : 'metadata';
    const attrs = `controls playsinline preload="${preload}"`;
    const variants = qualities.length > 1 ? ` data-qualities="${escapeHTML(JSON.stringify(qualities.map(({id}) => [parseInt(id, 10), sources[id]])))}"` : '';
    return `<video class="registered-media" aria-label="${label}" ${attrs}${posterAttr}${variants} src="${url}"></video>`;
  }
  return `<img class="registered-media" src="${url}" alt="${label}" loading="lazy">`;
}

function mountMedia(src, element, alt, poster = null, mode = 'normal', sources = null, initialQuality) {
  if (!src || !element) return false;
  element.innerHTML = mediaFor(src, alt, '', mode, poster, sources, initialQuality);
  element.hidden = false;
  element.classList.add('has-media');
  return true;
}

function enhanceVideoPlayer(video, {qualities = JSON.parse(video.dataset.qualities || '[]'), playOverlay = false, fullscreenQuality = null} = {}) {
  const sources = new Map(qualities);
  const sizes = [...sources.keys()];
  const initial = sizes.find(size => sources.get(size) === video.getAttribute('src'));
  const usedSizes = new Set([initial]);
  let selected = initial;
  let readerChoseQuality = false;
  let request = null;
  let objectUrl = null;
  let targetUrl = null;
  let resume = null;
  let pendingSeek = null;

  // Range-capable hosts can stream normally. If the host ignores Range, the
  // same response already contains the full encode; a blob URL makes it seekable.
  async function wholeFileIfNeeded(src, signal) {
    const response = await fetch(src, {headers: {Range: 'bytes=0-0'}, cache: 'no-store', signal});
    if (response.status === 200) return response.blob();
    await response.body?.cancel();
    return null;
  }

  function setSource(src, file) {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = file ? URL.createObjectURL(file) : null;
    video.src = objectUrl || src;
    targetUrl = video.src;
  }

  function seekFromControl(event) {
    const slider = event.currentTarget;
    const fraction = Math.max(0, Math.min(1, Number(slider.getAttribute('seek-value') ?? slider.value) / slider.max));
    const time = fraction * video.duration;
    if (!Number.isFinite(time)) return;
    if (resume) {
      resume.time = time;
    } else if (pendingSeek) {
      pendingSeek.time = time; // During a drag, only the last position matters.
    } else {
      const ranges = video.seekable;
      if (!time || objectUrl) return;
      for (let i = 0; i < ranges.length; ++i) {
        if (time >= ranges.start(i) && time <= ranges.end(i)) return;
      }
      const src = video.currentSrc;
      const controller = new AbortController();
      request = controller;
      const seek = {time};
      pendingSeek = seek;
      wholeFileIfNeeded(src, controller.signal).then(file => {
        if (controller.signal.aborted || video.currentSrc !== src) return;
        if (!file) { video.currentTime = seek.time; return; }
        // Plyr pauses while dragging and resumes on release. Read the actual
        // play state now, after the download, rather than at pointer-down.
        resume = {time: seek.time, rate: video.playbackRate, playing: !video.paused && !video.ended};
        video.preload = 'metadata';
        setSource(src, file);
      }).catch(() => {
        // Leave the current stream and position intact so the user can retry.
      }).finally(() => { if (pendingSeek === seek) pendingSeek = null; });
    }
    slider.removeAttribute('seek-value');
    return false; // Suppress Plyr's native seek, which this host clamps to zero.
  }

  async function changeQuality(size) {
    const src = sources.get(size);
    if (!src || size === selected) return;
    selected = size;
    request?.abort();
    const controller = new AbortController();
    request = controller;
    targetUrl = null;
    // A second selection before metadata arrives must keep the original position.
    resume ??= {time: pendingSeek?.time ?? video.currentTime, rate: video.playbackRate, playing: !video.paused && !video.ended};
    pendingSeek = null;
    if (video.readyState || resume.time || resume.playing) video.preload = 'metadata';
    video.autoplay = false;
    video.pause();

    // On the shared server, a partially cached encode cannot be reopened even
    // at time zero. Use its full response when revisiting it or restoring time.
    let file = null;
    if (resume.time > 0 || usedSizes.has(size)) {
      try {
        file = await wholeFileIfNeeded(src, controller.signal);
      } catch {
        // Fall back to the media element if the probe fails.
      }
      if (controller.signal.aborted) return;
    }

    usedSizes.add(size);
    setSource(src, file);
  }

  video.addEventListener('loadedmetadata', () => {
    if (!resume || video.currentSrc !== targetUrl) return;
    const {time, rate, playing} = resume;
    resume = null;
    video.playbackRate = rate;
    if (time > 0) video.currentTime = Math.min(time, video.duration);
    if (playing && !video.closest('dialog:not([open])')) video.play().catch(() => {});
  });

  const player = new window.Plyr(video, {
    title: video.getAttribute('aria-label'),
    controls: [...(playOverlay ? ['play-large'] : []), 'play', 'progress', 'current-time', 'mute', 'volume', 'settings', 'pip', 'fullscreen'],
    settings: sizes.length > 1 ? ['quality', 'speed'] : ['speed'],
    ...(sizes.length ? {quality: {default: initial, options: sizes, forced: true, onChange: changeQuality}} : {}),
    storage: {enabled: false},
    ratio: '16:9',
    hideControls: true,
    listeners: {
      play: () => { viewportPlayback.manualPlayback(video); },
      seek: seekFromControl,
      quality: event => {
        if (event.type === 'click' || event.key === ' ') readerChoseQuality = true;
      }
    },
    loadSprite: false,
    iconUrl: 'assets/vendor/plyr-3.8.5/plyr.svg',
    blankVideo: 'data:video/mp4,'
  });

  if (sources.has(fullscreenQuality)) {
    let inlineQuality = null;
    const enter = () => {
      if (inlineQuality !== null || readerChoseQuality || navigator.connection?.saveData || selected === fullscreenQuality) return;
      inlineQuality = selected;
      player.quality = fullscreenQuality;
    };
    const restore = () => {
      const previous = inlineQuality;
      inlineQuality = null;
      if (previous != null && !readerChoseQuality) player.quality = previous;
    };
    // Plyr reports both browser and CSS fullscreen; Safari also exposes native video events.
    player.on('enterfullscreen', enter);
    player.on('exitfullscreen', restore);
    video.addEventListener('webkitbeginfullscreen', enter);
    video.addEventListener('webkitendfullscreen', restore);
    video.addEventListener('error', () => {
      if (selected === fullscreenQuality && targetUrl === video.currentSrc) restore();
    });
  }

  // Plyr's focused Space/K shortcuts bypass its play-button listener.
  player.elements.container.addEventListener('keydown', event => {
    if (![' ', 'k'].includes(event.key) || event.repeat || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (event.target.closest('input, select, textarea, [contenteditable], [role^="menuitem"]')) return;
    const wasPaused = video.paused;
    // Native events can run microtasks between capture and Plyr's own listener.
    // Wait until the complete key event has applied its playback change.
    setTimeout(() => {
      if (video.paused !== wasPaused) viewportPlayback.manualPlayback(video);
    }, 0);
  }, {capture: true});

  // Give touch users time to reach a control, even when a compatibility mouse
  // event makes the player hide its controls immediately after the tap.
  let touchRevealTimer;
  player.elements.container.addEventListener('click', event => {
    if (event.pointerType !== 'touch' || event.target.closest('.plyr__controls')) return;
    clearTimeout(touchRevealTimer);
    player.toggleControls(true);
    player.elements.container.classList.add('plyr--touch-reveal');
    touchRevealTimer = setTimeout(() => player.elements.container.classList.remove('plyr--touch-reveal'), 3000);
  });
}

// Architecture figure sync from content.js
const paperFigure = document.getElementById('arch-paper-view');
const archCaption = document.getElementById('model-architecture-caption');
if (paperFigure && content.architecture?.image) {
  const {image, alt, width, height} = content.architecture;
  const img = new Image(width, height);
  img.id = 'model-architecture-img';
  img.className = 'registered-media';
  img.alt = alt;
  paperFigure.append(img);
  paperFigure.href = image;
  whenMediaNear(paperFigure, () => { img.src = image; });
}
if (archCaption && content.architecture?.caption) {
  const lead = 'HWM-0 architecture.';
  archCaption.innerHTML = content.architecture.caption.startsWith(lead)
    ? `<strong>${lead}</strong>${escapeHTML(content.architecture.caption.slice(lead.length))}`
    : escapeHTML(content.architecture.caption);
}

const predictionPanel = document.getElementById('prediction-panel');
const comparison = document.getElementById('compare');
const tabList = document.getElementById('tabs');
const instructionLabels = ['A', 'B', 'C'];
let activeComparison = null;

tabList.innerHTML = content.instructions.map(({id, title}) =>
  `<button type="button" class="tab" id="case-${escapeHTML(id)}" role="tab" aria-controls="prediction-panel">${escapeHTML(title)}</button>`
).join('');
const caseTabs = [...tabList.querySelectorAll('button')];

function groundingOverlay(grounding) {
  if (!grounding) return '';
  const [width, height, fps, [left, top, right, bottom]] = grounding;
  return `<svg class="grounding-overlay" aria-hidden="true" viewBox="0 0 ${width} ${height}" data-frame-duration="${1 / fps}">
    <rect x="${left}" y="${top}" width="${right - left}" height="${bottom - top}" vector-effect="non-scaling-stroke"/>
  </svg>`;
}

function wireGrounding(video, box) {
  const frameDuration = Number(box.dataset.frameDuration);
  const show = visible => box.classList.toggle('is-visible', visible);
  const syncPosition = () => show(video.readyState >= 2 && !video.seeking && video.currentTime < frameDuration);
  ['loadeddata', 'seeking', 'seeked', 'ended'].forEach(type => video.addEventListener(type, syncPosition));
  if (typeof video.requestVideoFrameCallback === 'function') {
    const onFrame = (_, {mediaTime}) => {
      show(mediaTime < frameDuration / 2);
      if (video.isConnected) video.requestVideoFrameCallback(onFrame);
    };
    video.requestVideoFrameCallback(onFrame);
  } else {
    video.addEventListener('timeupdate', syncPosition);
  }
  syncPosition();
}

function wireComparison(container) {
  const videos = [...container.querySelectorAll('video')];
  const toggle = document.querySelector(`[data-group-toggle][aria-controls="${container.id}"]`);
  const status = container.querySelector('[role="status"]');
  let phase = 'paused';
  let attempt = 0;

  function setStatus(message, transient = false) {
    status.classList.toggle('is-transient', transient);
    status.textContent = message;
  }

  function pause() {
    ++attempt;
    if (activeComparison === controls) activeComparison = null;
    phase = 'paused';
    videos.forEach(v => v.pause());
    toggle.textContent = 'Play all';
    setStatus('');
  }

  function failed() {
    pause();
    setStatus('A clip could not play. Select Play all to try again.');
  }

  function playWhenReady() {
    if (phase !== 'loading' || videos.some(v => !v.ended && v.readyState < 3)) return;
    phase = 'playing';
    setStatus('');
    const n = attempt;
    Promise.all(videos.filter(v => !v.ended).map(v => v.play())).catch(() => {
      if (attempt === n) failed();
    });
  }

  function start() {
    activeComparison?.pause();
    document.querySelectorAll('video').forEach(v => { if (!container.contains(v)) v.pause(); });
    activeComparison = controls;
    phase = 'loading';
    toggle.textContent = 'Pause all';
    setStatus('Loading comparison…', true);
    const rewind = videos.every(v => v.ended) || videos.some(v => Math.abs(v.currentTime - videos[0].currentTime) > 0.1);
    for (const v of videos) {
      if (rewind) {
        v.pause();
        if (v.currentTime) v.currentTime = 0;
      }
      v.preload = 'auto';
      if (v.error || v.networkState === HTMLMediaElement.NETWORK_EMPTY) v.load();
    }
    playWhenReady();
  }

  const controls = {container, pause, start};
  for (const v of videos) {
    const box = v.parentElement.querySelector('.grounding-overlay');
    if (box) wireGrounding(v, box);
    const clipButton = v.parentElement.querySelector('.clip-toggle');
    const syncButton = () => {
      const action = v.paused ? 'Play' : 'Pause';
      clipButton.dataset.action = action;
      clipButton.setAttribute('aria-label', action + ' ' + v.getAttribute('aria-label'));
    };
    v.addEventListener('play', syncButton);
    v.addEventListener('pause', syncButton);
    clipButton.addEventListener('click', () => {
      const wasPlaying = !v.paused;
      activeComparison?.pause();
      if (wasPlaying) v.pause();
      else v.play().catch(() => setStatus('This clip could not play.'));
    });
    const bar = v.parentElement.querySelector('.compare-progress i');
    v.addEventListener('timeupdate', () => {
      bar.style.width = (v.duration ? 100 * v.currentTime / v.duration : 0) + '%';
    });
    v.addEventListener('canplay', playWhenReady);
    v.addEventListener('waiting', () => {
      if (phase !== 'playing' || v.readyState >= 3) return;
      // Hold the other clips on the same moment until the stalled one can resume.
      ++attempt;
      phase = 'loading';
      setStatus('Buffering comparison…', true);
      const time = v.currentTime;
      for (const peer of videos) {
        peer.pause();
        if (peer !== v && !peer.ended && Math.abs(peer.currentTime - time) > 0.1) {
          peer.currentTime = Math.min(time, peer.duration);
        }
      }
      playWhenReady();
    });
    v.addEventListener('error', () => { if (activeComparison === controls) failed(); });
    v.addEventListener('ended', () => {
      if (activeComparison === controls && videos.every(clip => clip.ended)) pause();
    });
  }
  // The toolbar stays in place when a tab replaces its videos.
  toggle.onclick = () => phase === 'paused' ? start() : pause();
  toggle.hidden = false;
  whenMediaNear(container, () => {
    for (const video of videos) {
      if (video.dataset.cover) video.poster = video.dataset.cover;
      else if (video.preload === 'none') video.preload = 'auto'; // Reveal the annotated first frame.
    }
  });
  viewportPlayback.register(container, videos, start, pause, [toggle]);
  return controls;
}

function activateCaseTab(tabs, panel, index) {
  tabs.forEach((tab, position) => {
    const active = position === index;
    tab.classList.toggle('active', active);
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
  });
  panel.setAttribute('aria-labelledby', tabs[index].id);
}

function updatedInstructionMedia(path) {
  return path && `${path}?v=clean-frames`;
}

function instructionHeadings(examples, idPrefix = '') {
  return examples.map(({instruction, targetColor, highlights}, position) => {
    let highlighted = escapeHTML(instruction)
      .replace(/(\bpick(?: up)? the )(.+?)(?= with the | and place |\.$)/i, '$1<strong>$2</strong>')
      .replace(/\b((?:left|right) (?:arm|hand))\b/, '<strong>$1</strong>');
    if (highlights) {
      let cursor = 0;
      highlighted = highlights.map(({text, color}) => {
        const start = instruction.indexOf(text, cursor);
        if (start < 0) return '';
        const before = escapeHTML(instruction.slice(cursor, start));
        cursor = start + text.length;
        const colorAttr = color ? ` data-highlight-color="${escapeHTML(color)}"` : '';
        return `${before}<strong${colorAttr}>${escapeHTML(text)}</strong>`;
      }).join('') + escapeHTML(instruction.slice(cursor));
    }
    const colorAttr = targetColor ? ` data-target-color="${escapeHTML(targetColor)}"` : '';
    const id = idPrefix ? ` id="${idPrefix}-${position}"` : '';
    return `<th scope="col"${id}${colorAttr}><strong>${instructionLabels[position]}:</strong> ${highlighted}</th>`;
  }).join('');
}

function comparisonVideoCell(src, name, mode, poster = null, headers = '', grounding = null) {
  return `<td${headers ? ` headers="${headers}"` : ''}><div class="classification-player">
    ${mediaFor(updatedInstructionMedia(src), name, '', mode, grounding ? null : updatedInstructionMedia(poster))}
    ${groundingOverlay(grounding)}
    <button class="clip-toggle" type="button" data-action="Play" aria-label="Play ${escapeHTML(name)}"></button>
    <div class="compare-progress" aria-hidden="true"><i></i></div>
  </div></td>`;
}

function comparisonLayout(title, examples, prefix, rows) {
  return `<small class="comparison-status" role="status"></small>
    <div class="classification-scroll" role="region" aria-label="${escapeHTML(title)} video comparison" tabindex="0">
      <table class="classification-grid" aria-label="${escapeHTML(title)} instruction comparison"${prefix === 'prediction' ? ' aria-describedby="prediction-note"' : ''}>
        <colgroup span="${examples.length}"></colgroup>
        <thead>
          <tr><th class="band-title" scope="colgroup" colspan="${examples.length}">Embodied Understanding</th></tr>
          <tr class="classification-instructions">${instructionHeadings(examples, prefix + '-instruction')}</tr>
        </thead>
        ${rows}
      </table>
    </div>`;
}

function showPredictionCase(index, {updateHash = false, preservePlayback = false} = {}) {
  const {id, title, note, variants} = content.instructions[index];
  const wasPlaying = preservePlayback && activeComparison?.container === comparison;
  if (activeComparison?.container === comparison) activeComparison.pause();
  activateCaseTab(caseTabs, predictionPanel, index);
  document.getElementById('prediction-note').textContent = note;

  comparison.innerHTML = comparisonLayout(title, variants, 'prediction', `
    <tbody class="classification-prediction">
      <tr><th class="band-title" id="prediction-video-label" colspan="${variants.length}">World Prediction</th></tr>
      <tr>${variants.map(({instruction, video, poster, grounding}, i) => comparisonVideoCell(video, instruction + ' · generated video', 'compare', poster, `prediction-video-label prediction-instruction-${i}`, grounding)).join('')}</tr>
    </tbody>`);

  const controls = wireComparison(comparison);
  if (updateHash && window.history && window.history.replaceState) {
    window.history.replaceState(null, '', `#case-${id}`);
  }
  if (wasPlaying) controls.start();
}

function bindCaseTabs(tabs, select) {
  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => select(index, tab));
    tab.addEventListener('keydown', event => {
      const next = {
        ArrowRight: (index + 1) % tabs.length,
        ArrowLeft: (index - 1 + tabs.length) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
      }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      tabs[next].click();
      tabs[next].focus();
    });
  });
}

bindCaseTabs(caseTabs, index => showPredictionCase(index, {updateHash: true, preservePlayback: true}));

function applyHashCase({scroll = false} = {}) {
  const hash = window.location.hash.replace(/^#/, '');
  if (!hash.startsWith('case-')) return false;
  const targetId = hash.slice(5);
  const index = content.instructions.findIndex(item => item.id === targetId);
  if (index < 0) return false;
  if (caseTabs[index].getAttribute('aria-selected') !== 'true') showPredictionCase(index);
  if (scroll) {
    const section = document.getElementById('instructions');
    if (section) section.scrollIntoView({behavior: prefersReducedMotion.matches ? 'auto' : 'smooth'});
  }
  return true;
}

if (!applyHashCase({scroll: true})) {
  showPredictionCase(0);
}
window.addEventListener('hashchange', () => applyHashCase({scroll: true}));

const taskTabList = document.getElementById('task-tabs');
const taskPanel = document.getElementById('task-panel');
const taskGallery = document.getElementById('task-gallery');
taskTabList.innerHTML = content.taskPredictions.map(({id, title}) =>
  `<button type="button" class="tab" id="task-${escapeHTML(id)}" role="tab" aria-controls="task-panel">${escapeHTML(title)}</button>`
).join('');
const taskTabs = [...taskTabList.querySelectorAll('button')];

function showTask(index) {
  const {title, examples} = content.taskPredictions[index];
  if (activeComparison?.container === taskGallery) activeComparison.pause();
  activateCaseTab(taskTabs, taskPanel, index);
  const videoCells = (source, label, bandId, groundingKey) => examples.map((example, i) =>
    comparisonVideoCell(example[source], `${example.instruction} · ${label}`, 'task', null, `${bandId} task-instruction-${i}`, example[groundingKey])
  ).join('');
  taskGallery.innerHTML = comparisonLayout(title, examples, 'task', `
    <tbody class="classification-prediction">
      <tr><th class="band-title" id="task-prediction-label" colspan="${examples.length}">World Prediction</th></tr>
      <tr>${videoCells('predictionSequence', 'video prediction', 'task-prediction-label', 'predictionGrounding')}</tr>
    </tbody>
    <tbody class="classification-action">
      <tr><th class="band-title" id="task-action-label" colspan="${examples.length}">Robot Execution · Simulation</th></tr>
      <tr>${videoCells('fullRollout', 'full predicted action rollout in simulation', 'task-action-label', 'rolloutGrounding')}</tr>
    </tbody>`);
  wireComparison(taskGallery);
}

function getTaskFromHash() {
  return taskTabs.findIndex(tab => `#${tab.id}` === window.location.hash);
}

bindCaseTabs(taskTabs, (index, tab) => {
  showTask(index);
  window.history.replaceState(null, '', `#${tab.id}`);
});
window.addEventListener('hashchange', () => {
  const index = getTaskFromHash();
  if (index >= 0 && taskTabs[index].getAttribute('aria-selected') !== 'true') showTask(index);
});
showTask(Math.max(0, getTaskFromHash()));

const actionTabList = document.getElementById('action-tabs');
const actionPanel = document.getElementById('action-panel');
const actionGallery = document.getElementById('action-gallery');
actionTabList.innerHTML = content.actionExecutions.map(({id, title}) =>
  `<button type="button" class="tab" id="action-${escapeHTML(id)}" role="tab" aria-controls="action-panel">${escapeHTML(title)}</button>`
).join('');
const actionTabs = [...actionTabList.querySelectorAll('button')];

function showActionCase(index) {
  const {title, scene, examples} = content.actionExecutions[index];
  if (activeComparison?.container === actionGallery) activeComparison.pause();
  activateCaseTab(actionTabs, actionPanel, index);
  actionGallery.innerHTML = comparisonLayout(title, examples, 'action', `
    <tbody class="classification-action">
      <tr><th class="band-title" id="action-execution-label" colspan="${examples.length}">Robot Execution · RoboLab simulation, 2× playback</th></tr>
      <tr>${examples.map((example, i) =>
        comparisonVideoCell(example.fullRollout, `${example.instruction} · action execution`, 'task', scene, `action-execution-label action-instruction-${i}`)
      ).join('')}</tr>
    </tbody>`);
  actionGallery.querySelectorAll('video').forEach(video => {
    video.defaultPlaybackRate = 2;
    video.playbackRate = 2;
  });
  wireComparison(actionGallery);
}

function getActionFromHash() {
  return actionTabs.findIndex(tab => `#${tab.id}` === window.location.hash);
}

bindCaseTabs(actionTabs, (index, tab) => {
  showActionCase(index);
  window.history.replaceState(null, '', `#${tab.id}`);
});
window.addEventListener('hashchange', () => {
  const index = getActionFromHash();
  if (index >= 0 && actionTabs[index].getAttribute('aria-selected') !== 'true') showActionCase(index);
});
showActionCase(Math.max(0, getActionFromHash()));


// ---------------------------------------------------------------------------
// Interactive SVG Chart Engine (GR00T-2-inspired, zero dependencies)
// ---------------------------------------------------------------------------
if (STATIC_CHARTS) {
  document.documentElement.classList.add('static');
  document.querySelectorAll('img[loading="lazy"]').forEach(img => { img.loading = 'eager'; });
}
const SVG_NS = 'http://www.w3.org/2000/svg';
const CHART_COLORS = {
  hwm: '#415FD5',
  hwmDeep: '#2E46A8',
  hwmMid: '#748FE7',
  hwmTint: '#EBEFFC',
  bestBase: '#7D8B9E',
  base: '#AAB4C3',
  pi05: '#B8C1CE',
  droidModels: ['#A9B3C1', '#95A2B4', '#7E8E9F', '#68798E', '#415FD5'],
  ckptBars: ['#BCC6DA', '#9BAAC9', '#778DDB', '#5874DF', '#415FD5'],
  teal: '#21847E',
  ink: '#1C2B33',
  muted: '#64738B',
  grid: '#DEE3EB',
  axis: '#8C99AC',
  track: '#EDF1F6'
};

function isReducedChartMotion() {
  return STATIC_CHARTS || prefersReducedMotion.matches;
}

function svgEl(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  }
  if (parent) parent.appendChild(node);
  return node;
}

function colPath(x, y, w, h, r = 4) {
  if (h <= 0 || w <= 0) return '';
  const rad = Math.min(r, w / 2, h);
  return `M${x},${y + h}V${y + rad}Q${x},${y} ${x + rad},${y}H${x + w - rad}Q${x + w},${y} ${x + w},${y + rad}V${y + h}Z`;
}

function rowPath(x, y, w, h, r = 4) {
  if (w <= 0 || h <= 0) return '';
  const rad = Math.min(r, h / 2, w);
  return `M${x},${y}H${x + w - rad}Q${x + w},${y} ${x + w},${y + rad}V${y + h - rad}Q${x + w},${y + h} ${x + w - rad},${y + h}H${x}Z`;
}

function easeOutCubic(t) {
  return 1 - Math.pow(1 - t, 3);
}

function tweenChart(ms, fn) {
  let cancelled = false;
  if (isReducedChartMotion() || ms <= 0) {
    fn(1);
    return () => { cancelled = true; };
  }
  const t0 = performance.now();
  function frame(now) {
    if (cancelled) return;
    const p = Math.min(1, (now - t0) / ms);
    fn(easeOutCubic(p));
    if (p < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  return () => { cancelled = true; };
}

function fmtScore(value, decimals = 2) {
  if (!Number.isFinite(value)) return 'n/r';
  return value.toFixed(decimals);
}

function fmtCompact(value) {
  if (!Number.isFinite(value)) return 'n/r';
  return Number.isInteger(value) ? String(value) : parseFloat(value.toFixed(2)).toString();
}

const chartTip = document.getElementById('chart-tip');
function positionTipAt(clientX, clientY) {
  if (!chartTip) return;
  const pad = 14;
  const w = chartTip.offsetWidth || 220;
  const h = chartTip.offsetHeight || 80;
  let x = clientX + pad;
  let y = clientY + pad;
  if (x + w > window.innerWidth - 8) x = Math.max(8, clientX - w - pad);
  if (y + h > window.innerHeight - 8) y = Math.max(8, clientY - h - pad);
  chartTip.style.left = `${Math.round(x)}px`;
  chartTip.style.top = `${Math.round(y)}px`;
}

function showChartTip(html, clientX, clientY) {
  if (!chartTip) return;
  chartTip.innerHTML = html;
  chartTip.classList.add('on');
  positionTipAt(clientX, clientY);
}

function hideChartTip() {
  chartTip?.classList.remove('on');
}

function bindTip(node, getHtml) {
  node.addEventListener('pointerenter', e => {
    showChartTip(typeof getHtml === 'function' ? getHtml() : getHtml, e.clientX, e.clientY);
  });
  node.addEventListener('pointermove', e => positionTipAt(e.clientX, e.clientY));
  node.addEventListener('pointerleave', hideChartTip);
  node.addEventListener('focus', () => {
    const r = node.getBoundingClientRect();
    showChartTip(typeof getHtml === 'function' ? getHtml() : getHtml, r.left + r.width / 2, r.top);
  });
  node.addEventListener('blur', hideChartTip);
}

function tipSwatch(color) {
  return `<i class="tip-sw" style="background:${color}"></i>`;
}

const chartRegistry = [];
const playedCharts = new WeakSet();
const chartIO = 'IntersectionObserver' in window ? new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (!entry.isIntersecting || playedCharts.has(entry.target)) continue;
    playedCharts.add(entry.target);
    entry.target._playChart?.(false);
  }
}, {threshold: 0.25}) : null;

function registerChartHost(host, renderFn) {
  host._renderChart = renderFn;
  const play = renderFn();
  host._playChart = play;
  chartRegistry.push(host);
  if (STATIC_CHARTS || !chartIO) {
    playedCharts.add(host);
    play?.(true);
  } else {
    chartIO.observe(host);
  }
}

let chartResizeTimer = 0;
window.addEventListener('resize', () => {
  hideChartTip();
  clearTimeout(chartResizeTimer);
  chartResizeTimer = window.setTimeout(() => {
    for (const host of chartRegistry) {
      if (!host.isConnected || host.closest('[hidden]')) continue;
      const play = host._renderChart?.();
      host._playChart = play;
      if (playedCharts.has(host)) play?.(true);
    }
  }, 160);
});
window.addEventListener('scroll', hideChartTip, {passive: true});

// ---------------------------------------------------------------------------
// 0. Dynamic Rollout HWM-0 Architecture Figure (#model) — Report Fig. 2 Topology
// ---------------------------------------------------------------------------
(function initDynamicArchitecture() {
  const dynData = content.architecture?.dynamicRollout;
  const episodes = dynData?.episodes || [];
  const maskRows = content.architecture?.interactive?.maskRows || [];
  const ropeData = content.architecture?.interactive?.rope || [];
  const stagesData = content.architecture?.interactive?.stages || {};
  const toolbar = document.getElementById('arch-toolbar');
  const epGroup = document.getElementById('arch-episode-group');
  const stageSwitch = document.getElementById('arch-stage-switch');
  const pauseBtn = document.getElementById('arch-pause-btn');
  const host = document.getElementById('arch-interactive');
  const paperView = document.getElementById('arch-paper-view');
  if (!episodes.length || !toolbar || !host || !paperView) return;

  const narrowMQ = window.matchMedia('(max-width: 780px)');
  const isStillMode = () => STATIC_CHARTS || prefersReducedMotion.matches;

  const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const smooth = x => { const u = clamp(x); return u * u * (3 - 2 * u); };
  const ease = x => { const u = clamp(x); return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2; };
  const stepped = (p, n = 4) => {
    const q = clamp(p) * n;
    const k = Math.min(n - 1, Math.floor(q));
    return (k + smooth((q - k) / 0.58)) / n;
  };
  const lerpArr = (a, b, f) => a.map((x, i) => x + ((b[i] ?? x) - x) * f);

  // Timing per cycle (milliseconds): Encode & Ground -> Flow Denoise -> Predict -> Hold -> Execute
  const T = { obs: 1550, den: 2050, pred: 2900, hold: 300, act: 1900 };
  const L = T.obs + T.den + T.pred + T.hold + T.act;
  const PHASES = ['obs', 'den', 'pred', 'hold', 'act'];
  const STEP_IDX = { obs: 0, den: 1, pred: 2, hold: 2, act: 3 };
  const PHASE_OFFSET = {
    0: 0,
    1: T.obs,
    2: T.obs + T.den,
    3: T.obs + T.den + T.pred + T.hold
  };

  const N = episodes.length;
  const NJ = episodes[0].stateInit.length;
  const NGrip = 2;

  let viewMode; // 'dynamic' | 'paper'
  let activeStage = 's3'; // 's1' | 's2' | 's3'
  let pinnedEp = null; // null = auto-cycle across episodes, or 0..N-1 when user clicks a chip
  let userPaused = false;
  let pinnedMaskRow = null; // null | 0..4
  let hoverMaskRow = null; // null | 0..4
  let hoverMmBand = false;

  if (epGroup) {
    epGroup.innerHTML =
      `<span class="arch-ep-label">Rollout task</span>` +
      episodes.map((ep, idx) =>
        `<button type="button" class="filter-chip${idx === 0 ? ' active' : ''}" data-arch-ep="${idx}" aria-pressed="${idx === 0}">${escapeHTML(ep.shortLabel)}</button>`
      ).join('');
  }

  const predVideosHtml = episodes.map((ep, k) =>
    `<video muted playsinline preload="none" disablepictureinpicture data-arch-video="1" data-k="${k}" data-af-src="${escapeHTML(ep.predictionVideo)}" aria-hidden="true"></video>`
  ).join('');
  const execVideosHtml = episodes.map((ep, k) =>
    `<video muted playsinline preload="none" disablepictureinpicture data-arch-video="1" data-k="${k}" data-af-src="${escapeHTML(ep.rolloutVideo)}" aria-hidden="true"></video>`
  ).join('');

  const tokSpan = (cls, n, extra = '') =>
    Array.from({length: n}, () => `<i class="f2-tok ${cls}"${extra}></i>`).join('');

  const maskHeaderCols = maskRows.length
    ? maskRows.map(r => `<div class="f2-mask-col">${escapeHTML(r.label)}</div>`).join('')
    : ['Instr.', 'History', 'Current', 'Future', 'Action'].map(l => `<div class="f2-mask-col">${l}</div>`).join('');

  const maskGridCells = maskRows.map((row, rIdx) => {
    const visCls = row.branch === 'vlm' ? 'vis-vlm' : row.branch === 'action' ? 'vis-act' : 'vis-vid';
    const invCls = row.branch === 'action' ? 'inv-act' : 'inv-vid';
    const rowCells = row.mask.map((vis, cIdx) => {
      const colLabel = maskRows[cIdx]?.label || '';
      const tip = `${escapeHTML(row.label)} Q → ${escapeHTML(colLabel)} KV: ${vis ? 'Visible' : 'Invisible'}`;
      return `<div class="f2-mask-cell ${vis ? visCls : invCls}" data-mr="${rIdx}" data-mc="${cIdx}" data-vis="${vis}" title="${tip}"></div>`;
    }).join('');
    return `<button type="button" class="f2-mask-row-btn" data-mask-row="${rIdx}" aria-pressed="false">${escapeHTML(row.label)}</button>${rowCells}`;
  }).join('');

  const ep0 = episodes[0];
  const [gw0, gh0, [gx0, gy0, gx1, gy1]] = ep0.grounding || [320, 180, [136, 125, 153, 143]];

  host.setAttribute('role', 'region');
  host.setAttribute('aria-label', 'HWM-0 architecture figure (Report Figure 2 topology) with live rollout animation');
  host.innerHTML = `
    <div class="f2-master">
      <svg class="f2-master-links" aria-hidden="true"></svg>
      <div class="f2-card f2-main-card">
        <div class="f2-card-head">
          <h3 class="f2-card-title">HWM-0: Unified World-Action Model</h3>
          <span class="f2-status-pill" id="f2-status-pill">01 Encode &amp; Ground</span>
        </div>

        <div class="f2-steps" role="group" aria-label="Rollout cycle phase">
          <button type="button" data-s="0">01 Encode &amp; Ground</button><i></i>
          <button type="button" data-s="1">02 Flow Denoise</button><i></i>
          <button type="button" data-s="2">03 Predict World &amp; Action</button><i></i>
          <button type="button" data-s="3">04 Execute Rollout</button>
        </div>

        <div class="f2-stage">
          <svg class="f2-wires" aria-hidden="true"></svg>
          <div class="f2-flow-grid">
            <!-- Row 1: Raw Modality Inputs -->
            <div class="f2-cell f2-col-vlm f2-r1-vlm">
              <div class="f2-in-vlm">
                <div class="f2-thumb-col">
                  <span class="f2-mini-lbl">Image</span>
                  <div class="f2-obs-frame">
                    <img class="f2-img-vlm" alt="Observed camera view" decoding="async"/>
                    <svg class="f2-ground-svg" viewBox="0 0 ${gw0} ${gh0}" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
                      <rect class="f2-ground-rect" x="${gx0}" y="${gy0}" width="${Math.max(4, gx1 - gx0)}" height="${Math.max(4, gy1 - gy0)}"></rect>
                    </svg>
                  </div>
                </div>
                <div class="f2-thumb-col">
                  <span class="f2-mini-lbl">Text</span>
                  <div class="f2-instr-box">
                    <strong>Instruction:</strong>
                    <span class="f2-instr-text">${escapeHTML(ep0.instruction)}</span>
                  </div>
                </div>
              </div>
            </div>

            <div class="f2-cell f2-col-vid f2-r1-vid">
              <div class="f2-in-vid">
                <div class="f2-vid-slot">
                  <span class="f2-mini-lbl muted">History</span>
                  <div class="f2-hist-cascade">
                    <div class="f2-mini-screen hist-back">
                      <img class="f2-img-hist-prev" alt="" decoding="async"/>
                    </div>
                    <div class="f2-mini-screen hist">
                      <img class="f2-img-hist" alt="" decoding="async"/>
                      <span class="f2-frame-chip past">Past</span>
                    </div>
                  </div>
                </div>
                <div class="f2-vid-slot">
                  <span class="f2-mini-lbl">Current</span>
                  <div class="f2-mini-screen cur">
                    <img class="f2-img-cur" alt="" decoding="async"/>
                    <span class="f2-frame-chip now">Now</span>
                  </div>
                </div>
                <div class="f2-vid-slot">
                  <span class="f2-mini-lbl">Future</span>
                  <div class="f2-mini-screen noise-in">
                    <canvas class="f2-in-noise" width="84" height="52"></canvas>
                    <span class="f2-noise-badge">Noise</span>
                  </div>
                </div>
              </div>
            </div>

            <div class="f2-cell f2-col-act f2-r1-act">
              <span class="f2-mini-lbl">State &amp; Action</span>
              <div class="f2-in-act">
                <div class="f2-act-pills">
                  <span>EEF Pose</span>
                  <span>Openness</span>
                  <span class="joint">Embodiment-specific Joints</span>
                </div>
                <div class="f2-state-bars" aria-hidden="true">${Array.from({length: NJ}, (_, j) => `<i${j >= NJ - NGrip ? ' class="g"' : ''}></i>`).join('')}</div>
              </div>
            </div>

            <!-- Row 2: Modality Encoders -->
            <div class="f2-cell f2-col-vlm f2-r2-vlm">
              <div class="f2-enc-pair">
                <div class="f2-enc-box vlm">Image Encoder</div>
                <div class="f2-enc-box vlm">Text Embed.</div>
              </div>
            </div>

            <div class="f2-cell f2-col-vid f2-r2-vid">
              <div class="f2-enc-pair">
                <div class="f2-enc-box vid">Context Packing</div>
                <div class="f2-enc-box vid">Video VAE</div>
              </div>
            </div>

            <div class="f2-cell f2-col-act f2-r2-act">
              <div class="f2-enc-box act">Cross-Embodiment Action Embedding</div>
            </div>

            <!-- Row 3: Input Token Strip (6-slot 1-to-1 alignment per branch) -->
            <div class="f2-cell f2-col-vlm f2-r3-vlm">
              <div class="f2-tok-strip">
                <div class="f2-tok-caps">
                  <span style="grid-column:span 4">Image + Text</span>
                  <span style="grid-column:span 2">Query</span>
                </div>
                <div class="f2-tok-row">
                  ${tokSpan('t-vlm', 4)}${tokSpan('t-vlm-faint', 2)}
                </div>
              </div>
            </div>

            <div class="f2-cell f2-col-vid f2-r3-vid">
              <div class="f2-tok-strip">
                <div class="f2-tok-caps">
                  <span style="grid-column:span 2">History</span>
                  <span style="grid-column:span 2">Current</span>
                  <span style="grid-column:span 2">Noise</span>
                </div>
                <div class="f2-tok-row">
                  ${tokSpan('t-hist', 2)}${tokSpan('t-vid', 2)}${tokSpan('t-denoise f2-tin-vid', 2, ' style="--tc:var(--vid);--c:0"')}
                </div>
              </div>
            </div>

            <div class="f2-cell f2-col-act f2-r3-act">
              <div class="f2-tok-strip">
                <div class="f2-tok-caps">
                  <span style="grid-column:span 1">State</span>
                  <span style="grid-column:span 5">Action (Noise)</span>
                </div>
                <div class="f2-tok-row">
                  ${tokSpan('t-state', 1)}${tokSpan('t-denoise f2-tin-act', 5, ' style="--tc:var(--act);--c:0"')}
                </div>
              </div>
            </div>

            <!-- Row 4: Three Backbones + Spanning Multi-Modal Attention Band -->
            <div class="f2-backbones-row">
              <div class="f2-bb vlm">
                <b>VLM</b>
              </div>
              <div class="f2-bb vid">
                <b>Video DiT</b>
              </div>
              <div class="f2-bb act">
                <b>Action DiT</b>
              </div>
              <div class="f2-mm-band">
                <span class="f2-mm-title">Multi-Modal Attention</span>
              </div>
            </div>

            <!-- Row 5: Output Token Strip (exact 6-slot 1-to-1 correspondence with Row 3) -->
            <div class="f2-cell f2-col-vlm f2-r5-vlm">
              <div class="f2-tok-strip">
                <div class="f2-tok-caps">
                  <span style="grid-column:span 3">Context</span>
                  <span style="grid-column:span 3">VQA &amp; Subtask</span>
                </div>
                <div class="f2-tok-row">
                  ${tokSpan('t-vlm-faint', 3)}${tokSpan('t-vlm', 3)}
                </div>
              </div>
            </div>

            <div class="f2-cell f2-col-vid f2-r5-vid">
              <div class="f2-tok-strip">
                <div class="f2-tok-caps">
                  <span class="is-muted" style="grid-column:span 2">History</span>
                  <span class="is-muted" style="grid-column:span 2">Current</span>
                  <span class="f2-vid-tok-lbl" style="grid-column:span 2">Future</span>
                </div>
                <div class="f2-tok-row">
                  ${tokSpan('t-hist-faint', 2)}${tokSpan('t-vid-faint', 2)}${tokSpan('t-denoise f2-tout-vid', 2, ' style="--tc:var(--vid);--c:0"')}
                </div>
              </div>
            </div>

            <div class="f2-cell f2-col-act f2-r5-act">
              <div class="f2-tok-strip">
                <div class="f2-tok-caps">
                  <span class="is-muted" style="grid-column:span 1">State</span>
                  <span class="f2-act-tok-lbl" style="grid-column:span 5">Action</span>
                </div>
                <div class="f2-tok-row">
                  ${tokSpan('t-state-faint', 1)}${tokSpan('t-denoise f2-tout-act', 5, ' style="--tc:var(--act);--c:0"')}
                </div>
              </div>
            </div>

            <!-- Row 6: Decoded Outputs -->
            <div class="f2-cell f2-col-vlm f2-r6-vlm f2-out-vlm">
              <div class="f2-vqa-box">
                <div class="f2-vqa-q">${escapeHTML(ep0.subtaskPrompt || 'Q: What is the current subtask?')}</div>
                <div class="f2-vqa-a">${escapeHTML(ep0.subtaskAnswer || '')}</div>
              </div>
              <div class="f2-out-foot">VQA &amp; Subtask</div>
            </div>

            <div class="f2-cell f2-col-vid f2-r6-vid f2-out-vid">
              <div class="f2-out-vid-body">
                <div class="f2-ctx-mini">
                  <div class="f2-ctx-thumb is-hist">
                    <img class="f2-ctx-hist" alt="" decoding="async"/>
                    <span>History</span>
                  </div>
                  <div class="f2-ctx-thumb is-cur">
                    <img class="f2-ctx-cur" alt="" decoding="async"/>
                    <span>Current</span>
                  </div>
                </div>
                <div class="f2-pred-screen">
                  <img class="f2-img-pred" alt="" decoding="async"/>
                  ${predVideosHtml}
                  <canvas class="f2-pred-noise" width="128" height="72"></canvas>
                  <span class="f2-vid-badge">Noise</span>
                  <span class="f2-fut-pill">Future</span>
                </div>
              </div>
              <div class="f2-out-foot">Predicted Future Video</div>
            </div>

            <div class="f2-cell f2-col-act f2-r6-act f2-out-act">
              <div class="f2-out-act-body">
                <div class="f2-chart"><svg aria-hidden="true"></svg></div>
                <div class="f2-exec-screen">
                  <img class="f2-img-exec" alt="" decoding="async"/>
                  ${execVideosHtml}
                  <span class="f2-exec-tag">Rollout</span>
                </div>
              </div>
              <div class="f2-out-foot">Action Trajectory &amp; Closed-Loop Rollout</div>
            </div>
          </div>
        </div>
      </div>

      <!-- Right Stacked Insets matching Report Fig. 2 -->
      <div class="f2-side">
        <div class="f2-card f2-mask-card">
          <div class="f2-card-head">
            <h3 class="f2-card-title">Cross-Modal Interaction</h3>
            <span class="f2-status-pill" id="f2-mask-pill">Attention Mask</span>
          </div>
          <div class="f2-mask-wrap">
            <div class="f2-mask-grid" role="grid" aria-label="Cross-modal Q by KV attention visibility matrix">
              <div class="f2-mask-corner">Q \\ KV</div>
              ${maskHeaderCols}
              ${maskGridCells}
            </div>
            <div class="f2-mask-legend" aria-hidden="true">
              <span><i class="vis"></i>Visible</span>
              <span><i class="inv"></i>Invisible</span>
            </div>
          </div>
          <div class="f2-side-note" id="f2-mask-note">
            Action queries attend to VLM, Current, and Future video KV; Video does not attend to Action tokens.
          </div>
        </div>

        <div class="f2-card f2-rope-card">
          <div class="f2-card-head">
            <h3 class="f2-card-title">Modality-Aligned RoPE</h3>
            <span class="f2-status-pill" id="f2-rope-pill">Shared Clock</span>
          </div>
          <div class="f2-rope-sub">
            <span>Video-Video Attention</span>
            <em>3D RoPE</em>
          </div>
          <div class="f2-rope-svg-wrap">
            <svg class="f2-rope-svg" aria-hidden="true"></svg>
          </div>
          <div class="f2-rope-sub">
            <span>Action-Video Attention</span>
            <em>1D RoPE</em>
          </div>
          <div class="f2-side-note" id="f2-rope-note">
            Current and Future video timestamps align directly with the 1D action timeline.
          </div>
        </div>
      </div>
    </div>
    <div class="f2-stage-bar" id="f2-stage-bar" role="status" aria-live="polite">
      <span class="f2-stage-tag" id="f2-stage-tag">${escapeHTML(stagesData.s3?.label || 'Stage 3 · Joint World-Action')}</span>
      <span class="f2-stage-copy" id="f2-stage-copy">${escapeHTML(stagesData.s3?.summary || '')}</span>
    </div>
  `;

  const $ = sel => host.querySelector(sel);
  const $$ = sel => Array.from(host.querySelectorAll(sel));

  const masterEl = $('.f2-master');
  const masterLinksSvg = $('.f2-master-links');
  const mmBandEl = $('.f2-mm-band');
  const maskCardEl = $('.f2-mask-card');
  const maskGridEl = $('.f2-mask-grid');
  const stageEl = $('.f2-stage');
  const wiresSvg = $('.f2-wires');
  const statusPillEl = $('#f2-status-pill');
  const maskPillEl = $('#f2-mask-pill');
  const maskNoteEl = $('#f2-mask-note');
  const ropePillEl = $('#f2-rope-pill');
  const ropeNoteEl = $('#f2-rope-note');
  const stageTagEl = $('#f2-stage-tag');
  const stageCopyEl = $('#f2-stage-copy');
  const stageBtns = stageSwitch ? Array.from(stageSwitch.querySelectorAll('[data-arch-stage]')) : [];

  const vlmImg = $('.f2-img-vlm');
  const groundSvg = $('.f2-ground-svg');
  const groundRect = $('.f2-ground-rect');
  const instrTextEl = $('.f2-instr-text');
  const histPrevImg = $('.f2-img-hist-prev');
  const histImg = $('.f2-img-hist');
  const curImg = $('.f2-img-cur');
  const ctxHistImg = $('.f2-ctx-hist');
  const ctxCurImg = $('.f2-ctx-cur');
  const predImg = $('.f2-img-pred');
  const execImg = $('.f2-img-exec');
  const vqaQEl = $('.f2-vqa-q');
  const vqaAEl = $('.f2-vqa-a');

  const inNoiseCanvas = $('.f2-in-noise');
  const inNctx = inNoiseCanvas.getContext('2d');
  const predNoiseCanvas = $('.f2-pred-noise');
  const predNctx = predNoiseCanvas.getContext('2d');
  const vidBadgeEl = $('.f2-vid-badge');
  const futPillEl = $('.f2-fut-pill');
  const execTagEl = $('.f2-exec-tag');
  const vidTokLblEl = $('.f2-vid-tok-lbl');
  const actTokLblEl = $('.f2-act-tok-lbl');

  const predVids = $$('.f2-pred-screen video');
  const execVids = $$('.f2-exec-screen video');
  const barEls = $$('.f2-state-bars i');
  const tokOutVid = $$('.f2-tout-vid');
  const tokOutAct = $$('.f2-tout-act');
  const stepBtns = $$('.f2-steps button');
  const chartBox = $('.f2-chart');
  const chartSvg = $('.f2-chart svg');
  const ropeSvg = $('.f2-rope-svg');
  const maskColEls = $$('.f2-mask-col');
  const maskRowBtns = $$('.f2-mask-row-btn');
  const maskCells = $$('.f2-mask-cell');
  const epBtns = epGroup ? Array.from(epGroup.querySelectorAll('[data-arch-ep]')) : [];

  // Reusable fine grain tile for noisy latent tokens
  {
    const c = document.createElement('canvas');
    c.width = 28;
    c.height = 28;
    const ctx = c.getContext('2d');
    const im = ctx.createImageData(28, 28);
    for (let i = 0; i < im.data.length; i += 4) {
      const g = 108 + Math.random() * 142;
      im.data[i] = g * 0.94;
      im.data[i + 1] = g * 0.95;
      im.data[i + 2] = g;
      im.data[i + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
    host.style.setProperty('--af-noise', `url(${c.toDataURL()})`);
  }

  function fillNoiseCanvas(ctx, w, h) {
    const im = ctx.createImageData(w, h);
    const d = im.data;
    for (let i = 0; i < d.length; i += 4) {
      const g = 68 + Math.random() * 155;
      const j = (Math.random() - 0.5) * 34;
      d[i] = g * 0.86 + 10 + j;
      d[i + 1] = g * 0.90 + 14;
      d[i + 2] = Math.min(255, g * 1.08 + 24 - j);
      d[i + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
  }
  fillNoiseCanvas(inNctx, inNoiseCanvas.width, inNoiseCanvas.height);
  fillNoiseCanvas(predNctx, predNoiseCanvas.width, predNoiseCanvas.height);

  function syncTrainStageUI() {
    const info = stagesData[activeStage] || stagesData.s3 || {};
    if (activeStage === 's1' || activeStage === 's2') {
      host.dataset.trainStage = activeStage;
    } else {
      delete host.dataset.trainStage;
    }
    if (stageTagEl) stageTagEl.textContent = info.label || activeStage.toUpperCase();
    if (stageCopyEl) stageCopyEl.textContent = info.summary || '';
    stageBtns.forEach(btn => {
      const on = btn.dataset.archStage === activeStage;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-pressed', String(on));
    });
  }

  // ---------- Cross-Modal Interaction Mask Sync & Automatic Mapping ----------
  let lastMaskKey = '';

  function syncMaskHighlight(ph, p = 0, force = false) {
    const manualRow = hoverMaskRow !== null ? hoverMaskRow : pinnedMaskRow;
    let activeRows;
    let autoFocusRow = null;

    if (manualRow !== null) {
      activeRows = new Set([manualRow]);
    } else if (activeStage === 's1') {
      autoFocusRow = 0;
      activeRows = new Set([0]);
    } else if (activeStage === 's2') {
      if (ph === 'obs') {
        autoFocusRow = p < 0.34 ? 0 : p < 0.67 ? 1 : 2;
        activeRows = new Set([autoFocusRow]);
      } else {
        autoFocusRow = 3;
        activeRows = new Set([3]);
      }
    } else if (ph === 'obs') {
      autoFocusRow = p < 0.34 ? 0 : p < 0.67 ? 1 : 2;
      activeRows = new Set([autoFocusRow]);
    } else if (ph === 'den') {
      autoFocusRow = p < 0.5 ? 3 : 4;
      activeRows = new Set([autoFocusRow]);
    } else if (ph === 'pred' || ph === 'hold') {
      activeRows = new Set([3, 4]);
    } else {
      autoFocusRow = 4;
      activeRows = new Set([4]);
    }

    const mmMapOn = (ph === 'den' && activeStage !== 's1') || hoverMmBand || manualRow !== null;
    if (mmMapOn) host.dataset.mmMap = 'active';
    else delete host.dataset.mmMap;

    const stateKey = `${activeStage}:${ph}:${manualRow ?? 'auto'}:${autoFocusRow ?? 'pair'}:${mmMapOn ? 1 : 0}`;
    if (!force && stateKey === lastMaskKey) return;
    lastMaskKey = stateKey;

    const singleFocus = manualRow !== null ? manualRow : autoFocusRow;
    const visCols = new Set();
    activeRows.forEach(rIdx => {
      const row = maskRows[rIdx];
      if (!row) return;
      row.mask.forEach((vis, cIdx) => {
        if (vis) visCols.add(cIdx);
      });
    });

    maskColEls.forEach((colEl, cIdx) => {
      colEl.classList.toggle('is-vis', visCols.has(cIdx));
    });

    maskRowBtns.forEach((btn, idx) => {
      const isPinned = pinnedMaskRow === idx;
      const on = activeRows.has(idx);
      btn.classList.toggle('is-active', on);
      btn.setAttribute('aria-pressed', String(isPinned));
    });

    maskCells.forEach(cell => {
      const r = Number(cell.dataset.mr);
      const vis = cell.dataset.vis === '1';
      const rowActive = activeRows.has(r);
      cell.classList.toggle('is-live', rowActive && vis);
      cell.classList.toggle('f2-mask-dim', singleFocus !== null && !rowActive);
    });

    if (singleFocus !== null && maskRows[singleFocus]) {
      maskPillEl.textContent = `${maskRows[singleFocus].label} Q`;
      maskNoteEl.textContent = maskRows[singleFocus].summary;
    } else {
      maskPillEl.textContent = 'Future + Action';
      maskNoteEl.textContent = 'Action queries attend to VLM, Current, and Future video KV; Video does not attend to Action tokens.';
    }
  }

  if (mmBandEl) {
    mmBandEl.addEventListener('pointerenter', () => {
      hoverMmBand = true;
      syncMaskHighlight(curPh || 'pred', curPhaseProg, true);
      updateMmBridge(curPh || 'pred', curPhaseProg);
    });
    mmBandEl.addEventListener('pointerleave', () => {
      hoverMmBand = false;
      syncMaskHighlight(curPh || 'pred', curPhaseProg, true);
      updateMmBridge(curPh || 'pred', curPhaseProg);
    });
    mmBandEl.addEventListener('click', () => {
      const activeIdx = curK >= 0 ? curK : 0;
      pinnedEp = activeIdx;
      pinnedMaskRow = null;
      loadVideos();
      const baseCycle = Math.floor(clock / L);
      curPh = '';
      clock = baseCycle * L + PHASE_OFFSET[1] + 10;
      lastTs = null;
      renderFrame();
    });
  }

  maskRowBtns.forEach(btn => {
    const rIdx = Number(btn.dataset.maskRow);
    btn.addEventListener('pointerenter', () => {
      hoverMaskRow = rIdx;
      syncMaskHighlight(curPh || 'pred', curPhaseProg, true);
      updateMmBridge(curPh || 'pred', curPhaseProg);
    });
    btn.addEventListener('pointerleave', () => {
      hoverMaskRow = null;
      syncMaskHighlight(curPh || 'pred', curPhaseProg, true);
      updateMmBridge(curPh || 'pred', curPhaseProg);
    });
    btn.addEventListener('click', () => {
      pinnedMaskRow = pinnedMaskRow === rIdx ? null : rIdx;
      syncMaskHighlight(curPh || 'pred', curPhaseProg, true);
      updateMmBridge(curPh || 'pred', curPhaseProg);
    });
  });

  maskCells.forEach(cell => {
    const rIdx = Number(cell.dataset.mr);
    cell.addEventListener('pointerenter', () => {
      hoverMaskRow = rIdx;
      syncMaskHighlight(curPh || 'pred', curPhaseProg, true);
      updateMmBridge(curPh || 'pred', curPhaseProg);
    });
    cell.addEventListener('pointerleave', () => {
      hoverMaskRow = null;
      syncMaskHighlight(curPh || 'pred', curPhaseProg, true);
      updateMmBridge(curPh || 'pred', curPhaseProg);
    });
    cell.addEventListener('click', () => {
      pinnedMaskRow = pinnedMaskRow === rIdx ? null : rIdx;
      syncMaskHighlight(curPh || 'pred', curPhaseProg, true);
      updateMmBridge(curPh || 'pred', curPhaseProg);
    });
  });

  // ---------- Modality-Aligned RoPE Inset (3D Video-Video + 1D Action-Video) ----------
  let rp = {};
  function buildRope() {
    const wrap = ropeSvg.parentNode;
    const w = Math.max(210, wrap.clientWidth || 248);
    const h = 144;
    ropeSvg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    ropeSvg.innerHTML = '';

    const padX = 14;
    const spanW = w - padX * 2;
    const xHist = padX + spanW * 0.14;
    const xCur = padX + spanW * 0.42;
    const xFut1 = padX + spanW * 0.68;
    const xFut2 = padX + spanW * 0.89;

    const yGridTop = 18;
    const cellS = 12;
    const gapS = 2.5;
    const gridW = cellS * 2 + gapS;

    // Subtle 3D RoPE header bracket over video grids
    const videoSlices = [
      {x: xHist, lbl: 'History', sub: 'Past', fill: '#cfd7f0', stroke: '#7c90c9', proj: false},
      {x: xCur, lbl: 'Current', sub: 'Now', fill: '#617acc', stroke: '#385abf', proj: true},
      {x: xFut1, lbl: 'Future', sub: 'Near', fill: '#7c93db', stroke: '#385abf', proj: true},
      {x: xFut2, lbl: 'Future', sub: 'Horizon', fill: '#94a8e4', stroke: '#385abf', proj: true}
    ];

    // 1D Action-Video clock axis near bottom
    const yAxis = 104;
    const yActTok = 114;
    const actStart = xCur;
    const actEnd = w - padX - 4;

    // Vertical projection lines mapping t_v -> t_a (Current & Future onto 1D Action Clock; History excluded)
    const projLines = [];
    videoSlices.forEach(s => {
      const gx = s.x - gridW / 2;
      const cap = svgEl('text', {
        x: s.x.toFixed(1),
        y: 11,
        'text-anchor': 'middle',
        'font-size': 8.6,
        'font-weight': 650,
        fill: s.proj ? '#385abf' : '#64738B'
      }, ropeSvg);
      cap.textContent = s.lbl;

      // Back offset square to suggest 3D (t_v, h, w) spatiotemporal block
      svgEl('rect', {
        x: (gx + 3).toFixed(1),
        y: (yGridTop - 3).toFixed(1),
        width: gridW.toFixed(1),
        height: gridW.toFixed(1),
        rx: 3,
        fill: 'none',
        stroke: s.stroke,
        'stroke-width': 0.9,
        opacity: 0.38
      }, ropeSvg);

      // 2x2 spatial grid (h, w)
      for (let r = 0; r < 2; r++) {
        for (let c = 0; c < 2; c++) {
          svgEl('rect', {
            x: (gx + c * (cellS + gapS)).toFixed(1),
            y: (yGridTop + r * (cellS + gapS)).toFixed(1),
            width: cellS,
            height: cellS,
            rx: 2.5,
            fill: s.fill,
            stroke: s.stroke,
            'stroke-width': 0.9
          }, ropeSvg);
        }
      }

      const tLbl = svgEl('text', {
        x: s.x.toFixed(1),
        y: yGridTop + gridW + 11,
        'text-anchor': 'middle',
        'font-size': 8.5,
        'font-weight': 600,
        fill: '#64738B'
      }, ropeSvg);
      tLbl.textContent = s.sub;

      if (s.proj) {
        const pLine = svgEl('line', {
          x1: s.x.toFixed(1),
          y1: yGridTop + gridW + 14,
          x2: s.x.toFixed(1),
          y2: yAxis - 2,
          stroke: '#6a4dc0',
          'stroke-width': 1.25,
          'stroke-dasharray': '2.5 2.5',
          opacity: 0.65
        }, ropeSvg);
        svgEl('circle', {
          cx: s.x.toFixed(1),
          cy: yAxis,
          r: 2.5,
          fill: '#6a4dc0'
        }, ropeSvg);
        projLines.push(pLine);
      } else {
        // Excluded packed history marker
        const noLine = svgEl('line', {
          x1: s.x.toFixed(1),
          y1: yGridTop + gridW + 14,
          x2: s.x.toFixed(1),
          y2: yAxis - 10,
          stroke: '#cbd5e1',
          'stroke-width': 1,
          'stroke-dasharray': '2 2.5'
        }, ropeSvg);
        noLine.setAttribute('opacity', '0.7');
      }
    });

    // Shared timeline axis
    svgEl('line', {
      x1: (padX - 2).toFixed(1),
      y1: yAxis,
      x2: (w - padX + 2).toFixed(1),
      y2: yAxis,
      stroke: '#cbd5e4',
      'stroke-width': 1.4
    }, ropeSvg);
    svgEl('path', {
      d: `M${(w - padX - 2).toFixed(1)},${yAxis - 3} L${(w - padX + 3).toFixed(1)},${yAxis} L${(w - padX - 2).toFixed(1)},${yAxis + 3}`,
      fill: 'none',
      stroke: '#94a3b8',
      'stroke-width': 1.3
    }, ropeSvg);

    // Past segment vs active horizon highlight
    svgEl('line', {
      x1: xHist.toFixed(1),
      y1: yAxis,
      x2: xCur.toFixed(1),
      y2: yAxis,
      stroke: 'rgba(97, 122, 204, 0.45)',
      'stroke-width': 2.6
    }, ropeSvg);

    const execBar = svgEl('line', {
      x1: actStart.toFixed(1),
      y1: yAxis,
      x2: actStart.toFixed(1),
      y2: yAxis,
      stroke: '#21847E',
      'stroke-width': 3
    }, ropeSvg);

    // 1D Action tokens along [actStart .. actEnd]
    const nAct = 7;
    const tokGap = 3.5;
    const totalSpan = Math.max(76, actEnd - actStart);
    const tokW = (totalSpan - tokGap * (nAct - 1)) / nAct;
    const actRects = [];
    for (let i = 0; i < nAct; i++) {
      const tx = actStart + i * (tokW + tokGap);
      svgEl('line', {
        x1: (tx + tokW / 2).toFixed(1),
        y1: yAxis,
        x2: (tx + tokW / 2).toFixed(1),
        y2: yActTok - 2,
        stroke: 'rgba(106, 77, 192, 0.45)',
        'stroke-width': 1
      }, ropeSvg);
      const r = svgEl('rect', {
        x: tx.toFixed(1),
        y: yActTok,
        width: tokW.toFixed(1),
        height: 13,
        rx: 2.5,
        fill: i === 0 ? '#6a4dc0' : '#9377e0',
        opacity: i === 0 ? 0.95 : 0.78
      }, ropeSvg);
      actRects.push(r);
    }

    const sLbl = svgEl('text', {
      x: (actStart - 5).toFixed(1),
      y: yActTok + 9.5,
      'text-anchor': 'end',
      'font-size': 8.2,
      'font-weight': 650,
      fill: '#6a4dc0'
    }, ropeSvg);
    sLbl.textContent = 'Action';

    // Sweeping playhead on shared clock
    const playG = svgEl('g', {opacity: 0}, ropeSvg);
    svgEl('line', {
      x1: 0,
      y1: yAxis - 12,
      x2: 0,
      y2: yActTok + 15,
      stroke: '#21847E',
      'stroke-width': 1.6
    }, playG);
    const playTxt = svgEl('text', {
      x: 0,
      y: yAxis - 15,
      'text-anchor': 'middle',
      'font-size': 8.2,
      'font-weight': 700,
      fill: '#21847E'
    }, playG);
    playTxt.textContent = 'now';

    rp = {actStart, actEnd, projLines, actRects, execBar, playG};
  }

  function drawRope(ph, clean, prog) {
    if (!rp.actRects) return;
    const {actStart, actEnd, projLines, actRects, execBar, playG} = rp;
    const alignActive = ph === 'den' || ph === 'pred' || ph === 'hold';
    projLines.forEach(l => {
      l.setAttribute('opacity', alignActive ? '0.96' : '0.48');
    });

    actRects.forEach((r, idx) => {
      if (idx === 0) {
        r.setAttribute('opacity', '0.96');
      } else {
        const c = ph === 'obs' ? 0.32 : 0.35 + 0.62 * clamp(clean * 1.15 - idx * 0.05);
        r.setAttribute('opacity', c.toFixed(2));
      }
    });

    if (ph === 'pred' || ph === 'hold' || ph === 'act') {
      const xNow = actStart + clamp(prog) * (actEnd - actStart);
      playG.setAttribute('opacity', '1');
      playG.setAttribute('transform', `translate(${xNow.toFixed(1)},0)`);
      execBar.setAttribute('x2', (ph === 'act' ? xNow : actStart).toFixed(1));
      ropePillEl.textContent = ph === 'act' ? 'Executing' : 'Time-Aligned';
    } else {
      playG.setAttribute('opacity', '0');
      execBar.setAttribute('x2', actStart.toFixed(1));
      ropePillEl.textContent = ph === 'den' ? 'Aligning' : 'Shared Clock';
    }

    if (ropeData.length >= 3) {
      if (ph === 'obs') ropeNoteEl.textContent = ropeData[0].summary;
      else if (ph === 'den') ropeNoteEl.textContent = ropeData[1].summary;
      else if (ph === 'pred' || ph === 'hold') ropeNoteEl.textContent = ropeData[2].summary;
      else ropeNoteEl.textContent = 'Current and Future video timestamps align directly with the 1D action timeline.';
    }
  }

  // ---------- Geometry & SVG Connectors on Main Report Fig. 2 Stage ----------
  let G = null;
  let loopFlow = null;
  let mmBridge = null;

  function relRectIn(container, node) {
    const s = container.getBoundingClientRect();
    const r = node.getBoundingClientRect();
    return {
      l: r.left - s.left,
      t: r.top - s.top,
      r: r.right - s.left,
      b: r.bottom - s.top,
      w: r.width,
      h: r.height,
      cx: r.left - s.left + r.width / 2,
      cy: r.top - s.top + r.height / 2
    };
  }

  function relRect(node) {
    return relRectIn(stageEl, node);
  }


  function layout() {
    if (host.hidden || stageEl.clientWidth === 0) return;
    const mob = narrowMQ.matches;

    wiresSvg.innerHTML = '';
    loopFlow = null;
    const W = stageEl.clientWidth;
    const H = stageEl.clientHeight;
    wiresSvg.setAttribute('viewBox', `0 0 ${W} ${H}`);

    const addArrowDown = (x, y, cls) => {
      svgEl('path', {
        d: `M${(x - 3.1).toFixed(1)},${(y - 4.2).toFixed(1)} L${x.toFixed(1)},${y.toFixed(1)} L${(x + 3.1).toFixed(1)},${(y - 4.2).toFixed(1)}`,
        class: `${cls} w-head`
      }, wiresSvg);
    };

    if (!mob) {
      const STAGE_CLS = ['w-stage-in', 'w-stage-in', 'w-stage-mid', 'w-stage-out', 'w-stage-out'];
      const cols = [
        {cls: 'w-vlm', cells: ['.f2-r1-vlm', '.f2-r2-vlm', '.f2-r3-vlm', '.f2-bb.vlm', '.f2-r5-vlm', '.f2-r6-vlm']},
        {cls: 'w-vid', cells: ['.f2-r1-vid', '.f2-r2-vid', '.f2-r3-vid', '.f2-bb.vid', '.f2-r5-vid', '.f2-r6-vid']},
        {cls: 'w-act', cells: ['.f2-r1-act', '.f2-r2-act', '.f2-r3-act', '.f2-bb.act', '.f2-r5-act', '.f2-r6-act']}
      ];

      cols.forEach(col => {
        const rects = col.cells.map(sel => relRect($(sel)));
        const cx = rects[3].cx;
        for (let i = 0; i < rects.length - 1; i++) {
          const isFinalOut = i === rects.length - 2;
          const y1 = rects[i].b + 1;
          const y2 = rects[i + 1].t - (isFinalOut ? 1.5 : 1);
          if (y2 > y1 + 1) {
            const fullCls = `${col.cls} ${STAGE_CLS[i]}`;
            svgEl('line', {
              x1: cx.toFixed(1),
              y1: y1.toFixed(1),
              x2: cx.toFixed(1),
              y2: y2.toFixed(1),
              class: fullCls
            }, wiresSvg);
            if (isFinalOut) {
              addArrowDown(cx, y2, fullCls);
            }
          }
        }
      });

      // Closed-loop execution return path along right margin (Row 6 Action -> Row 1 Action State)
      const r6Act = relRect($('.f2-r6-act'));
      const r1Act = relRect($('.f2-r1-act'));
      const xLoop = Math.min(W - 2, r6Act.r + 7);
      const yStart = r6Act.cy;
      const yEnd = r1Act.cy;
      const rad = 8;
      const loopD = `M${(r6Act.r + 1).toFixed(1)},${yStart.toFixed(1)} H${(xLoop - rad).toFixed(1)} Q${xLoop.toFixed(1)},${yStart.toFixed(1)} ${xLoop.toFixed(1)},${(yStart - rad).toFixed(1)} V${(yEnd + rad).toFixed(1)} Q${xLoop.toFixed(1)},${yEnd.toFixed(1)} ${(xLoop - rad).toFixed(1)},${yEnd.toFixed(1)} H${(r1Act.r + 2).toFixed(1)}`;

      svgEl('path', {d: loopD, class: 'w-loop'}, wiresSvg);
      const flowEl = svgEl('path', {d: loopD, class: 'w-loop-flow'}, wiresSvg);
      const flowLen = flowEl.getTotalLength();
      const segLen = Math.max(28, Math.min(64, flowLen * 0.16));
      flowEl.setAttribute('stroke-dasharray', `${segLen.toFixed(1)} ${(flowLen + segLen + 8).toFixed(1)}`);
      flowEl.setAttribute('stroke-dashoffset', segLen.toFixed(1));
      loopFlow = {el: flowEl, len: flowLen, seg: segLen};

      svgEl('path', {
        d: `M${(r1Act.r + 6.5).toFixed(1)},${(yEnd - 3.1).toFixed(1)} L${(r1Act.r + 2).toFixed(1)},${yEnd.toFixed(1)} L${(r1Act.r + 6.5).toFixed(1)},${(yEnd + 3.1).toFixed(1)}`,
        class: 'w-loop w-head'
      }, wiresSvg);
    }

    // Callout bridge mapping Multi-Modal Attention -> Cross-Modal Interaction inset
    if (masterLinksSvg) {
      masterLinksSvg.innerHTML = '';
      mmBridge = null;
      const mW = masterEl.clientWidth;
      const mH = masterEl.clientHeight;
      if (!mob && mW > 0 && mH > 0 && mmBandEl && maskCardEl) {
        const mmR = relRectIn(masterEl, mmBandEl);
        const cardR = relRectIn(masterEl, maskCardEl);
        if (cardR.l > mmR.r + 12) {
          masterLinksSvg.setAttribute('viewBox', `0 0 ${mW} ${mH}`);
          const gridR = maskGridEl ? relRectIn(masterEl, maskGridEl) : cardR;
          const x1 = mmR.r + 1;
          const y1 = mmR.cy;
          const x2 = cardR.l;
          const y2 = clamp(gridR.cy, cardR.t + 26, cardR.b - 22);
          const mainCardR = relRectIn(masterEl, $('.f2-main-card'));
          const xTurn = (mainCardR.r + cardR.l) / 2;
          const dy = y2 - y1;
          let bridgeD;
          if (Math.abs(dy) < 5) {
            bridgeD = `M${x1.toFixed(1)},${y1.toFixed(1)} L${x2.toFixed(1)},${y2.toFixed(1)}`;
          } else {
            const sgn = dy > 0 ? 1 : -1;
            const cr = Math.min(7, Math.abs(dy) / 2, Math.max(2.5, (xTurn - x1) * 0.45), Math.max(2.5, (x2 - xTurn) * 0.45));
            bridgeD = `M${x1.toFixed(1)},${y1.toFixed(1)} H${(xTurn - cr).toFixed(1)} Q${xTurn.toFixed(1)},${y1.toFixed(1)} ${xTurn.toFixed(1)},${(y1 + sgn * cr).toFixed(1)} V${(y2 - sgn * cr).toFixed(1)} Q${xTurn.toFixed(1)},${y2.toFixed(1)} ${(xTurn + cr).toFixed(1)},${y2.toFixed(1)} H${x2.toFixed(1)}`;
          }

          svgEl('path', {d: bridgeD, class: 'mm-bridge-base'}, masterLinksSvg);
          const bFlow = svgEl('path', {d: bridgeD, class: 'mm-bridge-flow'}, masterLinksSvg);
          const bLen = bFlow.getTotalLength();
          const bSeg = Math.max(24, Math.min(54, bLen * 0.24));
          bFlow.setAttribute('stroke-dasharray', `${bSeg.toFixed(1)} ${(bLen + bSeg + 8).toFixed(1)}`);
          bFlow.setAttribute('stroke-dashoffset', bSeg.toFixed(1));

          const x2Anchor = cardR.l;
          svgEl('circle', {
            cx: x1.toFixed(1),
            cy: y1.toFixed(1),
            r: '2.6',
            class: 'mm-bridge-dot'
          }, masterLinksSvg);
          svgEl('circle', {
            cx: x2Anchor.toFixed(1),
            cy: y2.toFixed(1),
            r: '2.6',
            class: 'mm-bridge-dot'
          }, masterLinksSvg);

          mmBridge = {el: bFlow, len: bLen, seg: bSeg};
        }
      }
    }

    G = {
      mob,
      stageW: W,
      chartW: Math.max(105, chartBox.clientWidth),
      chartH: Math.max(74, chartBox.clientHeight)
    };
    buildChart();
    buildRope();
  }

  // ---------- Action Chunk Trajectory Chart (Flow-Matching Denoising) ----------
  const ACOL = ['#6344c4', '#8b6ce8', '#415FD5', '#a389f0', '#21847E'];
  let cPaths = [];
  let cHead = null;
  let cBand = null;
  let cNoise = [];

  function reseedNoise() {
    cNoise = episodes[0].actionCurves.map(curve =>
      curve.map(() => {
        let u = 0;
        for (let i = 0; i < 4; i++) u += Math.random();
        return (u - 2) / 1.15;
      })
    );
  }
  reseedNoise();

  function buildChart() {
    const w = G.chartW;
    const h = G.chartH;
    chartSvg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    chartSvg.innerHTML = '';
    svgEl('line', {x1: 0, y1: h - 13, x2: w, y2: h - 13, stroke: '#cbd5e4', 'stroke-width': 1.2}, chartSvg);
    const t0 = svgEl('text', {x: 0, y: h - 1.5, 'font-size': 9, fill: '#64738B', 'font-family': 'inherit'}, chartSvg);
    t0.textContent = 'Now';
    const tmid = svgEl('text', {x: w / 2, y: h - 1.5, 'font-size': 8.6, fill: '#8C99AC', 'text-anchor': 'middle', 'font-family': 'inherit'}, chartSvg);
    tmid.textContent = 'EEF + Gripper';
    const t1 = svgEl('text', {x: w, y: h - 1.5, 'font-size': 9, fill: '#64738B', 'text-anchor': 'end', 'font-family': 'inherit'}, chartSvg);
    t1.textContent = 'Horizon';
    cBand = svgEl('rect', {x: 0, y: 2, width: 0, height: h - 15.5, rx: 2, fill: 'rgba(33, 132, 126, 0.13)'}, chartSvg);
    cPaths = episodes[0].actionCurves.map((_, j) =>
      svgEl('path', {
        fill: 'none',
        stroke: ACOL[j % ACOL.length],
        'stroke-width': j === 4 ? 1.9 : 1.5,
        'stroke-linejoin': 'round',
        'stroke-linecap': 'round'
      }, chartSvg)
    );
    cHead = svgEl('line', {x1: 0, y1: 2, x2: 0, y2: h - 13.5, stroke: '#21847E', 'stroke-width': 1.5, opacity: 0}, chartSvg);
  }

  function drawChart(epIdx, noiseAmp) {
    if (!G || !cPaths.length) return;
    const w = G.chartW;
    const h = G.chartH - 14.5;
    const pad = 4;
    episodes[epIdx].actionCurves.forEach((series, j) => {
      const n = series.length;
      let d = '';
      for (let i = 0; i < n; i++) {
        const v = clamp(series[i] + noiseAmp * 0.34 * (cNoise[j]?.[i] || 0), -0.1, 1.1);
        const x = (i / (n - 1)) * w;
        const y = pad + (1 - v) * (h - 2 * pad);
        d += `${i ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`;
      }
      cPaths[j].setAttribute('d', d);
      cPaths[j].setAttribute('opacity', (1 - 0.42 * noiseAmp).toFixed(2));
    });
  }

  function updateLoopFlow(ph, p) {
    if (!loopFlow || !loopFlow.el.isConnected) return;
    if (ph === 'act' && activeStage === 's3') {
      const prog = ease(p);
      const offset = loopFlow.seg - prog * (loopFlow.len + loopFlow.seg);
      const alpha = Math.min(0.92, Math.sin(clamp(p) * Math.PI) * 1.35);
      loopFlow.el.setAttribute('stroke-dashoffset', offset.toFixed(1));
      loopFlow.el.style.opacity = alpha.toFixed(2);
    } else {
      loopFlow.el.style.opacity = '0';
    }
  }

  function updateMmBridge(ph, p) {
    if (!mmBridge || !mmBridge.el.isConnected) return;
    const manualOn = hoverMmBand || hoverMaskRow !== null || pinnedMaskRow !== null;
    if (ph === 'den' && activeStage !== 's1') {
      // Two smooth sweeps aligned with Future Q (first half) and Action Q (second half)
      const subP = (clamp(p) * 2) % 1;
      const prog = ease(subP);
      const offset = mmBridge.seg - prog * (mmBridge.len + mmBridge.seg);
      const alpha = Math.min(0.95, Math.sin(clamp(subP) * Math.PI) * 1.4);
      mmBridge.el.setAttribute('stroke-dasharray', `${mmBridge.seg.toFixed(1)} ${(mmBridge.len + mmBridge.seg + 8).toFixed(1)}`);
      mmBridge.el.setAttribute('stroke-dashoffset', offset.toFixed(1));
      mmBridge.el.style.opacity = alpha.toFixed(2);
    } else if (manualOn) {
      mmBridge.el.setAttribute('stroke-dasharray', `${(mmBridge.len + 4).toFixed(1)} ${(mmBridge.len + 8).toFixed(1)}`);
      mmBridge.el.setAttribute('stroke-dashoffset', '0');
      mmBridge.el.style.opacity = '0.82';
    } else {
      mmBridge.el.style.opacity = '0';
    }
  }

  // ---------- Runtime State Machine ----------
  let clock = 0;
  let lastTs = null;
  let rafId = 0;
  let running = false;
  let inViewport = false;
  let dynamicMediaNear = false;
  let curK = -1;
  let curCycle = -1;
  let curPh = '';
  let curPhaseProg = 0;
  let lastNoiseDraw = -999;

  const setBars = vals => {
    barEls.forEach((b, j) => {
      b.style.setProperty('--v', (0.08 + 0.92 * clamp(vals[j] ?? 0.5)).toFixed(3));
    });
  };

  const seekVideoTo = (v, sec) => {
    if (!v) return;
    const target = Math.max(0, Number(sec) || 0);
    v.dataset.startSec = String(target);
    const applySeek = () => {
      try {
        const maxT = Number.isFinite(v.duration) && v.duration > 0 ? Math.max(0, v.duration - 0.15) : target;
        v.currentTime = Math.min(target, maxT);
      } catch (_) {}
    };
    if (v.readyState >= 1) {
      applySeek();
    } else if (!v._afSeekPending) {
      v._afSeekPending = true;
      v.addEventListener('loadedmetadata', () => {
        v._afSeekPending = false;
        const latest = Math.max(0, Number(v.dataset.startSec) || 0);
        try {
          const maxT = Number.isFinite(v.duration) && v.duration > 0 ? Math.max(0, v.duration - 0.15) : latest;
          v.currentTime = Math.min(latest, maxT);
        } catch (_) {}
      }, {once: true});
    }
  };

  const playSafe = v => {
    if (!v) return;
    if (!v.src && v.dataset.afSrc) {
      v.src = v.dataset.afSrc;
      v.removeAttribute('data-af-src');
    }
    if (v.src || v.currentSrc) {
      const p = v.play();
      if (p && typeof p.catch === 'function') p.catch(() => {});
    }
  };

  function loadEpisodeImages(k) {
    const ep = episodes[k];
    const curSrc = ep.currentPoster || ep.scenePoster;
    const histSrc = ep.historyPoster || ep.scenePoster;
    const histPrevSrc = ep.historyPrevPoster || histSrc;
    vlmImg.src = curSrc;
    if (histPrevImg) histPrevImg.src = histPrevSrc;
    histImg.src = histSrc;
    curImg.src = curSrc;
    ctxHistImg.src = histSrc;
    ctxCurImg.src = curSrc;
    predImg.src = curSrc;
    execImg.src = curSrc;
    predVids[k].poster = curSrc;
    execVids[k].poster = curSrc;
  }

  function syncEpisodeUI(k) {
    const ep = episodes[k];
    if (dynamicMediaNear) loadEpisodeImages(k);

    instrTextEl.textContent = ep.instruction;
    vqaQEl.textContent = ep.subtaskPrompt || 'Q: What is the current subtask?';
    vqaAEl.textContent = ep.subtaskAnswer || '';

    const [gw, gh, [x0, y0, x1, y1]] = ep.grounding || [320, 180, [136, 125, 153, 143]];
    groundSvg.setAttribute('viewBox', `0 0 ${gw} ${gh}`);
    groundRect.setAttribute('x', x0);
    groundRect.setAttribute('y', y0);
    groundRect.setAttribute('width', Math.max(4, x1 - x0));
    groundRect.setAttribute('height', Math.max(4, y1 - y0));

    epBtns.forEach((btn, idx) => {
      const on = idx === k;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-pressed', String(on));
    });
  }

  function enterEpisodeCycle(k) {
    curK = k;
    syncEpisodeUI(k);
    if (running) loadVideos(k);
    const startSec = episodes[k].startSec || 0;
    predVids.forEach((v, i) => {
      v.pause();
      if (i === k) {
        seekVideoTo(v, startSec);
        v.classList.add('on');
      } else {
        v.classList.remove('on');
      }
    });
    execVids.forEach((v, i) => {
      v.pause();
      if (i === k) {
        seekVideoTo(v, startSec);
        v.classList.remove('on');
      } else {
        v.classList.remove('on');
      }
    });
    setBars(episodes[k].stateInit);
    reseedNoise();
  }

  function enterPhase(ph) {
    curPh = ph;
    host.dataset.ph = ph === 'hold' ? 'pred' : ph;
    const sIdx = STEP_IDX[ph];
    stepBtns.forEach(b => b.classList.toggle('on', Number(b.dataset.s) === sIdx));
    syncMaskHighlight(ph, 0, true);

    const ep = episodes[curK] || episodes[0];
    const startSec = ep.startSec || 0;
    const remSec = Math.max(1.2, (ep.horizonSec || 3.2) - startSec);
    const pv = predVids[curK];
    const ev = execVids[curK];

    if (ph === 'pred') {
      if (pv) {
        seekVideoTo(pv, startSec);
        pv.playbackRate = clamp(remSec / ((T.pred - 180) / 1000), 0.75, 2.0);
        if (running) playSafe(pv);
      }
      if (ev) ev.classList.remove('on');
    } else if (ph === 'act') {
      if (ev) {
        seekVideoTo(ev, startSec);
        ev.classList.add('on');
        ev.playbackRate = clamp(remSec / ((T.act - 120) / 1000), 0.85, 2.4);
        if (running) playSafe(ev);
      }
    } else if (ph === 'obs') {
      if (ev) { ev.pause(); ev.classList.remove('on'); }
      if (pv) { pv.pause(); seekVideoTo(pv, startSec); }
    }
  }

  function renderFrame() {
    if (!G) layout();
    if (!G) return;

    const cycleIdx = Math.floor(clock / L);
    const k = pinnedEp !== null ? pinnedEp : (cycleIdx % N);
    const u = clock - cycleIdx * L;

    let ph = 'act';
    let p = 1;
    let acc = 0;
    for (const name of PHASES) {
      if (u < acc + T[name]) {
        ph = name;
        p = (u - acc) / T[name];
        break;
      }
      acc += T[name];
    }

    if (cycleIdx !== curCycle || k !== curK) {
      curCycle = cycleIdx;
      enterEpisodeCycle(k);
    }
    if (ph !== curPh) {
      enterPhase(ph);
    }
    curPhaseProg = p;
    syncMaskHighlight(ph, p);

    const ep = episodes[k];
    const clean = ph === 'obs' ? 0 : ph === 'den' ? stepped(p, 4) : 1;

    // Status pill & token/video badges
    if (ph === 'obs') {
      statusPillEl.textContent = '01 Encode & Ground';
      vidBadgeEl.textContent = 'Noise';
      futPillEl.textContent = 'Future';
      execTagEl.textContent = 'Standby';
    } else if (ph === 'den') {
      statusPillEl.textContent = '02 Flow Denoise';
      vidBadgeEl.textContent = 'Denoising';
      futPillEl.textContent = 'Future';
      execTagEl.textContent = 'Standby';
    } else if (ph === 'pred' || ph === 'hold') {
      statusPillEl.textContent = '03 Predict World & Action';
      vidBadgeEl.textContent = 'Predicted';
      futPillEl.textContent = 'Future';
      execTagEl.textContent = 'Ready';
    } else {
      statusPillEl.textContent = '04 Closed-Loop Rollout';
      vidBadgeEl.textContent = 'Predicted';
      futPillEl.textContent = 'Future';
      execTagEl.textContent = 'Executing';
    }

    vidTokLblEl.textContent = 'Future';
    actTokLblEl.textContent = 'Action';

    // Input noise canvas (always noisy prior) + dissolving predicted video noise canvas
    const predNoiseAlpha = ph === 'obs' ? smooth(p / 0.32) * 0.92 : (1 - clean) * 0.92;
    predNoiseCanvas.style.opacity = predNoiseAlpha.toFixed(3);
    if (clock - lastNoiseDraw > 85) {
      fillNoiseCanvas(inNctx, inNoiseCanvas.width, inNoiseCanvas.height);
      if (predNoiseAlpha > 0.02) {
        fillNoiseCanvas(predNctx, predNoiseCanvas.width, predNoiseCanvas.height);
      }
      lastNoiseDraw = clock;
    }

    // Output token strip clarity progression (Row 5)
    tokOutVid.forEach((t, i) => t.style.setProperty('--c', clamp(clean * 1.28 - i * 0.09).toFixed(3)));
    tokOutAct.forEach((t, i) => t.style.setProperty('--c', clamp(clean * 1.28 - 0.04 - i * 0.09).toFixed(3)));
    if (ph === 'den' && Math.floor(p * 4) !== Math.floor(Math.max(0, p - 0.02) * 4)) {
      reseedNoise();
    }

    // Action chunk trajectory chart & playhead
    drawChart(k, ph === 'obs' ? 1 : 1 - clean);
    let sharedProg = 0;
    if (ph === 'pred' || ph === 'hold') {
      const pv = predVids[k];
      const startSec = ep.startSec || 0;
      sharedProg = pv && pv.duration && !pv.paused
        ? clamp((pv.currentTime - startSec) / Math.max(0.4, pv.duration - startSec))
        : clamp((u - T.obs - T.den) / T.pred);
      cHead.setAttribute('opacity', '1');
      cHead.setAttribute('x1', (sharedProg * G.chartW).toFixed(1));
      cHead.setAttribute('x2', (sharedProg * G.chartW).toFixed(1));
      cBand.setAttribute('width', '0');
    } else if (ph === 'act') {
      sharedProg = ease(p);
      cHead.setAttribute('opacity', '0');
      cBand.setAttribute('width', (sharedProg * G.chartW).toFixed(1));
    } else {
      cHead.setAttribute('opacity', '0');
      cBand.setAttribute('width', '0');
    }

    // Modality-aligned RoPE inset & proprioceptive state bars
    drawRope(ph, clean, sharedProg);
    if (ph === 'act') {
      setBars(lerpArr(ep.stateInit, ep.stateEnd, ease(p)));
    } else if (ph === 'obs') {
      setBars(ep.stateInit);
    }

    // Smooth closed-loop return sweep & Multi-Modal Attention -> Cross-Modal Interaction mapping
    updateLoopFlow(ph, p);
    updateMmBridge(ph, p);
  }

  function tick(ts) {
    rafId = 0;
    if (!running) return;
    if (lastTs !== null) clock += Math.min(64, ts - lastTs);
    lastTs = ts;
    renderFrame();
    rafId = requestAnimationFrame(tick);
  }

  function renderStillFrame(k = 0) {
    curK = k;
    syncEpisodeUI(k);
    predVids.forEach((v, i) => { v.pause(); v.classList.toggle('on', i === k); });
    execVids.forEach((v, i) => { v.pause(); v.classList.toggle('on', i === k); });
    predNoiseCanvas.style.opacity = '0';
    tokOutVid.concat(tokOutAct).forEach(t => t.style.setProperty('--c', '1'));
    setBars(episodes[k].stateInit);
    if (!G) layout();
    drawChart(k, 0);
    if (cHead) {
      cHead.setAttribute('opacity', '0');
      cBand.setAttribute('width', '0');
    }
    drawRope('pred', 1, 0);
    stepBtns.forEach((b, idx) => b.classList.toggle('on', idx === 2));
    host.dataset.ph = 'pred';
    curPh = 'pred';
    curPhaseProg = 0;
    syncMaskHighlight('pred', 0, true);
    statusPillEl.textContent = 'Unified World-Action';
    vidBadgeEl.textContent = 'Predicted';
    futPillEl.textContent = 'Future';
    execTagEl.textContent = 'Rollout';
    vidTokLblEl.textContent = 'Future';
    actTokLblEl.textContent = 'Action';
    if (loopFlow && loopFlow.el.isConnected) loopFlow.el.style.opacity = '0';
    updateMmBridge('pred', 0);
  }

  function loadVideos(k = pinnedEp ?? Math.max(0, curK)) {
    [predVids[k], execVids[k]].forEach(v => {
      if (v.dataset.afSrc) {
        v.preload = 'metadata';
        v.src = v.dataset.afSrc;
        v.removeAttribute('data-af-src');
      }
    });
  }

  function startLoop() {
    if (running || isStillMode() || userPaused || viewMode !== 'dynamic') return;
    loadVideos();
    running = true;
    lastTs = null;
    if (curK < 0) {
      curCycle = -1;
      curPh = '';
    } else if (curPh === 'pred') {
      playSafe(predVids[curK]);
    } else if (curPh === 'act') {
      playSafe(execVids[curK]);
    }
    rafId = requestAnimationFrame(tick);
  }

  function stopLoop() {
    running = false;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    predVids.concat(execVids).forEach(v => v.pause());
  }

  function syncViewMode() {
    const isPaper = viewMode === 'paper';
    if (archCaption) archCaption.hidden = !isPaper;
    toolbar.hidden = false;
    host.hidden = isPaper;
    paperView.hidden = !isPaper;
    if (epGroup) epGroup.hidden = isPaper;
    if (stageSwitch) stageSwitch.hidden = isPaper;
    if (pauseBtn) pauseBtn.hidden = isPaper || isStillMode();

    toolbar.querySelectorAll('[data-arch-view]').forEach(btn => {
      const on = btn.dataset.archView === viewMode;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-pressed', String(on));
    });

    if (isPaper) {
      stopLoop();
      return;
    }

    layout();
    if (isStillMode()) {
      renderStillFrame(pinnedEp ?? 0);
    } else if (inViewport && !userPaused) {
      startLoop();
    } else {
      renderFrame();
    }
  }

  // --- Interactive Controls (Episode Switch, Phase Jump, Pause, View Mode) ---
  epGroup?.addEventListener('click', e => {
    const btn = e.target.closest('[data-arch-ep]');
    if (!btn) return;
    const idx = Number(btn.dataset.archEp);
    if (!Number.isFinite(idx) || idx < 0 || idx >= N) return;
    pinnedEp = pinnedEp === idx ? null : idx;
    loadVideos();
    curCycle = -1;
    curPh = '';
    clock = idx * L;
    lastTs = null;
    if (isStillMode()) {
      renderStillFrame(idx);
    } else {
      renderFrame();
      if (inViewport && !userPaused) startLoop();
    }
  });

  stepBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      const s = Number(btn.dataset.s);
      const activeIdx = curK >= 0 ? curK : 0;
      pinnedEp = activeIdx;
      loadVideos();
      const baseCycle = Math.floor(clock / L);
      curPh = '';
      clock = baseCycle * L + (PHASE_OFFSET[s] ?? 0) + 10;
      lastTs = null;
      renderFrame();
      if (!running && !isStillMode()) {
        const epAct = episodes[activeIdx] || episodes[0];
        const stSec = epAct.startSec || 0;
        const midSec = stSec + Math.max(0.5, ((epAct.horizonSec || 3) - stSec) * 0.5);
        if (s === 2 && predVids[activeIdx]) {
          seekVideoTo(predVids[activeIdx], midSec);
        } else if (s === 3 && execVids[activeIdx]) {
          execVids[activeIdx].classList.add('on');
          seekVideoTo(execVids[activeIdx], midSec);
        }
      }
    });
  });

  stageSwitch?.addEventListener('click', e => {
    const btn = e.target.closest('[data-arch-stage]');
    if (!btn) return;
    const st = btn.dataset.archStage;
    if (!st || !stagesData[st]) return;
    activeStage = st;
    pinnedMaskRow = null;
    syncTrainStageUI();
    syncMaskHighlight(curPh || 'pred', curPhaseProg, true);
    updateLoopFlow(curPh || 'pred', curPhaseProg);
    updateMmBridge(curPh || 'pred', curPhaseProg);
  });

  pauseBtn?.addEventListener('click', () => {
    userPaused = !userPaused;
    pauseBtn.setAttribute('aria-pressed', String(userPaused));
    pauseBtn.textContent = userPaused ? 'Resume' : 'Pause';
    if (userPaused) stopLoop();
    else if (inViewport) startLoop();
  });

  toolbar.querySelector('.arch-view-switch')?.addEventListener('click', e => {
    const btn = e.target.closest('[data-arch-view]');
    if (!btn) return;
    viewMode = btn.dataset.archView;
    hideChartTip();
    syncViewMode();
  });

  function useLayoutDefault() {
    viewMode = compactScreen.matches ? 'paper' : 'dynamic';
    hideChartTip();
    syncViewMode();
  }

  // Keep manual selections until the viewport crosses into the other layout.
  syncTrainStageUI();
  useLayoutDefault();
  if (viewMode === 'dynamic') renderStillFrame(0);
  compactScreen.addEventListener('change', useLayoutDefault);

  if ('ResizeObserver' in window) {
    let lastSig = '';
    const ro = new ResizeObserver(() => {
      if (viewMode === 'paper' || host.hidden) return;
      const w = Math.round(stageEl.clientWidth);
      const mw = Math.round(masterEl.clientWidth);
      const mh = Math.round(masterEl.clientHeight);
      const sig = `${w}x${mw}x${mh}`;
      if (!w || sig === lastSig) return;
      lastSig = sig;
      layout();
      if (!running) {
        if (isStillMode()) renderStillFrame(curK >= 0 ? curK : 0);
        else renderFrame();
      } else {
        updateMmBridge(curPh || 'pred', curPhaseProg);
      }
    });
    ro.observe(stageEl);
    ro.observe(masterEl);
  }
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => { if (viewMode !== 'paper') layout(); });
  }

  whenMediaNear(host, () => {
    dynamicMediaNear = true;
    loadEpisodeImages(Math.max(0, curK));
    if (!isStillMode()) loadVideos();
  });

  if (!STATIC_CHARTS && 'IntersectionObserver' in window) {
    new IntersectionObserver(entries => {
      entries.forEach(e => {
        inViewport = e.isIntersecting && (e.intersectionRatio >= 0.35 || e.intersectionRect.height >= window.innerHeight * 0.35);
        if (inViewport) startLoop();
        else stopLoop();
      });
    }, {threshold: [0, 0.15, 0.35, 0.55, 0.8]}).observe(host);

    const onMotionChange = () => {
      if (viewMode === 'paper') return;
      if (pauseBtn) pauseBtn.hidden = isStillMode();
      if (isStillMode()) {
        stopLoop();
        renderStillFrame(curK >= 0 ? curK : 0);
      } else if (inViewport && !userPaused && viewMode === 'dynamic') {
        startLoop();
      }
    };
    if (prefersReducedMotion.addEventListener) prefersReducedMotion.addEventListener('change', onMotionChange);
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) stopLoop();
      else if (inViewport && !userPaused && viewMode === 'dynamic') startLoop();
    });
  }
})();

// ---------------------------------------------------------------------------
// 1. Robot Benchmarks (#bench) — 8-panel interactive column charts
// ---------------------------------------------------------------------------
const benchContainer = document.getElementById('bench');
const benchFiltersEl = document.getElementById('bench-filters');
const benchHighlight = document.getElementById('bench-highlight');

if (benchContainer && Array.isArray(content.benchmarkGroups)) {
  const flatPanels = [];
  content.benchmarkGroups.forEach((group, gi) => {
    group.panels.forEach((panel, pi) => {
      const id = `${gi}-${pi}`;
      const bestBaseScore = Math.max(...panel.baselines.map(([, s]) => Number.isFinite(s) ? s : -Infinity));
      flatPanels.push({...panel, id, bestBaseScore});
    });
  });

  let activeGroupFilter = 'all';

  // Render category filter pills
  if (benchFiltersEl) {
    const filterItems = [
      {id: 'all', label: `All (${flatPanels.length})`},
      ...content.benchmarkGroups.map((g, gi) => ({id: String(gi), label: g.name}))
    ];
    benchFiltersEl.innerHTML = filterItems.map(f =>
      `<button type="button" class="filter-chip${f.id === activeGroupFilter ? ' active' : ''}" data-group-filter="${escapeHTML(f.id)}" aria-pressed="${f.id === activeGroupFilter}">${escapeHTML(f.label)}</button>`
    ).join('');
    benchFiltersEl.addEventListener('click', event => {
      const btn = event.target.closest('[data-group-filter]');
      if (!btn) return;
      activeGroupFilter = btn.dataset.groupFilter;
      benchFiltersEl.querySelectorAll('[data-group-filter]').forEach(b => {
        const on = b.dataset.groupFilter === activeGroupFilter;
        b.classList.toggle('active', on);
        b.setAttribute('aria-pressed', String(on));
      });
      const groups = [...benchContainer.querySelectorAll('.bench-group')];
      const single = activeGroupFilter !== 'all';
      benchContainer.classList.toggle('single-group', single);
      groups.forEach((sec, gi) => {
        const show = !single || String(gi) === activeGroupFilter;
        sec.hidden = !show;
      });
      // Rebuild visible charts so single-group view uses crisp wider layout
      requestAnimationFrame(() => {
        benchContainer.querySelectorAll('.bench-chart-host').forEach(host => {
          if (host.closest('[hidden]')) return;
          const play = host._renderChart?.();
          host._playChart = play;
          playedCharts.add(host);
          play?.(true);
        });
      });
    });
  }

  if (benchHighlight) {
    const highlight = () => { benchContainer.dataset.spotlight = benchHighlight.value; };
    benchHighlight.addEventListener('change', highlight);
    highlight();
  }

  // Build group + panel DOM shells
  benchContainer.innerHTML = content.benchmarkGroups.map(({name, description, panels}, gi) => `
    <section class="bench-group" data-group-index="${gi}" aria-labelledby="bench-group-${gi}">
      <div class="bench-group-head">
        <h4 id="bench-group-${gi}"><span class="bench-letter">(${String.fromCharCode(97 + gi)})</span> ${escapeHTML(name)}</h4>
        <p class="bench-definition">${escapeHTML(description)}</p>
      </div>
      <div class="bench-pair">
        ${panels.map((panel, pi) => {
          const id = `${gi}-${pi}`;
          return `<article class="bench-panel">
            <h5 id="bench-title-${id}">${escapeHTML(panel.name)}</h5>
            <div class="bench-chart-host" data-panel-id="${id}"></div>
          </article>`;
        }).join('')}
      </div>
    </section>
  `).join('');

  function renderBenchPanelSvg(host, panel) {
    host.innerHTML = '';
    const W = Math.max(244, Math.round(host.clientWidth || 260));
    const [low, high] = panel.range;
    const scores = [
      ...panel.baselines.map(([policy, score]) => ({
        policy,
        score,
        isOurs: false,
        isPi05: policy.includes('π0.5'),
        isBestBase: score === panel.bestBaseScore
      })),
      {
        policy: 'HWM-0',
        score: panel.hwm,
        isOurs: true,
        isPi05: false,
        isBestBase: false
      }
    ];

    const padL = 45;
    const padR = 8;
    const padT = 34;
    const plotH = W >= 300 ? 114 : 104;
    const bottom = padT + plotH;
    const labelZone = 84;
    const H = bottom + labelZone;
    const plotW = W - padL - padR;
    const step = plotW / scores.length;
    const bw = Math.min(32, Math.max(16, step * 0.56));

    const y = val => bottom - ((val - low) / (high - low)) * plotH;
    const descText = `${panel.metric}. Success rate, ${low} to ${high} percent; higher is better. Gray: baselines; blue: HWM-0. ` +
      scores.map(s => `${s.policy}: ${Number.isFinite(s.score) ? s.score + '%' : 'not reported'}`).join('; ') + '.';

    const svg = svgEl('svg', {
      class: 'bench-plot',
      viewBox: `0 0 ${W} ${H}`,
      role: 'img',
      'aria-labelledby': `bench-title-${panel.id}`,
      'aria-describedby': `bench-desc-${panel.id}`
    });
    const desc = svgEl('desc', {id: `bench-desc-${panel.id}`}, svg);
    desc.textContent = descText;

    svgEl('text', {
      class: 'bench-y-title', transform: `translate(10 ${padT + plotH / 2}) rotate(-90)`,
      'text-anchor': 'middle', 'aria-hidden': 'true'
    }, svg).textContent = 'Success rate (%) ↑';
    const legend = svgEl('g', {
      class: 'bench-panel-legend', transform: `translate(${padL} 4)`, 'aria-hidden': 'true'
    }, svg);
    [[0, 'Baselines', CHART_COLORS.base], [67, 'HWM-0', CHART_COLORS.hwm]].forEach(([x, label, fill]) => {
      svgEl('rect', {x, y: 1, width: 8, height: 8, rx: 1.5, fill}, legend);
      svgEl('text', {x: x + 12, y: 9}, legend).textContent = label;
    });

    // Gridlines and ticks
    panel.ticks.forEach(tick => {
      const ty = y(tick);
      svgEl('line', {
        class: tick === low ? 'bench-axis-base' : 'bench-gridline',
        x1: padL,
        x2: W - padR,
        y1: ty.toFixed(2),
        y2: ty.toFixed(2)
      }, svg);
      const tNode = svgEl('text', {
        class: 'bench-tick',
        x: padL - 6,
        y: ty.toFixed(2),
        dy: '0.32em',
        'text-anchor': 'end'
      }, svg);
      tNode.textContent = String(tick);
    });

    svgEl('path', {
      class: 'bench-axis',
      d: `M${padL} ${padT - 4}V${bottom}H${W - padR}`
    }, svg);

    if (low > 0) {
      svgEl('path', {
        class: 'bench-break',
        d: `M${padL - 3.5} ${bottom - 4}l7 -3.2m-7 -0.3l7 -3.2`
      }, svg);
    }

    const animItems = [];
    scores.forEach((item, idx) => {
      const cx = padL + (idx + 0.5) * step;
      const bx = cx - bw / 2;
      const measured = Number.isFinite(item.score);
      const color = item.isOurs ? CHART_COLORS.hwm : (item.isBestBase ? CHART_COLORS.bestBase : CHART_COLORS.base);
      const roleClasses = [
        'bench-series',
        item.isOurs ? 'ours' : 'baseline',
        item.isBestBase ? 'best-base' : '',
        item.isPi05 ? 'pi05' : ''
      ].filter(Boolean).join(' ');

      const g = svgEl('g', {class: roleClasses}, svg);
      const hoverBg = svgEl('rect', {
        class: 'bench-col-hl',
        x: (padL + idx * step + 1.5).toFixed(2),
        y: padT - 12,
        width: Math.max(8, step - 3).toFixed(2),
        height: plotH + 14,
        rx: 5
      }, g);
      void hoverBg;

      const barPath = svgEl('path', {
        class: 'bench-bar',
        d: '',
        fill: color
      }, g);

      if (measured && item.score <= low) {
        svgEl('rect', {
          x: bx.toFixed(2),
          y: bottom - 2,
          width: bw.toFixed(2),
          height: 2,
          fill: color
        }, g);
      }

      const valText = svgEl('text', {
        class: `bench-value${measured ? '' : ' unreported'}`,
        x: cx.toFixed(2),
        y: (bottom - 5).toFixed(2),
        'text-anchor': 'middle',
        opacity: 0
      }, g);
      valText.textContent = fmtScore(item.score, panel.decimals);

      const polText = svgEl('text', {
        class: 'bench-policy',
        transform: `translate(${(cx + 4).toFixed(2)} ${bottom + 14}) rotate(-42)`,
        'text-anchor': 'end'
      }, g);
      polText.textContent = item.policy;

      const hit = svgEl('rect', {
        class: 'bench-hit',
        x: (padL + idx * step).toFixed(2),
        y: padT - 12,
        width: step.toFixed(2),
        height: (H - padT + 8).toFixed(2),
        tabindex: '0',
        role: 'img',
        'aria-label': `${panel.name}, ${item.policy}: ${measured ? fmtScore(item.score, panel.decimals) + '%' : 'not reported'}`
      }, g);

      bindTip(hit, () => `<div class="tip-head">${escapeHTML(panel.name)}</div>
        <div class="tip-row">${tipSwatch(color)}<span>${escapeHTML(item.policy)}</span><b>${measured ? fmtScore(item.score, panel.decimals) + '%' : 'n/r'}</b></div>
        <div class="tip-sub">${escapeHTML(panel.metric)}</div>`);
      hit.addEventListener('pointerenter', () => g.classList.add('hovered'));
      hit.addEventListener('pointerleave', () => g.classList.remove('hovered'));
      hit.addEventListener('focus', () => g.classList.add('hovered'));
      hit.addEventListener('blur', () => g.classList.remove('hovered'));
      const targetH = measured ? Math.max(0, bottom - y(item.score)) : 0;
      animItems.push({barPath, valText, bx, targetH, measured});
    });

    host.appendChild(svg);

    return immediate => tweenChart(immediate ? 0 : 850, p => {
      for (const a of animItems) {
        const h = a.targetH * p;
        if (a.measured && h > 0) {
          a.barPath.setAttribute('d', colPath(a.bx, bottom - h, bw, h, 3.5));
        }
        a.valText.setAttribute('y', (bottom - h - 5).toFixed(2));
        a.valText.setAttribute('opacity', p > 0.55 ? ((p - 0.55) / 0.45).toFixed(2) : '0');
      }
    });
  }

  benchContainer.querySelectorAll('.bench-chart-host').forEach(host => {
    const panel = flatPanels.find(p => p.id === host.dataset.panelId);
    if (panel) registerChartHost(host, () => renderBenchPanelSvg(host, panel));
  });
}

// ---------------------------------------------------------------------------
// 2. Real-World Demos & Dexterous Quantitative Chart (#dex-results)
// ---------------------------------------------------------------------------
function renderDemos(key, items) {
  const target = document.getElementById(key);
  if (!target) return;
  target.innerHTML = items.filter(({video}) => video).map(({id, title, description, taskInstruction, subtask, video, poster, sources}) => `<article class="demo" data-demo-id="${escapeHTML(id || '')}">
    <div class="media">${mediaFor(video, title, '', 'deferred', poster, sources)}</div>
    <div class="body">
      <h4>${escapeHTML(title)}</h4>
      <p>${escapeHTML(description)}</p>
      ${taskInstruction || subtask ? `<p class="demo-subtask"><strong>${taskInstruction ? 'Task instruction:' : 'Example subtask:'}</strong> ${escapeHTML(taskInstruction || subtask)}</p>` : ''}
    </div>
  </article>`).join('');
}
Object.entries(content.demos).forEach(([key, items]) => renderDemos(key, items));

if (content.dexterousResults?.tasks?.length) {
  const dexBlock = document.getElementById('dex-results');
  const dexChartHost = document.getElementById('dex-chart');
  const dexSub = document.getElementById('dex-chart-sub');
  const dexMetricsEl = document.getElementById('dex-metrics');
  if (dexBlock && dexChartHost) {
    const {overall, tasks} = content.dexterousResults;
    let dexMetric = 'both'; // 'both' | 'ps' | 'sr'
    let activeDexId = null;

    const dexSummaryMeta = document.getElementById('dex-summary-meta');
    if (dexSummaryMeta) {
      dexSummaryMeta.textContent = `We evaluate dexterous manipulation across different objects and task conditions in ${overall.trials} real-robot trials, achieving an overall progress score of ${overall.ps.toFixed(1)}% and a success rate of ${overall.sr.toFixed(1)}%.`;
    }
    if (dexSub) {
      dexSub.textContent = `Ten trials per condition. Select a bar group to see the corresponding task.`;
    }

    function highlightDexDemo(demoId, scroll = false) {
      activeDexId = activeDexId === demoId ? null : demoId;
      document.querySelectorAll('#dex .demo').forEach(card => {
        card.classList.toggle('spotlight', Boolean(activeDexId && card.dataset.demoId === activeDexId));
      });
      dexChartHost._setDexActive?.(activeDexId);
      if (scroll && activeDexId) {
        const card = document.querySelector(`#dex .demo[data-demo-id="${activeDexId}"]`);
        card?.scrollIntoView({behavior: isReducedChartMotion() ? 'auto' : 'smooth', block: 'nearest'});
      }
    }

    function renderDexChart(animate = false) {
      dexChartHost.innerHTML = '';
      const W = Math.max(280, Math.round(dexChartHost.clientWidth || 720));
      const narrow = W < 560;
      const padL = narrow ? 36 : 42;
      const padR = narrow ? 8 : 14;
      const padT = 26;
      const plotH = narrow ? 150 : 168;
      const bottom = padT + plotH;
      const catH = narrow ? 48 : 48;
      const H = bottom + catH;
      const plotW = W - padL - padR;
      const band = plotW / tasks.length;
      const gap = narrow ? 6 : 12;
      const bw = Math.min(narrow ? 30 : 52, Math.max(16, (band * 0.66 - gap) / 2));
      const groupW = bw * 2 + gap;
      const showInlineSrText = bw >= 34;
      const y = val => bottom - (val / 100) * plotH;

      // Legend header above SVG
      const leg = document.createElement('div');
      leg.className = 'dex-inline-legend';
      leg.innerHTML = `
        <span><i class="legend-swatch" style="background:${CHART_COLORS.hwm}"></i>Standard condition</span>
        <span><i class="legend-swatch" style="background:${CHART_COLORS.hwmMid}"></i>Varied condition (unseen / cluttered / size shift)</span>
        ${dexMetric === 'both' ? `<span class="sr-mark-key"><i class="sr-line-icon"></i>Horizontal mark = Success Rate (SR)</span>` : ''}
      `;
      dexChartHost.appendChild(leg);

      const svg = svgEl('svg', {
        class: 'interactive-svg dex-svg',
        viewBox: `0 0 ${W} ${H}`,
        role: 'img',
        'aria-label': 'Dexterous physical interactions: evaluation across task variations'
      });

      [0, 25, 50, 75, 100].forEach(t => {
        const ty = y(t);
        svgEl('line', {
          class: t === 0 ? 'bench-axis-base' : 'bench-gridline',
          x1: padL,
          x2: W - padR,
          y1: ty.toFixed(2),
          y2: ty.toFixed(2)
        }, svg);
        const tl = svgEl('text', {
          class: 'bench-tick',
          x: padL - 6,
          y: ty.toFixed(2),
          dy: '0.32em',
          'text-anchor': 'end'
        }, svg);
        tl.textContent = `${t}%`;
      });

      const hlRect = svgEl('rect', {
        class: 'chart-band-hl',
        x: 0,
        y: 6,
        width: band - 8,
        height: H - 10,
        rx: 8,
        opacity: 0
      }, svg);

      const groupNodes = [];
      const catTitles = [];
      const anims = [];

      tasks.forEach((task, ti) => {
        const gx = padL + ti * band + (band - groupW) / 2;
        const g = svgEl('g', {class: 'chart-group'}, svg);
        groupNodes.push({id: task.demoId, node: g, index: ti});

        const conditions = [
          {key: 'standard', label: 'Standard', data: task.standard, color: CHART_COLORS.hwm},
          {key: 'varied', label: 'Varied', data: task.varied, color: CHART_COLORS.hwmMid}
        ];

        conditions.forEach((cond, ci) => {
          const x = gx + ci * (bw + gap);
          const cx = x + bw / 2;
          const mainVal = dexMetric === 'sr' ? cond.data.sr : cond.data.ps;
          const srVal = cond.data.sr;
          const barPath = svgEl('path', {d: '', fill: cond.color}, g);

          const topValText = narrow
            ? `${Math.round(mainVal)}%`
            : `${fmtCompact(mainVal)}%`;
          const topLabel = svgEl('text', {
            class: 'chart-val',
            x: cx.toFixed(2),
            y: (bottom - 6).toFixed(2),
            'text-anchor': 'middle',
            opacity: 0,
            style: `fill:${ci === 0 ? CHART_COLORS.hwmDeep : CHART_COLORS.ink}${narrow ? ';font-size:10px' : ''}`
          }, g);
          topLabel.textContent = topValText;

          let srGroup = null;
          if (dexMetric === 'both') {
            srGroup = svgEl('g', {class: 'sr-marker-group', opacity: 0}, g);
            svgEl('line', {
              x1: (x - 1.5).toFixed(2),
              x2: (x + bw + 1.5).toFixed(2),
              y1: y(srVal).toFixed(2),
              y2: y(srVal).toFixed(2),
              stroke: '#fff',
              'stroke-width': 3.4
            }, srGroup);
            svgEl('line', {
              x1: (x - 1.5).toFixed(2),
              x2: (x + bw + 1.5).toFixed(2),
              y1: y(srVal).toFixed(2),
              y2: y(srVal).toFixed(2),
              stroke: CHART_COLORS.ink,
              'stroke-width': 1.6
            }, srGroup);
            if (showInlineSrText) {
              const insideBar = mainVal - srVal >= 9 && srVal >= 14;
              const srText = svgEl('text', {
                class: 'sr-inline-val',
                x: cx.toFixed(2),
                y: (y(srVal) + (insideBar ? 12 : -5)).toFixed(2),
                'text-anchor': 'middle',
                fill: insideBar ? '#fff' : CHART_COLORS.ink
              }, srGroup);
              srText.textContent = `${fmtCompact(srVal)}%`;
            }
          }

          const hit = svgEl('rect', {
            class: 'bench-hit pickable',
            x: (x - gap / 2).toFixed(2),
            y: padT - 12,
            width: (bw + gap).toFixed(2),
            height: (plotH + catH + 6).toFixed(2),
            tabindex: '0',
            role: 'button',
            'aria-label': `${task.name} (${cond.label} — ${cond.data.setting}): Progress Score ${cond.data.ps}%, Success Rate ${cond.data.sr}%`
          }, g);

          bindTip(hit, () => `
            <div class="tip-head">${escapeHTML(task.name)} · ${escapeHTML(cond.label)}</div>
            <div class="tip-sub">${escapeHTML(cond.data.setting)} (10 trials)</div>
            <div class="tip-row">${tipSwatch(cond.color)}<span>Progress Score (PS)</span><b>${cond.data.ps.toFixed(2)}%</b></div>
            <div class="tip-row">${tipSwatch(CHART_COLORS.ink)}<span>Success Rate (SR)</span><b>${cond.data.sr.toFixed(1)}%</b></div>
          `);
          hit.addEventListener('click', () => highlightDexDemo(task.demoId, true));
          hit.addEventListener('keydown', e => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              highlightDexDemo(task.demoId, true);
            }
          });

          anims.push({barPath, topLabel, srGroup, x, targetH: (mainVal / 100) * plotH});
        });

        const cxGroup = padL + (ti + 0.5) * band;
        const titleNode = svgEl('text', {
          class: `chart-cat-title${narrow ? ' sm' : ''}`,
          x: cxGroup.toFixed(2),
          y: bottom + 17,
          'text-anchor': 'middle'
        }, g);
        if (narrow) {
          const words = task.name.split(' ');
          const lines = words.length > 2
            ? [words.slice(0, -1).join(' '), words[words.length - 1]]
            : words;
          lines.forEach((ln, li) => {
            const tsp = svgEl('tspan', {x: cxGroup.toFixed(2), dy: li ? '1.18em' : '0'}, titleNode);
            tsp.textContent = ln;
          });
        } else {
          titleNode.textContent = task.name;
          const subNode = svgEl('text', {
            class: 'chart-cat-sub',
            x: cxGroup.toFixed(2),
            y: bottom + 34,
            'text-anchor': 'middle'
          }, g);
          subNode.textContent = `${task.standard.setting}  |  ${task.varied.setting}`;
        }
        catTitles.push({id: task.demoId, node: titleNode});
      });

      dexChartHost._setDexActive = activeId => {
        groupNodes.forEach(({id, node, index}) => {
          const active = !activeId || id === activeId;
          node.setAttribute('opacity', active ? '1' : '0.35');
          if (activeId && id === activeId) {
            hlRect.setAttribute('x', (padL + index * band + 4).toFixed(2));
            hlRect.setAttribute('width', Math.max(10, band - 8).toFixed(2));
          }
        });
        catTitles.forEach(({id, node}) => node.classList.toggle('on', id === activeId));
        hlRect.setAttribute('opacity', activeId ? '1' : '0');
      };
      dexChartHost._setDexActive(activeDexId);

      dexChartHost.appendChild(svg);

      return immediate => tweenChart(immediate && !animate ? 0 : 750, p => {
        for (const a of anims) {
          const h = a.targetH * p;
          a.barPath.setAttribute('d', colPath(a.x, bottom - h, bw, h, 4));
          a.topLabel.setAttribute('y', (bottom - h - 6).toFixed(2));
          a.topLabel.setAttribute('opacity', p > 0.55 ? ((p - 0.55) / 0.45).toFixed(2) : '0');
          if (a.srGroup) a.srGroup.setAttribute('opacity', p > 0.7 ? ((p - 0.7) / 0.3).toFixed(2) : '0');
        }
      });
    }

    dexBlock.hidden = false;
    registerChartHost(dexChartHost, () => dexBlock.open ? renderDexChart() : null);
    dexBlock.addEventListener('toggle', () => {
      if (!dexBlock.open) return;
      const play = renderDexChart();
      dexChartHost._playChart = play;
      playedCharts.add(dexChartHost);
      play(true);
    });

    dexMetricsEl?.addEventListener('click', event => {
      const btn = event.target.closest('[data-dex-metric]');
      if (!btn || btn.dataset.dexMetric === dexMetric) return;
      dexMetric = btn.dataset.dexMetric;
      dexMetricsEl.querySelectorAll('[data-dex-metric]').forEach(b => {
        const on = b.dataset.dexMetric === dexMetric;
        b.classList.toggle('active', on);
        b.setAttribute('aria-pressed', String(on));
      });
      const play = renderDexChart(true);
      dexChartHost._playChart = play;
      playedCharts.add(dexChartHost);
      play?.(false);
    });
  }
}

// ---------------------------------------------------------------------------
// 3. DROID Real-World Manipulation (#droid-results) — Interactive Suite
// ---------------------------------------------------------------------------
if (content.droidFigure?.models && content.droidFigure?.tasks) {
  const {models, overall, tasks} = content.droidFigure;
  const droidPanel = document.getElementById('droid-panel');
  const droidTabList = document.querySelector('.droid-tabs');
  const droidTabs = [...droidTabList.querySelectorAll('.tab')];
  const droidMetricsEl = document.getElementById('droid-metrics');
  const droidLegendEl = document.getElementById('droid-legend');
  const droidFocusEl = document.getElementById('droid-focus');
  const droidChartHost = document.getElementById('droid-chart');
  const droidPickerEl = document.getElementById('droid-picker');
  const droidCaptionEl = document.getElementById('droid-chart-caption');

  const hwmIdx = models.findIndex(m => m.ours);
  const viewKeys = ['overall', 'atomic', 'compositional', 'all'];
  let currentViewIdx = 0;
  let droidMetric = 'both'; // 'both' | 'ps' | 'sr'
  let spotlightModelIdx = null; // null or 0..4
  let focusedTaskId = null; // task.id or null

  function getVisibleTasks(viewKey) {
    if (viewKey === 'atomic') return tasks.filter(t => t.group === 'atomic');
    if (viewKey === 'compositional') return tasks.filter(t => t.group === 'compositional');
    if (viewKey === 'all') return tasks;
    return [];
  }

  // Build interactive policy legend
  if (droidLegendEl) {
    droidLegendEl.innerHTML = models.map((m, mi) => {
      const col = m.ours ? CHART_COLORS.hwm : CHART_COLORS.droidModels[mi];
      return `<button type="button" class="legend-btn${m.ours ? ' ours-chip' : ''}" data-droid-model="${mi}" aria-pressed="false">
        <i class="legend-swatch" style="background:${col}"></i>
        <span>${escapeHTML(m.name)}</span>
      </button>`;
    }).join('') + `<span class="droid-key-hint" id="droid-key-hint"><i class="sr-line-icon"></i>Mark = Success Rate (SR)</span>`;

    const syncModelSpotlight = idx => {
      if (idx === null || idx === undefined) {
        delete droidPanel.dataset.modelSpotlight;
      } else {
        droidPanel.dataset.modelSpotlight = String(idx);
      }
    };

    droidLegendEl.addEventListener('click', event => {
      const btn = event.target.closest('[data-droid-model]');
      if (!btn) return;
      const idx = Number(btn.dataset.droidModel);
      spotlightModelIdx = spotlightModelIdx === idx ? null : idx;
      droidLegendEl.querySelectorAll('[data-droid-model]').forEach(b => {
        const on = Number(b.dataset.droidModel) === spotlightModelIdx;
        b.classList.toggle('active', on);
        b.setAttribute('aria-pressed', String(on));
      });
      syncModelSpotlight(spotlightModelIdx);
    });
    droidLegendEl.addEventListener('pointerover', event => {
      const btn = event.target.closest('[data-droid-model]');
      if (btn && spotlightModelIdx === null) syncModelSpotlight(Number(btn.dataset.droidModel));
    });
    droidLegendEl.addEventListener('pointerleave', () => syncModelSpotlight(spotlightModelIdx));
  }

  function renderDroidFocusStrip(viewKey) {
    if (!droidFocusEl) return;
    if (viewKey === 'overall' || !focusedTaskId) {
      droidFocusEl.hidden = true;
      droidFocusEl.innerHTML = '';
      return;
    }
    const task = tasks.find(t => t.id === focusedTaskId);
    if (!task) {
      droidFocusEl.hidden = true;
      return;
    }
    // Order models with HWM-0 first, then remaining models by PS descending
    const order = [hwmIdx, ...models.map((_, i) => i).filter(i => i !== hwmIdx)];
    droidFocusEl.hidden = false;
    droidFocusEl.innerHTML = `
      <div class="droid-focus-media">
        <img src="${escapeHTML(task.image)}" alt="${escapeHTML(task.name)} tabletop setup" loading="lazy"/>
      </div>
      <div class="droid-focus-body">
        <div class="droid-focus-head">
          <div>
            <span class="droid-focus-cat">${escapeHTML(task.category)}</span>
            <h4>${escapeHTML(task.name)}</h4>
          </div>
          <button type="button" class="focus-clear-btn" id="droid-clear-focus">Show all tasks</button>
        </div>
        <p>${escapeHTML(task.summary)}</p>
        <div class="droid-focus-bars">
          ${order.map(mi => {
            const m = models[mi];
            const col = m.ours ? CHART_COLORS.hwm : CHART_COLORS.droidModels[mi];
            const ps = task.ps[mi];
            const sr = task.sr[mi];
            return `<div class="focus-model-row${m.ours ? ' is-ours' : ''}">
              <span class="fm-name"><i class="legend-swatch" style="background:${col}"></i>${escapeHTML(m.name)}</span>
              <span class="fm-track"><i style="width:${Math.min(100, ps)}%;background:${col}"></i></span>
              <span class="fm-vals"><b>${fmtCompact(ps)}%</b> PS · ${fmtCompact(sr)}% SR</span>
            </div>`;
          }).join('')}
        </div>
      </div>`;
    droidFocusEl.querySelector('#droid-clear-focus')?.addEventListener('click', () => {
      setFocusedTask(null);
    });
  }

  function renderDroidTaskPicker(visibleTasks) {
    if (!droidPickerEl) return;
    if (!visibleTasks.length) {
      droidPickerEl.hidden = true;
      droidPickerEl.innerHTML = '';
      return;
    }
    droidPickerEl.hidden = false;
    droidPickerEl.classList.toggle('all-eight', visibleTasks.length > 4);
    droidPickerEl.innerHTML = visibleTasks.map(task => {
      const on = task.id === focusedTaskId;
      const hwmPs = task.ps[hwmIdx];
      const hwmSr = task.sr[hwmIdx];
      const badgeVal = droidMetric === 'sr'
        ? `${fmtCompact(hwmSr)}% SR`
        : (droidMetric === 'ps' ? `${fmtCompact(hwmPs)}% PS` : `${fmtCompact(hwmPs)}% / ${fmtCompact(hwmSr)}%`);
      return `<button type="button" class="droid-thumb${on ? ' on' : ''}" data-task-id="${escapeHTML(task.id)}" aria-pressed="${on}">
        <span class="droid-thumb-img">
          <img src="${escapeHTML(task.image)}" alt="${escapeHTML(task.name)}" loading="lazy"/>
        </span>
        <span class="droid-thumb-name">${escapeHTML(task.name)}</span>
        <span class="droid-thumb-score"><i class="legend-swatch ours"></i>${escapeHTML(badgeVal)}</span>
      </button>`;
    }).join('');
  }

  function setFocusedTask(taskId) {
    focusedTaskId = focusedTaskId === taskId ? null : taskId;
    const viewKey = viewKeys[currentViewIdx];
    renderDroidFocusStrip(viewKey);
    droidPickerEl?.querySelectorAll('.droid-thumb').forEach(btn => {
      const on = btn.dataset.taskId === focusedTaskId;
      btn.classList.toggle('on', on);
      btn.setAttribute('aria-pressed', String(on));
    });
    droidChartHost._setFocusedTask?.(focusedTaskId);
  }

  droidPickerEl?.addEventListener('click', event => {
    const btn = event.target.closest('.droid-thumb');
    if (btn) setFocusedTask(btn.dataset.taskId);
  });

  function renderDroidOverallSvg(host, animate = false) {
    host.innerHTML = '';
    const W = Math.max(300, Math.round(host.clientWidth || 780));
    const stacked = W < 660;
    const metricsToShow = droidMetric === 'ps'
      ? [{key: 'ps', title: 'Overall Progress Score (0–100%)', max: 100, values: overall.ps}]
      : (droidMetric === 'sr'
        ? [{key: 'sr', title: 'Overall Success Rate (0–50%)', max: 50, values: overall.sr}]
        : [
            {key: 'ps', title: 'Overall Progress Score (0–100%)', max: 100, values: overall.ps},
            {key: 'sr', title: 'Overall Success Rate (0–50%)', max: 50, values: overall.sr}
          ]);

    const wrapper = document.createElement('div');
    wrapper.className = `droid-overall-grid${metricsToShow.length === 1 || stacked ? ' single-col' : ''}`;
    host.appendChild(wrapper);

    const anims = [];
    metricsToShow.forEach(mCfg => {
      const colBox = document.createElement('div');
      colBox.className = 'droid-overall-panel';
      const heading = document.createElement('h4');
      heading.className = 'droid-subchart-title';
      heading.textContent = mCfg.title;
      colBox.appendChild(heading);
      wrapper.appendChild(colBox);

      const cW = Math.max(260, Math.round((metricsToShow.length === 2 && !stacked ? (W - 28) / 2 : W) - 4));
      const narrow = cW < 360;
      const labW = narrow ? 108 : 118;
      const padR = narrow ? 54 : 58;
      const padT = 8;
      const rowH = 38;
      const barH = 18;
      const axisH = 24;
      const cH = padT + models.length * rowH + axisH;
      const plotW = cW - labW - padR;

      const svg = svgEl('svg', {
        class: 'interactive-svg droid-overall-svg',
        viewBox: `0 0 ${cW} ${cH}`,
        role: 'img',
        'aria-label': mCfg.title
      });

      const ticks = mCfg.max === 100 ? [0, 25, 50, 75, 100] : [0, 10, 20, 30, 40, 50];
      ticks.forEach(t => {
        const tx = labW + (t / mCfg.max) * plotW;
        svgEl('line', {
          class: t === 0 ? 'bench-axis-base' : 'bench-gridline',
          x1: tx.toFixed(2),
          x2: tx.toFixed(2),
          y1: padT,
          y2: cH - axisH
        }, svg);
        const tl = svgEl('text', {
          class: 'bench-tick',
          x: tx.toFixed(2),
          y: cH - 7,
          'text-anchor': 'middle'
        }, svg);
        tl.textContent = `${t}%`;
      });

      const bestVal = Math.max(...mCfg.values);
      models.forEach((m, mi) => {
        const val = mCfg.values[mi];
        const top = padT + mi * rowH;
        const by = top + (rowH - barH) / 2;
        const color = m.ours ? CHART_COLORS.hwm : CHART_COLORS.droidModels[mi];
        const g = svgEl('g', {
          class: `droid-series${m.ours ? ' ours' : ''}`,
          'data-model-idx': String(mi)
        }, svg);

        const lab = svgEl('text', {
          class: `droid-row-label${m.ours ? ' ours' : ''}`,
          x: labW - 10,
          y: by + barH / 2 + 4.5,
          'text-anchor': 'end'
        }, g);
        lab.textContent = m.name;

        svgEl('rect', {
          x: labW,
          y: by,
          width: plotW,
          height: barH,
          rx: 4,
          fill: CHART_COLORS.track
        }, g);

        const bar = svgEl('path', {d: '', fill: color}, g);
        const valNode = svgEl('text', {
          class: `chart-val${m.ours ? ' ours' : ''}${val === bestVal ? ' best' : ''}`,
          x: labW + 6,
          y: by + barH / 2 + 4.5,
          opacity: 0
        }, g);
        valNode.textContent = `${val.toFixed(2)}%`;

        const hit = svgEl('rect', {
          class: 'bench-hit',
          x: 0,
          y: top,
          width: cW,
          height: rowH,
          tabindex: '0',
          role: 'button',
          'aria-label': `${m.name} (${m.org}): Overall PS ${overall.ps[mi].toFixed(2)}%, Overall SR ${overall.sr[mi].toFixed(2)}%`
        }, g);

        bindTip(hit, () => `<div class="tip-head">${escapeHTML(m.name)} <span class="tip-org">· ${escapeHTML(m.org)}</span></div>
          <div class="tip-row">${tipSwatch(color)}<span>Overall Progress (PS)</span><b>${overall.ps[mi].toFixed(2)}%</b></div>
          <div class="tip-row">${tipSwatch(CHART_COLORS.ink)}<span>Overall Success (SR)</span><b>${overall.sr[mi].toFixed(2)}%</b></div>`);

        anims.push({bar, valNode, labW, by, barH, targetW: (val / mCfg.max) * plotW});
      });

      colBox.appendChild(svg);
    });

    host._setFocusedTask = null;
    return immediate => tweenChart(immediate && !animate ? 0 : 800, p => {
      for (const a of anims) {
        const w = Math.max(2, a.targetW * p);
        a.bar.setAttribute('d', rowPath(a.labW, a.by, w, a.barH, 4));
        a.valNode.setAttribute('x', (a.labW + w + 7).toFixed(2));
        a.valNode.setAttribute('opacity', p > 0.5 ? ((p - 0.5) / 0.5).toFixed(2) : '0');
      }
    });
  }

  function renderDroidTasksSvg(host, visibleTasks, animate = false) {
    host.innerHTML = '';
    const hostW = Math.max(300, Math.round(host.clientWidth || 780));
    const nT = visibleTasks.length;
    // For 8 tasks on narrow screens, allow clean horizontal scroll inside the chart host rather than squishing 40 bars
    const minW = nT > 4 ? 760 : 300;
    const W = Math.max(minW, hostW);
    const narrow = W < 560;
    const padL = 40;
    const padR = 10;
    const padT = 26;
    const plotH = narrow ? 168 : 192;
    const bottom = padT + plotH;
    const catH = narrow ? 52 : 44;
    const H = bottom + catH;
    const plotW = W - padL - padR;
    const band = plotW / nT;
    const nM = models.length;
    const gap = nT > 4 || narrow ? 2 : 3.5;
    const bw = Math.min(nT > 4 ? 14 : (narrow ? 14 : 24), (band * 0.8 - gap * (nM - 1)) / nM);
    const groupW = bw * nM + gap * (nM - 1);
    const showValLabels = bw >= 16;
    const y = val => bottom - (val / 100) * plotH;

    const scroller = document.createElement('div');
    scroller.className = 'droid-svg-scroll';
    host.appendChild(scroller);

    const svg = svgEl('svg', {
      class: 'interactive-svg droid-tasks-svg',
      viewBox: `0 0 ${W} ${H}`,
      style: minW > hostW ? `min-width:${minW}px` : '',
      role: 'img',
      'aria-label': `DROID per-task comparison across ${nT} tasks`
    });

    [0, 25, 50, 75, 100].forEach(t => {
      const ty = y(t);
      svgEl('line', {
        class: t === 0 ? 'bench-axis-base' : 'bench-gridline',
        x1: padL,
        x2: W - padR,
        y1: ty.toFixed(2),
        y2: ty.toFixed(2)
      }, svg);
      const tl = svgEl('text', {
        class: 'bench-tick',
        x: padL - 6,
        y: ty.toFixed(2),
        dy: '0.32em',
        'text-anchor': 'end'
      }, svg);
      tl.textContent = `${t}%`;
    });

    const hlRect = svgEl('rect', {
      class: 'chart-band-hl',
      x: 0,
      y: 6,
      width: band - 6,
      height: H - 10,
      rx: 8,
      opacity: 0
    }, svg);

    const taskGroups = [];
    const catLabels = [];
    const anims = [];

    visibleTasks.forEach((task, ti) => {
      const gx = padL + ti * band + (band - groupW) / 2;
      const g = svgEl('g', {class: 'chart-group', 'data-task-id': task.id}, svg);
      taskGroups.push({id: task.id, node: g, index: ti});

      models.forEach((m, mi) => {
        const x = gx + mi * (bw + gap);
        const cx = x + bw / 2;
        const psVal = task.ps[mi];
        const srVal = task.sr[mi];
        const mainVal = droidMetric === 'sr' ? srVal : psVal;
        const col = m.ours ? CHART_COLORS.hwm : CHART_COLORS.droidModels[mi];

        const mg = svgEl('g', {
          class: `droid-series${m.ours ? ' ours' : ''}`,
          'data-model-idx': String(mi)
        }, g);

        const barPath = svgEl('path', {d: '', fill: col}, mg);
        if (mainVal === 0) {
          svgEl('rect', {
            x: x.toFixed(2),
            y: bottom - 2,
            width: bw.toFixed(2),
            height: 2,
            fill: col
          }, mg);
        }

        let valNode = null;
        if (showValLabels || m.ours) {
          valNode = svgEl('text', {
            class: `chart-val${m.ours ? ' ours' : ' muted-val'}`,
            x: cx.toFixed(2),
            y: (bottom - 5).toFixed(2),
            'text-anchor': 'middle',
            opacity: 0,
            style: !showValLabels ? 'font-size:9.5px' : `font-size:${bw < 19 ? '9.5px' : '10.5px'}`
          }, mg);
          valNode.textContent = Math.round(mainVal).toString();
        }

        let srMarker = null;
        if (droidMetric === 'both') {
          srMarker = svgEl('g', {class: 'sr-marker-group', opacity: 0}, mg);
          const sy = y(srVal);
          svgEl('line', {
            x1: (x - 1).toFixed(2),
            x2: (x + bw + 1).toFixed(2),
            y1: sy.toFixed(2),
            y2: sy.toFixed(2),
            stroke: '#fff',
            'stroke-width': 2.8
          }, srMarker);
          svgEl('line', {
            x1: (x - 1).toFixed(2),
            x2: (x + bw + 1).toFixed(2),
            y1: sy.toFixed(2),
            y2: sy.toFixed(2),
            stroke: CHART_COLORS.ink,
            'stroke-width': 1.4
          }, srMarker);
        }

        const hit = svgEl('rect', {
          class: 'bench-hit pickable',
          x: (x - gap / 2).toFixed(2),
          y: padT - 14,
          width: (bw + gap).toFixed(2),
          height: (plotH + catH + 8).toFixed(2),
          tabindex: '0',
          role: 'button',
          'aria-label': `${task.name}, ${m.name}: Progress Score ${fmtCompact(psVal)}%, Success Rate ${fmtCompact(srVal)}%`
        }, mg);

        bindTip(hit, () => `
          <div class="tip-head">${escapeHTML(task.name)}</div>
          <div class="tip-sub">${escapeHTML(task.category)}</div>
          <div class="tip-row">${tipSwatch(col)}<span>${escapeHTML(m.name)} · PS</span><b>${fmtCompact(psVal)}%</b></div>
          <div class="tip-row">${tipSwatch(CHART_COLORS.ink)}<span>${escapeHTML(m.name)} · SR</span><b>${fmtCompact(srVal)}%</b></div>
        `);
        hit.addEventListener('click', () => setFocusedTask(task.id));
        hit.addEventListener('keydown', e => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            setFocusedTask(task.id);
          }
        });

        anims.push({barPath, valNode, srMarker, x, bw, targetH: (mainVal / 100) * plotH});
      });

      // Category label (split onto 2 lines when tight)
      const labelCenter = padL + (ti + 0.5) * band;
      const words = task.name.split(' ');
      const lines = (narrow || nT > 4) && words.length > 1
        ? [words.slice(0, Math.ceil(words.length / 2)).join(' '), words.slice(Math.ceil(words.length / 2)).join(' ')]
        : [task.name];
      const catText = svgEl('text', {
        class: `chart-cat-title${narrow || nT > 4 ? ' sm' : ''}`,
        x: labelCenter.toFixed(2),
        y: bottom + 18,
        'text-anchor': 'middle'
      }, g);
      lines.forEach((ln, li) => {
        const tsp = svgEl('tspan', {x: labelCenter.toFixed(2), dy: li ? '1.2em' : '0'}, catText);
        tsp.textContent = ln;
      });
      catText.style.cursor = 'pointer';
      catText.addEventListener('click', () => setFocusedTask(task.id));
      catLabels.push({id: task.id, node: catText});
    });

    host._setFocusedTask = activeId => {
      const valid = activeId && taskGroups.some(t => t.id === activeId);
      taskGroups.forEach(({id, node, index}) => {
        node.setAttribute('opacity', !valid || id === activeId ? '1' : '0.3');
        if (valid && id === activeId) {
          hlRect.setAttribute('x', (padL + index * band + 3).toFixed(2));
          hlRect.setAttribute('width', Math.max(10, band - 6).toFixed(2));
        }
      });
      catLabels.forEach(({id, node}) => node.classList.toggle('on', Boolean(valid && id === activeId)));
      hlRect.setAttribute('opacity', valid ? '1' : '0');
    };
    host._setFocusedTask(focusedTaskId);

    scroller.appendChild(svg);

    return immediate => tweenChart(immediate && !animate ? 0 : 800, p => {
      for (const a of anims) {
        const h = a.targetH * p;
        if (h > 0) a.barPath.setAttribute('d', colPath(a.x, bottom - h, a.bw, h, 3.5));
        if (a.valNode) {
          a.valNode.setAttribute('y', (bottom - h - 5).toFixed(2));
          a.valNode.setAttribute('opacity', p > 0.55 ? ((p - 0.55) / 0.45).toFixed(2) : '0');
        }
        if (a.srMarker) {
          a.srMarker.setAttribute('opacity', p > 0.7 ? ((p - 0.7) / 0.3).toFixed(2) : '0');
        }
      }
    });
  }

  function updateDroidCaption(viewKey) {
    if (!droidCaptionEl) return;
    const captions = {
      overall: 'Unweighted mean across the eight DROID tasks.',
      atomic: 'Four atomic instruction-following tasks (including articulated drawer opening). Click any task thumbnail or bar group to inspect its tabletop setup and per-model breakdown.',
      compositional: 'Three multi-step compositional instruction-following tasks and the Marker-to-Mug manipulation reference. Click any task thumbnail or bar group to inspect detailed scores.',
      all: 'All eight DROID tabletop evaluation tasks side by side. Bars read left to right: π0.5, MolmoAct2, GR00T 1.7, Cosmos3-Edge, and HWM-0.'
    };
    droidCaptionEl.textContent = captions[viewKey] || '';
  }

  function renderActiveDroidView(animate = false) {
    const viewKey = viewKeys[currentViewIdx];
    const visibleTasks = getVisibleTasks(viewKey);
    if (focusedTaskId && !visibleTasks.some(t => t.id === focusedTaskId)) {
      focusedTaskId = null;
    }
    const keyHint = document.getElementById('droid-key-hint');
    if (keyHint) keyHint.hidden = viewKey === 'overall' || droidMetric !== 'both';

    renderDroidFocusStrip(viewKey);
    renderDroidTaskPicker(visibleTasks);
    updateDroidCaption(viewKey);

    return viewKey === 'overall'
      ? renderDroidOverallSvg(droidChartHost, animate)
      : renderDroidTasksSvg(droidChartHost, visibleTasks, animate);
  }

  function showDroidView(index, animate = true) {
    currentViewIdx = index;
    activateCaseTab(droidTabs, droidPanel, index);
    const play = renderActiveDroidView(animate);
    droidChartHost._playChart = play;
    if (playedCharts.has(droidChartHost)) play?.(!animate);
  }

  droidTabList.hidden = false;
  if (droidMetricsEl) droidMetricsEl.hidden = false;
  droidPanel.hidden = false;

  bindCaseTabs(droidTabs, idx => showDroidView(idx, true));
  activateCaseTab(droidTabs, droidPanel, 0);
  registerChartHost(droidChartHost, () => renderActiveDroidView(false));

  droidMetricsEl?.addEventListener('click', event => {
    const btn = event.target.closest('[data-metric]');
    if (!btn || btn.dataset.metric === droidMetric) return;
    droidMetric = btn.dataset.metric;
    droidMetricsEl.querySelectorAll('[data-metric]').forEach(b => {
      const on = b.dataset.metric === droidMetric;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', String(on));
    });
    const play = renderActiveDroidView(true);
    droidChartHost._playChart = play;
    playedCharts.add(droidChartHost);
    play?.(false);
  });
}

// ---------------------------------------------------------------------------
// 4. Scaling with World Experience (#scaling) — Scaling Matrix
// ---------------------------------------------------------------------------
if (content.scaling?.checkpoints?.length) {
  const sc = content.scaling;
  const ckpts = sc.checkpoints;
  let pinnedCkptIdx = null; // null = All, or 0..4
  let hoveredCkptIdx = null; // transient hover index 0..4
  let spotlightPanelB = null; // null | series.id
  let spotlightPanelD = null; // null | series.id
  const matrixPanelControllers = [];

  function effectiveCkptIdx() {
    return hoveredCkptIdx !== null ? hoveredCkptIdx : pinnedCkptIdx;
  }

  function syncActiveCheckpointVisuals() {
    const idx = effectiveCkptIdx();
    matrixPanelControllers.forEach(ctrl => ctrl.setActiveCkpt?.(idx));
  }

  function bindCheckpointPin(hit, idx) {
    const toggle = () => {
      pinnedCkptIdx = pinnedCkptIdx === idx ? null : idx;
      syncActiveCheckpointVisuals();
    };
    hit.addEventListener('click', toggle);
    hit.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        toggle();
      }
    });
  }

  function setHoveredCheckpoint(idx) {
    if (hoveredCkptIdx === idx) return;
    hoveredCkptIdx = idx;
    syncActiveCheckpointVisuals();
  }

  // Shared log-x mapping across [1750, 115000] hours
  const LOG_MIN = Math.log10(1750);
  const LOG_MAX = Math.log10(115000);
  function logX(hours, padL, plotW) {
    return padL + ((Math.log10(hours) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * plotW;
  }

  function plotSize(host) {
    const W = Math.max(250, Math.round(host.clientWidth || 400));
    const padL = 58, padR = 16, padT = 22, plotH = 142;
    const bottom = padT + plotH;
    return {W, padL, padR, padT, plotH, bottom, H: bottom + 40, plotW: W - padL - padR};
  }

  function prepareStrokeDraw(pathEl) {
    let len = 420;
    try {
      const measured = pathEl.getTotalLength();
      if (Number.isFinite(measured) && measured > 0) len = measured;
    } catch (_) {
      len = 420;
    }
    pathEl.style.strokeDasharray = `${len.toFixed(1)}`;
    pathEl.style.strokeDashoffset = `${len.toFixed(1)}`;
    return len;
  }

  // Both open-loop panels share exposure coordinates; Figure 7 uses different MSE axes.
  function mountOpenLoopPanel(article, cfg) {
    const isMean = Boolean(cfg.meanMse);
    const pts = sc.egoAction.points.map((point, i) =>
      isMean ? {...point, mse: cfg.meanMse[i]} : point);
    const metric = isMean ? 'Mean normalized action MSE' : 'Normalized action MSE';
    article.replaceChildren(article.querySelector('h4'), article.querySelector('.scaling-panel-legend'));

    const chartHost = document.createElement('div');
    chartHost.className = 'scaling-chart-slot';
    article.appendChild(chartHost);

    const ctrl = {setActiveCkpt: null};
    matrixPanelControllers.push(ctrl);

    registerChartHost(chartHost, () => {
      chartHost.innerHTML = '';
      const {W, padL, padR, padT, plotH, bottom, H, plotW} = plotSize(chartHost);

      const scaleY = cfg.yScale === 'log' ? Math.log : value => value;
      const [yMin, yMax] = cfg.range.map(scaleY);
      const yOf = mse => bottom - (scaleY(mse) - yMin) / (yMax - yMin) * plotH;

      const svg = svgEl('svg', {
        class: 'scaling-plot',
        viewBox: `0 0 ${W} ${H}`,
        role: 'img',
        'aria-label': cfg.title + ': ' + metric
      });
      svgEl('title', {}, svg).textContent = cfg.title;
      svgEl('desc', {}, svg).textContent = pts.map(pt => pt.checkpoint + ': ' + pt.mse.toFixed(4)).join('; ');
      const formula = svgEl('text', {x: W - padR, y: 12, 'text-anchor': 'end', class: 'scale-fit'}, svg);
      formula.textContent = 'MSE(h) = ' + cfg.fit.a + ' × h';
      svgEl('tspan', {'baseline-shift': 'super', 'font-size': '75%'}, formula).textContent = String(cfg.fit.b).replace('-', '−');

      const axisLabel = svgEl('text', {
        class: 'scale-axis-title scale-y-title',
        transform: `translate(12 ${padT + plotH / 2}) rotate(-90)`,
        'text-anchor': 'middle'
      }, svg);
      axisLabel.textContent = cfg.metric;

      cfg.ticks.forEach(tick => {
        const ty = yOf(tick);
        svgEl('line', {x1: padL, x2: W - padR, y1: ty.toFixed(2), y2: ty.toFixed(2), class: 'scale-gridline'}, svg);
        const t = svgEl('text', {x: padL - 7, y: (ty + 3.5).toFixed(2), class: 'scale-tick', 'text-anchor': 'end'}, svg);
        t.textContent = tick.toFixed(isMean ? 2 : 3);
      });

      const tickNodes = [];
      sc.targetHours.forEach((th, i) => {
        const tx = logX(th, padL, plotW);
        svgEl('line', {x1: tx.toFixed(2), x2: tx.toFixed(2), y1: bottom, y2: bottom + 4, class: 'scale-axis'}, svg);
        const tk = svgEl('text', {x: tx.toFixed(2), y: bottom + 17, class: 'scale-tick', 'text-anchor': 'middle'}, svg);
        tk.textContent = ckpts[i];
        tickNodes.push(tk);
      });

      svgEl('path', {d: `M${padL} ${padT} V${bottom} H${W - padR}`, class: 'scale-axis', fill: 'none'}, svg);
      const xTitle = svgEl('text', {x: (padL + plotW / 2).toFixed(2), y: H - 5, class: 'scale-axis-title', 'text-anchor': 'middle'}, svg);
      xTitle.textContent = cfg.xLabel;
      // The reference labels the mean, but not the individual robot values.
      // Keep the original three traces as artwork registered to these log axes.
      if (cfg.referenceTraces) svgEl('image', {
        href: cfg.referenceTraces, x: padL, y: padT, width: plotW, height: plotH,
        preserveAspectRatio: 'none', 'aria-hidden': 'true', 'pointer-events': 'none'
      }, svg);

      const crosshair = svgEl('line', {x1: padL, x2: padL, y1: padT, y2: bottom, class: 'scale-crosshair'}, svg);

      // The fit is straight only on log-log axes. Sample at equal log-hour intervals.
      const fitFn = h => cfg.fit.a * Math.pow(h, cfg.fit.b);
      const firstHour = pts[0].hours, lastHour = pts[pts.length - 1].hours;
      const segments = cfg.yScale === 'log' ? 1 : 32;
      const fitPath = Array.from({length: segments + 1}, (_, i) => {
        const h = firstHour * (lastHour / firstHour) ** (i / segments);
        return (i ? 'L' : 'M') + logX(h, padL, plotW).toFixed(2) + ' ' + yOf(fitFn(h)).toFixed(2);
      }).join('');
      const fitLine = svgEl('path', {
        d: fitPath,
        fill: 'none',
        stroke: CHART_COLORS.hwm,
        'stroke-width': '2.2'
      }, svg);

      const pointRecords = [];
      pts.forEach((pt, i) => {
        const cx = logX(pt.hours, padL, plotW);
        const cy = yOf(pt.mse);
        const halo = svgEl('circle', {cx: cx.toFixed(2), cy: cy.toFixed(2), r: 10, fill: CHART_COLORS.hwm, class: 'scale-halo'}, svg);
        const dot = svgEl('circle', {
          cx: cx.toFixed(2),
          cy: cy.toFixed(2),
          r: 4.2,
          fill: CHART_COLORS.hwm,
          stroke: '#fff',
          'stroke-width': '1.3',
          opacity: 0
        }, svg);

        const valNode = svgEl('text', {
          x: Math.max(padL + 16, Math.min(W - padR - 12, cx)).toFixed(2),
          y: (cy + (i % 2 && (isMean || W < 340) ? 15 : -9)).toFixed(2),
          fill: CHART_COLORS.hwmDeep,
          class: 'scale-value',
          'text-anchor': 'middle',
          opacity: 0
        }, svg);
        valNode.textContent = pt.mse.toFixed(4);

        pointRecords.push({cx, cy, halo, dot, valNode});
      });

      // Column hit zones across checkpoints
      const centers = pts.map(pt => logX(pt.hours, padL, plotW));
      pts.forEach((pt, i) => {
        const left = i === 0 ? padL : (centers[i - 1] + centers[i]) / 2;
        const right = i === pts.length - 1 ? W - padR : (centers[i] + centers[i + 1]) / 2;
        const fitted = fitFn(pt.hours);
        const hit = svgEl('rect', {
          class: 'bench-hit pickable',
          x: left.toFixed(2),
          y: padT - 6,
          width: Math.max(14, right - left).toFixed(2),
          height: (bottom - padT + 26).toFixed(2),
          tabindex: '0',
          role: 'button',
          'aria-label': `Checkpoint ${pt.checkpoint}: ${metric} ${pt.mse.toFixed(isMean ? 4 : 5)}`
        }, svg);

        bindTip(hit, () => `
          <div class="tip-head">Checkpoint ${escapeHTML(pt.checkpoint)} · ${escapeHTML(cfg.title)}</div>
          <div class="tip-row">${tipSwatch(CHART_COLORS.hwm)}<span>${isMean ? 'Mean MSE' : 'Measured MSE'}</span><b>${pt.mse.toFixed(isMean ? 4 : 5)}</b></div>
          <div class="tip-row">${tipSwatch(CHART_COLORS.hwmMid)}<span>Power-law fit</span><b>${fitted.toFixed(5)}</b></div>
        `);
        hit.addEventListener('pointerenter', () => setHoveredCheckpoint(i));
        hit.addEventListener('pointerleave', () => setHoveredCheckpoint(null));
        hit.addEventListener('focus', () => setHoveredCheckpoint(i));
        hit.addEventListener('blur', () => setHoveredCheckpoint(null));
        bindCheckpointPin(hit, i);
      });

      chartHost.appendChild(svg);
      const fitLen = prepareStrokeDraw(fitLine);

      ctrl.setActiveCkpt = idx => {
        tickNodes.forEach((t, ti) => t.classList.toggle('active', ti === idx));
        if (idx === null) {
          crosshair.classList.remove('on');
          pointRecords.forEach(r => {
            r.halo.classList.remove('on');
            r.dot.setAttribute('r', '4.2');
            r.valNode.setAttribute('opacity', '1');
          });
        } else {
          const rec = pointRecords[idx];
          crosshair.setAttribute('x1', rec.cx.toFixed(2));
          crosshair.setAttribute('x2', rec.cx.toFixed(2));
          crosshair.classList.add('on');
          pointRecords.forEach((r, ri) => {
            r.halo.classList.toggle('on', ri === idx);
            r.dot.setAttribute('r', ri === idx ? '5.6' : '3.8');
            r.valNode.setAttribute('opacity', ri === idx ? '1' : '0.32');
          });
        }
      };

      return immediate => tweenChart(immediate ? 0 : 780, p => {
        fitLine.style.strokeDashoffset = `${(fitLen * (1 - p)).toFixed(1)}`;
        pointRecords.forEach((r, ri) => {
          const reveal = Math.max(0, Math.min(1, (p - ri * 0.1) / 0.45));
          r.dot.setAttribute('opacity', reveal.toFixed(2));
          if (effectiveCkptIdx() === null) {
            r.valNode.setAttribute('opacity', (p > 0.6 ? (p - 0.6) / 0.4 : 0).toFixed(2));
          }
        });
        if (p >= 1) ctrl.setActiveCkpt(effectiveCkptIdx());
      });
    });
  }

  // Build Panel (b) or (d): Two-series closed-loop scaling panel
  function mountClosedLoopPanel(article, cfg, getSpotlight, setSpotlight) {
    const heading = article.querySelector('h4');
    article.innerHTML = '';
    if (heading) article.appendChild(heading);

    const legend = document.createElement('div');
    legend.className = 'scaling-panel-legend';
    legend.setAttribute('role', 'group');
    legend.setAttribute('aria-label', `Highlight ${cfg.title} series`);
    legend.innerHTML = cfg.series.map(s => {
      const markerClass = s.marker === 'circle' ? 'circle' : '';
      return `<button type="button" class="legend-btn" data-scale-series="${escapeHTML(s.id)}" aria-pressed="false">
        <i class="scale-swatch-marker ${markerClass}" style="background:${s.color}"></i>
        <span>${escapeHTML(s.name)}</span>
      </button>`;
    }).join('');
    article.appendChild(legend);

    const chartHost = document.createElement('div');
    chartHost.className = 'scaling-chart-slot';
    article.appendChild(chartHost);

    const ctrl = {setActiveCkpt: null, setSeriesSpotlight: null};
    matrixPanelControllers.push(ctrl);

    legend.addEventListener('click', event => {
      const btn = event.target.closest('[data-scale-series]');
      if (!btn) return;
      const id = btn.dataset.scaleSeries;
      const next = getSpotlight() === id ? null : id;
      setSpotlight(next);
      legend.querySelectorAll('[data-scale-series]').forEach(b => {
        const on = b.dataset.scaleSeries === next;
        b.classList.toggle('active', on);
        b.setAttribute('aria-pressed', String(on));
      });
      ctrl.setSeriesSpotlight?.(next);
    });
    legend.addEventListener('pointerover', event => {
      const btn = event.target.closest('[data-scale-series]');
      if (btn && getSpotlight() === null) ctrl.setSeriesSpotlight?.(btn.dataset.scaleSeries);
    });
    legend.addEventListener('pointerleave', () => {
      if (getSpotlight() === null) ctrl.setSeriesSpotlight?.(null);
    });

    registerChartHost(chartHost, () => {
      chartHost.innerHTML = '';
      const {W, padL, padR, padT, plotH, bottom, H, plotW} = plotSize(chartHost);

      const [low, high] = cfg.range;
      const yOf = val => bottom - ((val - low) / (high - low)) * plotH;

      const svg = svgEl('svg', {
        class: 'scaling-plot',
        viewBox: `0 0 ${W} ${H}`,
        role: 'img',
        'aria-label': `${cfg.title} across Stage 3 checkpoints`
      });
      svgEl('title', {}, svg).textContent = cfg.title;
      svgEl('desc', {}, svg).textContent = cfg.series.map(s => `${s.name}: ${s.values.join(', ')}% across ${ckpts.join(', ')}`).join('. ');

      const axisLabel = svgEl('text', {
        class: 'scale-axis-title scale-y-title',
        transform: `translate(12 ${padT + plotH / 2}) rotate(-90)`,
        'text-anchor': 'middle'
      }, svg);
      axisLabel.textContent = cfg.metric;

      cfg.ticks.forEach(tick => {
        const ty = yOf(tick);
        svgEl('line', {x1: padL, x2: W - padR, y1: ty.toFixed(2), y2: ty.toFixed(2), class: 'scale-gridline'}, svg);
        const t = svgEl('text', {x: padL - 7, y: (ty + 3.5).toFixed(2), class: 'scale-tick', 'text-anchor': 'end'}, svg);
        t.textContent = `${tick}%`;
      });

      const xs = sc.targetHours.map(th => logX(th, padL, plotW));
      const tickNodes = [];
      xs.forEach((tx, i) => {
        svgEl('line', {x1: tx.toFixed(2), x2: tx.toFixed(2), y1: bottom, y2: bottom + 4, class: 'scale-axis'}, svg);
        const tk = svgEl('text', {x: tx.toFixed(2), y: bottom + 17, class: 'scale-tick', 'text-anchor': 'middle'}, svg);
        tk.textContent = ckpts[i];
        tickNodes.push(tk);
      });

      svgEl('path', {d: `M${padL} ${padT} V${bottom} H${W - padR}`, class: 'scale-axis', fill: 'none'}, svg);
      const xTitle = svgEl('text', {x: (padL + plotW / 2).toFixed(2), y: H - 5, class: 'scale-axis-title', 'text-anchor': 'middle'}, svg);
      xTitle.textContent = cfg.xLabel;

      const crosshair = svgEl('line', {x1: xs[0], x2: xs[0], y1: padT, y2: bottom, class: 'scale-crosshair'}, svg);

      const seriesRecords = cfg.series.map((s, si) => {
        const g = svgEl('g', {class: 'scale-series-group', 'data-series-id': s.id}, svg);
        const dPath = s.values.map((v, i) => `${i ? 'L' : 'M'}${xs[i].toFixed(2)} ${yOf(v).toFixed(2)}`).join(' ');
        const line = svgEl('path', {
          d: dPath,
          fill: 'none',
          stroke: s.color,
          'stroke-width': '2.3',
          'stroke-linejoin': 'round'
        }, g);

        const pts = s.values.map((v, i) => {
          const cx = xs[i];
          const cy = yOf(v);
          const partial = Boolean(s.partialIndices?.includes(i));
          const halo = svgEl('circle', {cx: cx.toFixed(2), cy: cy.toFixed(2), r: 10, fill: s.color, class: 'scale-halo'}, g);
          let mark;
          if (s.marker === 'square') {
            mark = svgEl('rect', {
              x: (cx - 3.8).toFixed(2),
              y: (cy - 3.8).toFixed(2),
              width: '7.6',
              height: '7.6',
              rx: '1.2',
              fill: s.color,
              stroke: '#fff',
              'stroke-width': '1',
              opacity: 0
            }, g);
          } else {
            mark = svgEl('circle', {
              cx: cx.toFixed(2),
              cy: cy.toFixed(2),
              r: '4.1',
              fill: partial ? '#F8F9FC' : s.color,
              stroke: s.color,
              'stroke-width': '1.9',
              opacity: 0
            }, g);
          }

          // Place upper series labels above and lower series labels below to prevent overlap
          const labelOffsetY = si === 0 ? -9.5 : 15.5;
          const valNode = svgEl('text', {
            x: cx.toFixed(2),
            y: (cy + labelOffsetY).toFixed(2),
            fill: s.color,
            class: 'scale-value',
            'text-anchor': 'middle',
            opacity: 0
          }, g);
          valNode.textContent = v.toFixed(2);
          return {cx, cy, halo, mark, valNode, partial};
        });

        const len = prepareStrokeDraw(line);
        return {series: s, g, line, len, pts};
      });

      // Column hover/click hit zones covering both series at each checkpoint
      xs.forEach((cx, i) => {
        const left = i === 0 ? padL : (xs[i - 1] + xs[i]) / 2;
        const right = i === xs.length - 1 ? W - padR : (xs[i] + xs[i + 1]) / 2;
        const hit = svgEl('rect', {
          class: 'bench-hit pickable',
          x: left.toFixed(2),
          y: padT - 8,
          width: Math.max(14, right - left).toFixed(2),
          height: (bottom - padT + 28).toFixed(2),
          tabindex: '0',
          role: 'button',
          'aria-label': `Checkpoint ${ckpts[i]}: ` +
            cfg.series.map(s => `${s.name} ${s.values[i].toFixed(2)}%`).join(', ')
        }, svg);

        bindTip(hit, () => {
          const rows = cfg.series.map(s => {
            const v = s.values[i];
            return `<div class="tip-row">${tipSwatch(s.color)}<span>${escapeHTML(s.name)}</span><b>${v.toFixed(2)}%</b></div>` +
              (s.ps ? `<div class="tip-sub" style="margin-top:2px;padding-top:2px;border-top:0">${escapeHTML(s.name)} Progress Score: <b>${s.ps[i].toFixed(2)}%</b></div>` : '');
          }).join('');
          return `<div class="tip-head">Checkpoint ${escapeHTML(ckpts[i])} · ${escapeHTML(cfg.title)}</div>
            ${rows}`;
        });
        hit.addEventListener('pointerenter', () => setHoveredCheckpoint(i));
        hit.addEventListener('pointerleave', () => setHoveredCheckpoint(null));
        hit.addEventListener('focus', () => setHoveredCheckpoint(i));
        hit.addEventListener('blur', () => setHoveredCheckpoint(null));
        bindCheckpointPin(hit, i);
      });

      chartHost.appendChild(svg);

      ctrl.setSeriesSpotlight = spotId => {
        seriesRecords.forEach(sr => {
          sr.g.classList.toggle('dim', Boolean(spotId && sr.series.id !== spotId));
        });
      };
      ctrl.setSeriesSpotlight(getSpotlight());

      ctrl.setActiveCkpt = idx => {
        tickNodes.forEach((t, ti) => t.classList.toggle('active', ti === idx));
        if (idx === null) {
          crosshair.classList.remove('on');
          seriesRecords.forEach(sr => {
            sr.pts.forEach(pt => {
              pt.halo.classList.remove('on');
              pt.valNode.classList.remove('dim');
            });
          });
        } else {
          crosshair.setAttribute('x1', xs[idx].toFixed(2));
          crosshair.setAttribute('x2', xs[idx].toFixed(2));
          crosshair.classList.add('on');
          seriesRecords.forEach(sr => {
            sr.pts.forEach((pt, pi) => {
              pt.halo.classList.toggle('on', pi === idx);
              pt.valNode.classList.toggle('dim', pi !== idx);
            });
          });
        }
      };

      return immediate => tweenChart(immediate ? 0 : 820, p => {
        seriesRecords.forEach(sr => {
          sr.line.style.strokeDashoffset = `${(sr.len * (1 - p)).toFixed(1)}`;
          sr.pts.forEach((pt, pi) => {
            const reveal = Math.max(0, Math.min(1, (p - pi * 0.09) / 0.42));
            pt.mark.setAttribute('opacity', reveal.toFixed(2));
            pt.valNode.setAttribute('opacity', (p > 0.58 ? (p - 0.58) / 0.42 : 0).toFixed(2));
          });
        });
        if (p >= 1) ctrl.setActiveCkpt(effectiveCkptIdx());
      });
    });
  }

  // Mount interactive panels inside #scaling-matrix-figure
  const panelA = document.querySelector('.a-cell .scaling-panel');
  const panelB = document.querySelector('.b-cell .scaling-panel');
  const panelC = document.querySelector('.c-cell .scaling-panel');
  const panelD = document.querySelector('.d-cell .scaling-panel');
  whenMediaNear(document.getElementById('scaling-matrix-figure'), () => {
    if (panelA) mountOpenLoopPanel(panelA, sc.egoAction);
    if (panelB) mountClosedLoopPanel(panelB, sc.inDomainClosed, () => spotlightPanelB, v => { spotlightPanelB = v; });
    if (panelC) mountOpenLoopPanel(panelC, sc.outDomainOpen);
    if (panelD) mountClosedLoopPanel(panelD, sc.outDomainClosed, () => spotlightPanelD, v => { spotlightPanelD = v; });
  });


}

// The decorative opener plays once. The full overview below is controlled by the reader.
const openingVideo = document.querySelector('.hero-backdrop');
const motionButton = document.querySelector('.hero-motion');
openingVideo.poster = content.opening.poster;
if (openingVideo.canPlayType('video/mp4')) {
  const stage = openingVideo.closest('.hero-stage');
  let visible = false;
  const autoMotionAllowed = () => !prefersReducedMotion.matches && !navigator.connection?.saveData;
  let autoMotion = autoMotionAllowed();
  let wantsMotion = autoMotion;
  let failed = false;

  function updateLabel() {
    const label = openingVideo.ended ? 'Replay' : openingVideo.paused ? 'Play' : 'Pause';
    motionButton.firstElementChild.textContent = openingVideo.ended ? '↻' : openingVideo.paused ? '▷' : 'Ⅱ';
    motionButton.lastElementChild.textContent = label;
    motionButton.setAttribute('aria-label', label + ' opening video');
  }

  function updateMotion() {
    if (!visible || document.hidden || !wantsMotion || failed || openingVideo.ended) {
      if (!openingVideo.paused) openingVideo.pause();
      return;
    }
    if ([...document.querySelectorAll('video')].some(v => v !== openingVideo && !v.paused)) return;
    if (!openingVideo.hasAttribute('src')) {
      openingVideo.src = compactScreen.matches || navigator.connection?.saveData
        ? content.opening.mobileVideo : content.opening.video;
    }
    openingVideo.play().catch(updateLabel);
  }

  motionButton.hidden = false;
  for (const event of ['play', 'pause', 'ended']) openingVideo.addEventListener(event, updateLabel);
  openingVideo.addEventListener('error', () => {
    failed = true;
    motionButton.hidden = true;
    openingVideo.removeAttribute('src');
    openingVideo.load();
  }, {once: true});
  motionButton.addEventListener('click', () => {
    wantsMotion = openingVideo.paused || openingVideo.ended;
    if (openingVideo.ended) openingVideo.currentTime = 0;
    if (wantsMotion) document.querySelectorAll('video').forEach(v => { if (v !== openingVideo && !v.paused) v.pause(); });
    updateMotion();
  });
  document.addEventListener('visibilitychange', updateMotion);
  function syncMotionPreference() {
    const allowed = autoMotionAllowed();
    if (allowed === autoMotion) return; // A bandwidth change must not undo a manual pause.
    wantsMotion = autoMotion = allowed;
    updateMotion();
  }
  prefersReducedMotion.addEventListener('change', syncMotionPreference);
  navigator.connection?.addEventListener('change', syncMotionPreference);
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      updateMotion();
    }).observe(stage);
  } else {
    visible = true;
    wantsMotion = false;
  }
}

// Only warm the chosen encode as the reader approaches; playback requires a user action.
const overviewVideo = document.getElementById('overview-video');
if (overviewVideo) viewportPlayback.register(overviewVideo, [overviewVideo], null, () => overviewVideo.pause());
whenMediaNear(overviewVideo, () => {
  const {video, label, sources} = content.release;
  // Respect an explicit data-saving preference, not the browser's estimated bandwidth.
  const quality = navigator.connection?.saveData ? '480p' : content.videoQuality.default;
  const src = sources?.[quality] || video;
  if (overviewVideo.paused && !overviewVideo.currentTime && overviewVideo.getAttribute('src') !== src) {
    overviewVideo.src = src;
  }
  overviewVideo.preload = 'metadata';
  overviewVideo.setAttribute('aria-label', label);
  if (window.Plyr) enhanceVideoPlayer(overviewVideo, {
    qualities: Object.entries(sources || {}).map(([quality, url]) => [parseInt(quality, 10), url]),
    playOverlay: true,
    fullscreenQuality: 1080
  });
});

for (const [id, {video, poster, label, sources}] of Object.entries(content.featureFilms)) {
  const player = document.getElementById(id);
  if (mountMedia(video, player, label, poster, 'deferred', sources)) {
    player.closest('figure').hidden = false;
  }
}

const experienceTabList = document.querySelector('.experience-tabs');
if (experienceTabList) {
  const tabs = [...experienceTabList.querySelectorAll('[role="tab"]')];
  const views = tabs.map(tab => document.getElementById(tab.getAttribute('aria-controls')));
  const linkedView = () => views.findIndex(view => '#' + view.id === location.hash);
  const select = index => {
    views.forEach((view, i) => {
      if (i !== index && !view.hidden) view.querySelector('video')?.pause();
      view.hidden = i !== index;
      tabs[i].setAttribute('aria-selected', String(i === index));
      tabs[i].tabIndex = i === index ? 0 : -1;
    });
  };
  views.forEach((view, i) => {
    view.setAttribute('role', 'tabpanel');
    view.setAttribute('aria-labelledby', tabs[i].id);
    view.tabIndex = 0;
  });
  select(Math.max(0, linkedView()));
  experienceTabList.hidden = false;
  bindCaseTabs(tabs, index => {
    select(index);
    history.replaceState(null, '', '#' + views[index].id);
  });
  window.addEventListener('hashchange', () => {
    const index = linkedView();
    if (index >= 0) {
      select(index);
      experienceTabList.scrollIntoView({block: 'start'});
    } else if (location.hash === '#world') select(0);
  });
}

document.querySelectorAll('video.registered-media:not(.compare-video)').forEach(video => {
  if (window.Plyr) enhanceVideoPlayer(video);
  if (video.dataset.cover) whenMediaNear(video, () => {
    if (video.plyr) video.plyr.poster = video.dataset.cover;
    else video.poster = video.dataset.cover;
  });
});

const demoPlayers = new Map();
document.querySelectorAll('.research-sections video.registered-media:not(.compare-video):not([data-arch-video])').forEach(video => {
  const element = video.closest('.demos') || video.closest('.plyr') || video;
  if (!demoPlayers.has(element)) demoPlayers.set(element, []);
  demoPlayers.get(element).push(video);
});
for (const [element, videos] of demoPlayers) {
  // On mobile a gallery stacks vertically: only play its visible cards.
  const playVisible = () => Promise.all(videos.map(video => {
    const rect = video.getBoundingClientRect();
    const topInset = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0;
    const visible = rect.height > 0 && Math.min(rect.bottom, innerHeight) - Math.max(rect.top, topInset) >= rect.height / 2;
    if (!visible) video.pause();
    else if (video.paused && !video.ended && !viewportPlayback.isManual(video)) return video.play();
  }));
  viewportPlayback.register(element, videos, playVisible,
    () => videos.forEach(video => video.pause()), [], playVisible);
}

// Coordinate playback so multiple foreground videos do not compete simultaneously.
document.addEventListener('play', event => {
  const activeVideo = event.target;
  if (!(activeVideo instanceof HTMLVideoElement) || activeVideo === openingVideo || activeVideo.hasAttribute('data-arch-video') || activeVideo.paused) return;
  const syncGroup = activeVideo.closest('[data-sync-group]');
  if (activeComparison && activeComparison.container !== syncGroup) activeComparison.pause();
  document.querySelectorAll('video').forEach(other => {
    if (other === activeVideo || other.paused || other.hasAttribute('data-arch-video')) return;
    if (syncGroup?.contains(other)) return;
    if (viewportPlayback.sharesGroup(activeVideo, other)) return;
    other.pause();
  });
}, true);

const reportLink = document.getElementById('project-report');
if (reportLink && content.reportUrl) {
  reportLink.href = content.reportUrl;
  reportLink.hidden = false;
}

const bibtexCode = document.getElementById('bibtex-code');
const copyBibtexButton = document.getElementById('copy-bibtex');
if (bibtexCode && content.citation) {
  bibtexCode.textContent = content.citation;
}
if (copyBibtexButton && bibtexCode) {
  let copyTimer = 0;
  copyBibtexButton.addEventListener('click', async () => {
    const text = bibtexCode.textContent.trim();
    let copied = false;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try {
        await navigator.clipboard.writeText(text);
        copied = true;
      } catch (_) {
        copied = false;
      }
    }
    if (!copied) {
      const helper = document.createElement('textarea');
      helper.value = text;
      helper.setAttribute('readonly', '');
      helper.style.position = 'fixed';
      helper.style.opacity = '0';
      document.body.appendChild(helper);
      helper.select();
      try {
        copied = document.execCommand('copy');
      } catch (_) {
        copied = false;
      }
      helper.remove();
    }
    if (!copied) return;
    clearTimeout(copyTimer);
    copyBibtexButton.textContent = '✓ Copied';
    copyBibtexButton.classList.add('copied');
    copyTimer = window.setTimeout(() => {
      copyBibtexButton.textContent = 'Copy BibTeX';
      copyBibtexButton.classList.remove('copied');
    }, 1800);
  });
}

const sectionIndex = document.querySelector('.section-index');
const indexLinks = [...sectionIndex.querySelectorAll('a')].filter(link => !link.hidden);
const indexTargets = indexLinks.map(link => document.querySelector(link.hash));
// CSS owns the responsive breakpoint; JS only reads the resulting layout mode.
const compactIndex = {matches: false};
const indexLabel = sectionIndex.querySelector('.current-section');
const masthead = document.querySelector('.nav');
const heroStage = document.querySelector('.hero-stage');
let activeIndex = -1;
let scrollFrame = 0;

function updateSectionIndex() {
  scrollFrame = 0;
  // Follow the actual cover boundary, independent of title wrapping or screen size.
  // A dark glass surface keeps the navigation legible as the hero copy passes beneath it.
  masthead.classList.toggle('over-hero', heroStage.getBoundingClientRect().bottom > masthead.offsetHeight);
  masthead.classList.toggle('is-scrolled', window.scrollY > masthead.offsetHeight / 2);
  const offset = compactIndex.matches ? 130 : 90;
  let current = -1;
  indexTargets.forEach((target, index) => {
    if (target && !target.hidden && target.getBoundingClientRect().top <= offset) current = index;
  });
  if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2 && indexLinks.length > 0) {
    current = indexLinks.length - 1;
  }
  if (current === activeIndex) return;
  if (activeIndex >= 0) indexLinks[activeIndex].removeAttribute('aria-current');
  activeIndex = current;
  if (current >= 0) indexLinks[current].setAttribute('aria-current', 'location');
  indexLabel.textContent = current >= 0 ? indexLinks[current].textContent : '';
}

function resizeSectionIndex() {
  const compact = getComputedStyle(document.documentElement).getPropertyValue('--compact-contents').trim() === '1';
  if (compact !== compactIndex.matches) {
    compactIndex.matches = compact;
    sectionIndex.open = !compact;
  }
  updateSectionIndex();
}
sectionIndex.querySelector('nav').addEventListener('click', event => {
  if (compactIndex.matches && event.target.closest('a')) sectionIndex.open = false;
});
document.querySelector('.contents-shortcut').addEventListener('click', () => {
  sectionIndex.open = true;
  sectionIndex.querySelector('summary').focus({preventScroll: true});
});
window.addEventListener('scroll', () => {
  if (!scrollFrame) scrollFrame = requestAnimationFrame(updateSectionIndex);
}, {passive: true});
window.addEventListener('load', updateSectionIndex);
window.addEventListener('resize', resizeSectionIndex);
resizeSectionIndex();
