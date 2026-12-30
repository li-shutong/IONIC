const video = document.querySelector('#video video');
const cover = document.querySelector('.start');
const chapters = document.querySelector('.chapters');
const copy = document.querySelector('.copy');
const zh = document.documentElement.lang === 'zh-Hans';
const alternate = document.querySelector('header p a[lang]');
const panels = Array.from(document.querySelectorAll('details.expand'));
const switchKey = 'ionic:language:' + new URL('.', location.href).pathname;

// Transfer state once, within this tab. Fresh visits and shared URLs start clean.
function readSwitch() {
  try {
    const state = JSON.parse(sessionStorage.getItem(switchKey));
    sessionStorage.removeItem(switchKey);
    if (state?.lang === document.documentElement.lang && Date.now() - state.at < 30000) return state;
  } catch { /* The language link also works when storage is disabled. */ }
}
const resume = readSwitch();
for (const panel of panels) {
  if (resume?.open.includes(panel.id)) panel.open = true;
}

function seekTo(media, seconds) {
  if (!media.readyState && media.networkState !== HTMLMediaElement.NETWORK_LOADING) media.load();
  media.currentTime = seconds;
}

// The native player and the full command block also work without JavaScript.
cover.hidden = chapters.hidden = copy.hidden = false;
video.controls = false;

function showControls() {
  cover.hidden = true;
  video.controls = true;
}

video.addEventListener('play', showControls);
video.addEventListener('error', showControls);
document.querySelectorAll('[data-start]').forEach(link => {
  link.addEventListener('click', event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    chapters.open = false;
    showControls();
    const start = Number(link.dataset.start);
    video.onloadedmetadata = null;
    if (video.readyState) video.currentTime = start;
    else if (start) {
      video.onloadedmetadata = () => {
        video.currentTime = start;
        video.onloadedmetadata = null;
      };
    }
    video.focus({preventScroll: true});
    video.scrollIntoView({block: 'nearest'});
    video.play().catch(() => video.focus({preventScroll: true}));
  });
});

document.addEventListener('click', event => {
  if (!chapters.contains(event.target)) chapters.open = false;
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && chapters.open) {
    chapters.open = false;
    chapters.querySelector('summary').focus();
  }
});
chapters.addEventListener('focusout', event => {
  if (event.relatedTarget && !chapters.contains(event.relatedTarget)) chapters.open = false;
});

const label = copy.querySelector('span');
const initialLabel = label.textContent;
let resetLabel;
copy.addEventListener('click', async () => {
  const code = document.querySelector('.commands code');
  try {
    await navigator.clipboard.writeText(code.textContent);
    label.textContent = zh ? '已复制' : 'Copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    label.textContent = zh ? '已选中，请复制' : 'Selected, copy manually';
  }
  clearTimeout(resetLabel);
  resetLabel = setTimeout(() => { label.textContent = initialLabel; }, 2800);
});

// Result clips remain a native, swipeable video strip without JavaScript.
function prepareResults(gallery) {
  const find = selector => gallery.querySelector(selector);
  const reel = find('.result-reel');
  const clips = Array.from(reel.querySelectorAll('video'));
  const choices = Array.from(gallery.querySelectorAll('.result-choices a'));
  const captions = gallery.querySelectorAll('figcaption span');
  const toggle = find('.result-play');
  const seek = find('.result-seek');
  const picker = find('.result-switch');
  const full = find('.result-full');
  const format = seconds => Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0');
  const fromHash = () => clips.findIndex(clip => '#' + clip.id === location.hash);
  const savedTimes = resume?.times || {};
  let index = fromHash();
  if (index < 0) index = Math.max(0, clips.findIndex(clip => clip.id === resume?.selected));
  let current = clips[index];
  let visible = false;
  let wantsPlay = resume?.wantsPlay ?? (!matchMedia('(prefers-reduced-motion: reduce)').matches && !navigator.connection?.saveData);

  alternate.addEventListener('click', event => {
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    alternate.hash = video.paused ? location.hash : '#video';
    const times = Object.fromEntries(clips.map(clip => [clip.id, savedTimes[clip.id] ?? clip.currentTime]));
    try {
      sessionStorage.setItem(switchKey, JSON.stringify({
        at: Date.now(), lang: alternate.lang,
        open: panels.filter(panel => panel.open).map(panel => panel.id),
        intro: cover.hidden ? {time: video.currentTime, playing: !video.paused, rate: video.playbackRate} : null,
        selected: current.id, times, wantsPlay
      }));
    } catch { /* Keep the native link and its anchor. */ }
  });

  function update() {
    toggle.classList.toggle('playing', !current.paused);
    toggle.setAttribute('aria-label', current.paused ? (zh ? '播放' : 'Play') : (zh ? '暂停' : 'Pause'));
    showTime(current.currentTime);
  }

  function showTime(seconds) {
    seek.value = seconds;
    seek.style.setProperty('--progress', (seconds / seek.max * 100) + '%');
    find('.elapsed').textContent = format(seconds);
    seek.setAttribute('aria-valuetext', format(seconds) + ' / ' + format(seek.max));
  }

  function syncPlayback() {
    if (visible && wantsPlay && !document.hidden) {
      current.play().catch(update);
    } else {
      current.pause();
    }
  }

  function change(i, writeHash = true) {
    index = (i + clips.length) % clips.length;
    current = clips[index];
    // Defer loading the other clips until they are selected.
    if (savedTimes[current.id]) seekTo(current, savedTimes[current.id]);
    delete savedTimes[current.id];
    reel.style.setProperty('--offset', (-100 * index) + '%');
    clips.forEach((clip, j) => {
      const selected = j === index;
      if (!selected) clip.pause();
      clip.inert = !selected;
      captions[j].hidden = !selected;
      if (selected) choices[j].setAttribute('aria-current', 'true');
      else choices[j].removeAttribute('aria-current');
    });
    picker.value = index + 1;
    picker.setAttribute('aria-valuetext', (index + 1) + ' / ' + clips.length + ' · ' + current.getAttribute('aria-label'));
    seek.max = choices[index].dataset.duration;
    find('.duration').textContent = format(seek.max);
    find('.original').href = current.src;
    if (writeHash) history.replaceState(history.state, '', '#' + current.id);
    alternate.hash = fromHash() >= 0 ? current.id : '';
    update();
    syncPlayback();
  }

  function playOrPause() {
    wantsPlay = current.paused;
    if (wantsPlay) video.pause();
    visible = true;
    syncPlayback();
  }

  clips.forEach((clip, i) => {
    clip.controls = false;
    clip.tabIndex = -1;
    clip.muted = true;
    clip.addEventListener('play', () => {
      if (clip !== current) return clip.pause();
      video.pause();
      update();
    });
    for (const event of ['timeupdate', 'pause', 'loadedmetadata']) {
      clip.addEventListener(event, () => { if (clip === current) update(); });
    }
    choices[i].addEventListener('click', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      change(i);
    });
  });
  video.addEventListener('play', () => current.pause());
  toggle.addEventListener('click', playOrPause);
  seek.addEventListener('input', () => {
    const position = seek.valueAsNumber;
    seekTo(current, position);
    showTime(position);
  });
  full.addEventListener('click', async () => {
    const clip = current;
    try {
      if (clip.requestFullscreen) await clip.requestFullscreen();
      else if (clip.webkitEnterFullscreen) clip.webkitEnterFullscreen();
      else throw new Error('No inline full screen');
    } catch {
      find('.original').click();
    }
  });
  document.addEventListener('fullscreenchange', () => {
    for (const clip of clips) clip.controls = document.fullscreenElement === clip;
  });
  find('.previous').addEventListener('click', () => change(index - 1));
  find('.next').addEventListener('click', () => change(index + 1));
  picker.addEventListener('input', () => change(picker.valueAsNumber - 1));
  gallery.addEventListener('keydown', event => {
    if (event.target.matches('input,video') || event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    change(index + (event.key === 'ArrowLeft' ? -1 : 1));
    if (choices.includes(event.target)) choices[index].focus({preventScroll:true});
  });

  // Horizontal swipes follow the finger. Vertical touch gestures still scroll the article.
  let drag;
  reel.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0 || document.fullscreenElement) return;
    drag = {id: event.pointerId, x: event.clientX, y: event.clientY};
    reel.setPointerCapture(drag.id);
  });
  reel.addEventListener('pointermove', event => {
    if (event.pointerId !== drag?.id) return;
    let dx = event.clientX - drag.x;
    if (Math.abs(dx) < 6 && !reel.classList.contains('dragging')) return;
    if ((index === 0 && dx > 0) || (index === clips.length - 1 && dx < 0)) dx /= 5;
    reel.classList.add('dragging');
    reel.style.setProperty('--drag', dx + 'px');
  });
  function release(event) {
    if (event.pointerId !== drag?.id) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    drag = null;
    reel.classList.remove('dragging');
    reel.style.removeProperty('--drag');
    if (event.type !== 'pointerup') return;
    if (Math.abs(dx) > Math.max(28, reel.clientWidth * .1) && Math.abs(dx) > Math.abs(dy)) {
      change(Math.max(0, Math.min(clips.length - 1, index - Math.sign(dx))));
    } else if (Math.hypot(dx,dy) < 6) playOrPause();
  }
  for (const event of ['pointerup','pointercancel','lostpointercapture']) reel.addEventListener(event, release);

  reel.classList.add('instant');
  gallery.classList.add('ready');
  for (const selector of ['.result-controls', '.previous', '.next', '.result-switch']) find(selector).hidden = false;
  change(index, false);
  requestAnimationFrame(() => requestAnimationFrame(() => reel.classList.remove('instant')));
  window.addEventListener('hashchange', () => {
    const destination = fromHash();
    if (destination >= 0) change(destination, false);
    else alternate.hash = '';
  });
  document.addEventListener('visibilitychange', syncPlayback);
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      visible = entry.intersectionRatio >= .4;
      syncPlayback();
    }, {threshold: [0, .4]}).observe(reel);
  }
}

prepareResults(document.querySelector('#visualizations'));
if (resume?.intro) {
  showControls();
  video.muted = true;
  seekTo(video, resume.intro.time);
  video.playbackRate = resume.intro.rate;
  if (resume.intro.playing) video.play().catch(showControls);
}
