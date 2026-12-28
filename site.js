const video = document.querySelector('video');
const cover = document.querySelector('.start');
const chapters = document.querySelector('.chapters');
const copy = document.querySelector('.copy');
const zh = document.documentElement.lang === 'zh-Hans';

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
