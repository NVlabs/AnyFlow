'use strict';

const controllers = [];
let focused = null;
const observed = new Map();
const nearbyVideos = new Set();
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

function muteOthers(except) {
  document.querySelectorAll('video').forEach(video => { if (video !== except) video.muted = true; });
}
function selectFocus() {
  if (document.hidden) return;
  if (focused && focused.visible.size) { focused.start(); return; }
  const next = controllers.find(controller => controller.visible.size && !controller.paused);
  if (next) {
    if (focused && focused !== next) focused.release();
    focused = next;
    next.start();
  }
}

for (const card of document.querySelectorAll('[data-playback-group]')) {
  const group = [...card.querySelectorAll('video')];
  const visible = new Set();
  const status = card.querySelector('.playback-status');
  let position = 0;
  let speed = 1;
  let starting = false;
  let generation = 0;
  let paused = reducedMotion;
  let controller;
  const say = text => { if (status) status.textContent = text; };
  const targetTime = video => Number.isFinite(video.duration) && video.duration > 0 ? position % video.duration : 0;
  const mount = video => {
    if (video.hasAttribute('src')) return;
    if (video.dataset.poster) video.poster = video.dataset.poster;
    video.src = video.dataset.src;
    video.preload = 'auto';
    video.playbackRate = speed;
    video.load();
  };
  const unmount = video => {
    video.pause();
    if (video.hasAttribute('src')) {
      video.removeAttribute('src');
      if (!video.closest('.teaser')) video.removeAttribute('poster');
      video.preload = 'none';
      video.load();
    } else if (!video.closest('.teaser')) video.removeAttribute('poster');
  };
  const start = async () => {
    if (document.hidden || paused || focused !== controller || starting) return;
    const active = group.filter(video => visible.has(video));
    if (!active.length) return;
    active.forEach(mount);
    if (active.some(video => video.readyState < 2)) return;
    if (active.every(video => !video.paused)) return;
    const current = generation;
    starting = true;
    try {
      const running = active.find(video => !video.paused && !video.classList.contains('detail-loop'));
      if (running) position = running.currentTime;
      for (const video of active) {
        const time = targetTime(video);
        if (Math.abs(video.currentTime - time) > .08) video.currentTime = time;
      }
      await Promise.all(active.map(video => video.play()));
      if (current !== generation || paused || document.hidden || focused !== controller) active.forEach(video => video.pause());
      else say('');
    } catch {
      if (current === generation && visible.size) say('Press Play to start the comparison.');
    } finally { starting = false; }
  };
  const release = (clear = false) => {
    generation++;
    const running = group.find(video => visible.has(video) && video.readyState >= 2 && !video.classList.contains('detail-loop'));
    if (running) position = running.currentTime;
    group.forEach(video => {
      video.pause();
      if (clear || !nearbyVideos.has(video)) unmount(video);
    });
  };
  controller = {group, visible, start, release, unmount, remember: video => { position = video.currentTime; }, get paused() { return paused; }};
  controllers.push(controller);
  group.forEach(video => {
    observed.set(video, controller);
    video.muted = true;
    video.addEventListener('click', () => { if (!video.hasAttribute('src')) { paused=false; if(focused && focused!==controller)focused.release(); focused=controller; start(); } });
    video.addEventListener('loadeddata', start);
    video.addEventListener('canplay', start);
    video.addEventListener('play', () => {
      if (focused !== controller) {
        if (focused) focused.release();
        focused = controller;
      }
      paused = false;
    });
    video.addEventListener('timeupdate', () => {
      if (focused !== controller || video.paused || video.seeking || starting) return;
      const leader = group.find(item => visible.has(item) && item.readyState >= 2 && !item.classList.contains('detail-loop'));
      if (video !== leader) return;
      position = video.currentTime;
      for (const other of group) {
        if (other === video || !visible.has(other) || other.readyState < 2 || other.seeking) continue;
        const time = targetTime(other);
        if (Math.abs(other.currentTime - time) > .22) other.currentTime = time;
      }
    });
    video.addEventListener('volumechange', () => {
      if (!video.muted) muteOthers(video);
      for (const button of card.querySelectorAll('.listen')) {
        const clip = button.closest('.media').querySelector('video');
        const active = !clip.muted;
        button.setAttribute('aria-pressed', String(active));
        button.textContent = active ? 'Mute' : 'Listen';
      }
    });
    video.addEventListener('error', () => { if (video.hasAttribute('src')) say('This video could not be loaded. Press Play to retry.'); });
  });
  card.querySelectorAll('[data-action]').forEach(button => button.addEventListener('click', () => {
    if (button.dataset.action === 'pause') {
      paused = true;
      generation++;
      group.forEach(video => video.pause());
      return;
    }
    if (button.dataset.action === 'restart' || button.dataset.action === 'play') {
      paused = false;
      position = 0;
      group.forEach(video => { if (video.readyState >= 2) video.currentTime = 0; });
      if (focused && focused !== controller) focused.release();
      focused = controller;
      start();
    }
  }));
  card.querySelectorAll('[data-speed]').forEach(button => button.addEventListener('click', () => {
    speed = Number(button.dataset.speed);
    group.forEach(video => { video.playbackRate = speed; });
    card.querySelectorAll('[data-speed]').forEach(item => item.setAttribute('aria-pressed',String(item === button)));
  }));
  card.querySelectorAll('.listen').forEach(button => button.addEventListener('click', () => {
    const video = button.closest('.media').querySelector('video');
    const unmute = video.muted;
    muteOthers(video);
    video.muted = !unmute;
    paused = false;
    if (focused && focused !== controller) focused.release();
    focused = controller;
    start();
  }));
}

const handleVideoVisibility = entries => {
  for (const entry of entries) {
    const video = entry.target;
    const controller = observed.get(video);
    if (entry.isIntersecting && entry.intersectionRatio >= .5) {
      controller.visible.add(video);
      if (video.dataset.poster && !video.hasAttribute('poster')) video.poster = video.dataset.poster;
    } else {
      controller.visible.delete(video);
      if (video.hasAttribute('src') && video.readyState >= 2 && !video.classList.contains('detail-loop')) controller.remember(video);
      video.pause();
      if (!nearbyVideos.has(video)) controller.unmount(video);
    }
  }
  selectFocus();
};
let visibility;
let videoOcclusion=0;
function setVideoOcclusion(height){
  if(visibility && Math.abs(height-videoOcclusion)<2)return;
  videoOcclusion=height;
  if(visibility){
    visibility.disconnect();
    controllers.forEach(controller=>{controller.release();controller.visible.clear();});
  }
  visibility=new IntersectionObserver(handleVideoVisibility,{threshold:[0,.5],rootMargin:`-${height}px 0px 0px 0px`});
  observed.forEach((controller,video)=>visibility.observe(video));
}
// Retain existing buffers nearby; this observer never loads a video.
const nearbyVisibility = new IntersectionObserver(entries => {
  for (const entry of entries) {
    const video = entry.target;
    if (entry.isIntersecting) nearbyVideos.add(video);
    else {
      nearbyVideos.delete(video);
      const controller = observed.get(video);
      if (!controller.visible.has(video)) controller.unmount(video);
    }
  }
}, {rootMargin: `${window.innerHeight}px 0px`});
observed.forEach((controller, video) => nearbyVisibility.observe(video));
setVideoOcclusion(0);
document.addEventListener('visibilitychange', () => {
  if (document.hidden) controllers.forEach(controller => controller.release(true));
  else selectFocus();
});

for (const comparison of document.querySelectorAll('.floor-comparison')) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.classList.add('floor-connectors');
  svg.setAttribute('aria-hidden','true');
  comparison.append(svg);
  const update = () => {
    const origin = comparison.getBoundingClientRect();
    if (!origin.width) return;
    svg.setAttribute('viewBox',`0 0 ${origin.width} ${origin.height}`);
    svg.replaceChildren();
    const zooms = [...comparison.querySelectorAll('.floor-zoom')];
    [...comparison.querySelectorAll(':scope > .media .crop-mark')].forEach((box,index) => {
      const source = box.getBoundingClientRect(), detail = zooms[index].getBoundingClientRect();
      const x1 = (index === 0 ? source.right : source.left) - origin.left;
      const x2 = (index === 0 ? detail.left : detail.right) - origin.left;
      const path = document.createElementNS(svg.namespaceURI,'path');
      path.setAttribute('d',`M${x1} ${source.top-origin.top}L${x2} ${detail.top-origin.top}M${x1} ${source.bottom-origin.top}L${x2} ${detail.bottom-origin.top}`);
      path.setAttribute('fill','none');path.setAttribute('stroke','#d62728');path.setAttribute('stroke-width','1.5');
      svg.append(path);
    });
  };
  new ResizeObserver(update).observe(comparison);
  comparison.querySelectorAll('img').forEach(image => image.addEventListener('load',update));
  document.fonts.ready.then(update);
  update();
}
const copy = document.querySelector('#copy-citation');
if (copy) copy.addEventListener('click', async () => {
  const text = document.querySelector('#citation-text').textContent;
  try { await navigator.clipboard.writeText(text); copy.textContent='Copied'; }
  catch {
    const range=document.createRange();range.selectNodeContents(document.querySelector('#citation-text'));
    const selection=window.getSelection();selection.removeAllRanges();selection.addRange(range);
    let copied=false;
    try {copied=document.execCommand('copy');} catch {}
    copy.textContent=copied?'Copied':'Select and copy the citation below';
    if(copied)selection.removeAllRanges();
  }
  setTimeout(() => { copy.textContent='Copy BibTeX'; },2200);
});

// Keep the playback controls beside the first example, as in the supplement.
for(const viewport of document.querySelectorAll('.comparison-scroll')){
  const card=viewport.closest('.case-card');
  const comparison=viewport.querySelector(':scope > .comparison');
  const example=card.querySelector('.reference-task .media video, .reference-task .media img, .reference-images img') || card.querySelector('video') || comparison.querySelector('img');
  const update=()=>{
    if(!example || !card.classList.contains('has-playback'))return;
    const box=example.getBoundingClientRect(),origin=viewport.getBoundingClientRect();
    card.style.setProperty('--first-example-center',`${box.top-origin.top+box.height/2}px`);
  };
  const layout=new ResizeObserver(update);
  layout.observe(viewport);layout.observe(comparison);if(example)layout.observe(example);
  if(example)example.addEventListener('load',update);
  document.fonts.ready.then(update);update();
}

const resultNavigation=document.querySelector('#results-nav');
const resultArea=document.querySelector('#results');
if(resultNavigation && resultArea){
  const links=[...resultNavigation.querySelectorAll('.nav-link')];
  const panels=links.map(link=>document.getElementById(link.hash.slice(1)));
  let clickedPanel=null;
  let framePending=false;
  let settleTimer;
  let rootScrollPadding=0;
  const select=id=>{
    for(const link of links){
      const active=link.hash===`#${id}`;
      link.classList.toggle('is-active',active);
      if(active)link.setAttribute('aria-current','location');
      else link.removeAttribute('aria-current');
    }
  };
  const update=()=>{
    framePending=false;
    const box=resultNavigation.getBoundingClientRect();
    const area=resultArea.getBoundingClientRect();
    const pinned=box.top<=1 && area.bottom>box.height;
    let current=panels[0];
    for(const panel of panels)if(panel.getBoundingClientRect().top<=box.bottom+2)current=panel;
    const label=current.querySelector('.task-label').getBoundingClientRect();
    const covered=label.top<=box.bottom+2?Math.max(box.bottom,label.bottom):box.bottom;
    setVideoOcclusion(pinned?Math.ceil(covered):0);
    select(clickedPanel || current.id);
  };
  const schedule=()=>{
    if(!framePending){framePending=true;requestAnimationFrame(update);}
  };
  const settle=()=>{clickedPanel=null;schedule();};
  window.addEventListener('scroll',()=>{
    schedule();clearTimeout(settleTimer);settleTimer=setTimeout(settle,180);
  },{passive:true});
  for(const event of ['wheel','touchstart','pointerdown','keydown'])
    window.addEventListener(event,()=>{clickedPanel=null;schedule();},{passive:true});
  for(const link of links)link.addEventListener('click',event=>{
    if(event.button!==0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)return;
    clickedPanel=link.hash.slice(1);select(clickedPanel);
    clearTimeout(settleTimer);settleTimer=setTimeout(settle,180);
  });
  const measure=()=>{
    rootScrollPadding=parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop)||0;
    const height=Math.ceil(resultNavigation.getBoundingClientRect().height);
    document.documentElement.style.setProperty('--results-nav-height',`${height}px`);
    document.documentElement.style.setProperty('--results-panel-offset',`${height-rootScrollPadding}px`);
    schedule();
  };
  new ResizeObserver(measure).observe(resultNavigation);
  document.fonts.ready.then(measure);measure();
}
