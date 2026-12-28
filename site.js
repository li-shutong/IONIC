const $ = s => document.querySelector(s);
const all = s => [...document.querySelectorAll(s)];
const dialog = $('dialog'), video = $('video');
all('[data-play]').forEach(btn => btn.onclick = () => {
  dialog.showModal();
  video.currentTime = Number(btn.dataset.play);
  video.play().catch(() => video.focus());
});
$('.close').onclick = () => dialog.close();
dialog.onclick = e => {if(e.target === dialog) dialog.close()};
dialog.onclose = () => video.pause();
const links = all('nav a');
function updateNav(){
  const active = links.filter(a => $(a.hash).getBoundingClientRect().top <= 170).pop() || links[0];
  links.forEach(a => a.classList.toggle('active',a===active));
}
window.addEventListener('scroll', updateNav, {passive:true});
updateNav();

const data = [
  [['Swarm',5.061,2.142],['COSMIC-2 IVM',6.550,2.555]],
  [['Ionosonde · Below the F2 peak',3.988,1.699],['COSMIC-2 RO · Above the F2 peak',7.207,2.622]]
];
function showResults(i){
  all('.toggle button').forEach((b,n)=>b.setAttribute('aria-pressed',n===i));
  $('#charts').replaceChildren();
  for (const [name,base,ionic] of data[i]){
    const el = document.createElement('div');
    el.className='chart';
    el.innerHTML='<h3>'+name+'</h3>';
    for(const [method,v,color] of [['NeQuick',base,'#ffb464'],['IONIC',ionic,'#69f0db']]){
      el.innerHTML+='<div class="row" style="color:'+color+'">'+method+'<i style="width:'+v*12.5+'%"></i><span>'+v.toFixed(3)+'</span></div>';
    }
    el.innerHTML+='<p>'+((1-ionic/base)*100).toFixed(1)+'% lower RMSE than NeQuick</p>';
    $('#charts').append(el);
  }
  $('#note').textContent=i?'These tests use held-out profiles from the two observation types used in training. RO denotes radio occultation.':'Independent instruments measured electron density along satellite orbits over China and nearby regions in 2025. The COSMIC-2 Ion Velocity Meter (IVM) provides a separate test from radio occultation.';
}
all('.toggle button').forEach((b,i)=>b.onclick=()=>showResults(i));
showResults(0);

const params=[
 ['foF2','The F2 critical frequency relates to the maximum electron density in the F2 layer.',300],
 ['hmF2','The F2 peak height gives the altitude of maximum electron density.',300],
 ['B₀','Bottomside thickness describes how rapidly density falls below the F2 peak.',215],
 ['foE','The E critical frequency relates to the peak electron density in the E layer.',110],
 ['H₀','Topside scale height describes how slowly density falls above the F2 peak.',455]
];
const ctx=$('canvas').getContext('2d');
ctx.scale(2,2);
function profile(i){
  all('.params button').forEach((b,n)=>b.setAttribute('aria-pressed',i===n));
  const [name,def,h]=params[i];
  $('#definition').textContent=def;
  const x = a=>86+310*Math.exp(-(((a-300)/(a>300?151:84))**2))+48*Math.exp(-(((a-110)/18)**2));
  const y = a=>254-(a-60)*.414;
  ctx.clearRect(0,0,500,300);
  function path(points,color,width=1){
    ctx.beginPath();points.forEach(([u,v])=>ctx.lineTo(u,v));
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();
  }
  ctx.font='16px DM';ctx.fillStyle='#acbed4';
  for(let a=100;a<=600;a+=100){
    path([[74,y(a)],[470,y(a)]],'#28394e');
    ctx.fillText(a,27,y(a)+6);
  }
  ctx.fillText('km',31,14);
  ctx.fillText('Electron density →',189,283);
  ctx.fillText('Illustration',380,21);
  const line=Array.from({length:551},(_,j)=>[x(j+60),y(j+60)]);
  ctx.shadowColor='#60e7ff';ctx.shadowBlur=16;
  path(line,'#7aeeda',3);ctx.shadowBlur=0;
  ctx.setLineDash([4,4]);
  path([[74,y(h)],[x(h),y(h)],[x(h),254]],'#ffc379',1.5);
  ctx.setLineDash([]);
  ctx.fillStyle='#ffc379';ctx.beginPath();ctx.arc(x(h),y(h),6,0,Math.PI*2);ctx.fill();
  ctx.font='550 20px DM';ctx.fillText(name,x(h)+14,y(h)-7);
}
params.forEach(([name],i)=>{
  const b=document.createElement('button');b.textContent=name;
  b.onclick=()=>profile(i);$('.params').append(b);
});
profile(0);document.fonts.ready.then(()=>profile(all('.params button').findIndex(b=>b.getAttribute('aria-pressed')==='true')));
