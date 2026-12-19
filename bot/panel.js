const BUTTONS=/*BUTTONS*/[],FAMILY=/*FAMILY*/{},ARROWS=[[6,"↖"],[7,"↑"],[8,"↗"],[5,"←"],[0,"•"],[1,"→"],[4,"↙"],[3,"↓"],[2,"↘"]];
const $=(q,e=document)=>e.querySelector(q),make=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e};
const pct=v=>Math.round(v*100)+"%",tip=$("#tip");
const ramp=["#222222","#0e3d7e","#0f4a96","#1757ac","#1b64be","#2370cd","#257de0","#338ced","#519ced","#6aabf1","#84b9f3","#9dc8f7","#b6d5f8","#cce3fd"];
function rows(box,names){const out={};for(const n of names){const r=make("div","row"),i=make("i"),bar=make("div","bar"),b=make("b");bar.append(i);r.append(make("span","",n),b,bar);box.append(r);out[n]={r,i,b,v:0}}return out}
function setRow(row,v,max=1){row.i.style.transform=`scaleX(${Math.min(1,v/max)})`;row.b.textContent=pct(v)}
// What every part is, in the words of the pages. The little i buttons show one, "What is all this?" shows all.
const INFO={
 depends:["What its choice depends on","The bot decides 15 times a second. For every decision this asks: how different would the choice be if the bot could not see this one thing? A long bar means that right now it is choosing because of it."],
 first:["First layer, 512 units","The network's first step. Each square is one unit, a tiny detector that learned by itself to react to something in the fight. Bright means it is reacting strongly right now. The white lines separate units by what they listen to most. Point at a square to see which."],
 second:["Second layer, 256 units","The network's second step. It combines what the first layer noticed into reasons to act. Units are grouped by the kind of button they push the bot towards."],
 recall:["Its own memory, 128 numbers","Numbers the network keeps for a whole match and rewrites 15 times a second. Nobody told it what to store: it learns by itself what is worth remembering about this opponent. Bright means a number is far from zero. Squares that hardly change hold something it has kept for a while.\n\nThe line below is its guess at what the opponent begins within the next second. It is trained on that guess, so it has a reason to remember how the opponent plays."],
 press:["What it wants to press","The chance it gives each kind of button at this moment. It then rolls the dice with these chances, which keeps it from being predictable. The arrow marks what it really pressed, so that is not always the longest bar."],
 value:["How well it thinks it is doing","The network's own guess at how the fight will go from here. Above the line it expects to come out ahead, below it expects to lose ground. It is a guess, not the score."],
 direction:["Direction","Where it holds the stick. The arrows are turned so that → always means toward the opponent. Brighter means more likely, the white frame is what it picked."],
 memory:["Match memory","What happened in this match: the moment, what the opponent did, and how much health the bot won or lost right after."]};
let infoBox=null;
function closeInfo(){if(infoBox){infoBox.from.setAttribute("aria-expanded","false");infoBox.remove();infoBox=null}}
function infoButton(key){const b=make("button","i","i");b.type="button";b.setAttribute("aria-label","What is this? "+INFO[key][0]);b.setAttribute("aria-expanded","false");
 b.onclick=ev=>{ev.stopPropagation();ev.preventDefault();const again=infoBox&&infoBox.from===b;closeInfo();if(again)return;
  infoBox=make("div","explain");infoBox.from=b;infoBox.append(make("b","",INFO[key][0]),make("p","",INFO[key][1]));document.body.append(infoBox);b.setAttribute("aria-expanded","true");
  const r=b.getBoundingClientRect(),w=infoBox.offsetWidth,h=infoBox.offsetHeight;infoBox.style.left=Math.max(8,Math.min(innerWidth-w-8,r.left-12))+"px";infoBox.style.top=(r.bottom+h+12>innerHeight?Math.max(8,r.top-h-8):r.bottom+8)+"px"};return b}
function addInfo(root){for(const e of root.querySelectorAll("[data-i]"))if(!e.querySelector(".i"))e.append(infoButton(e.dataset.i))}
addEventListener("click",e=>{if(infoBox&&!infoBox.contains(e.target))closeInfo()});addEventListener("keydown",e=>{if(e.key==="Escape")closeInfo()});addEventListener("scroll",closeInfo,true);
function panel(host){
 const e=make("div","inside");e.innerHTML=`<div class="flow"><div class="in"><h3 data-i="depends">What its choice depends on</h3><p class="soft">How much the choice would change if it could not see this</p></div>
 <div class="mid"><div class="net"><h3 data-i="first">First layer, 512 units</h3><p class="soft">Brighter = more active. Grouped by what they listen to</p><div class="units"></div></div><div class="net"><h3 data-i="second">Second layer, 256 units</h3><p class="soft">Grouped by what they push for</p><div class="units"></div></div>
 <div class="net recall" hidden><h3 data-i="recall">Its own memory, 128 numbers</h3><p class="soft">Kept for the whole match</p><div class="units"></div><p class="expects"></p></div></div>
 <div class="out"><h3 data-i="press">What it wants to press</h3><p class="soft">Chance of each kind of button</p></div></div>
 <div class="low"><div><div class="value-box"><h3 data-i="value">How well it thinks it is doing</h3><p class="soft">Last 20 seconds. Above the line: it expects to come out ahead</p><canvas class="value"></canvas></div><div class="dir"><h3 data-i="direction" style="margin-top:12px">Direction</h3><p class="soft">→ = toward them</p><div class="pad"></div></div></div>
 <div class="mem"><h3 data-i="memory">Match memory</h3><p class="soft note"></p><ul class="habits"></ul><table><thead><tr><th>Moment</th><th>Opponent did</th><th title="Health the bot won or lost in the next second">Health after</th></tr></thead><tbody></tbody></table></div></div>
 <details><summary>All button choices</summary><div class="all"></div></details>`;
 host.append(e);addInfo(e);
 const p={e,nets:[...e.querySelectorAll(".units")],value:$(".value",e),line:[],outs:rows($(".out",e),Object.keys(FAMILY)),pad:{},all:[]};
 for(const [d,a] of ARROWS){const c=make("div","",a);$(".pad",e).append(c);p.pad[d]=c}
 for(const n of BUTTONS){const c=make("div"),v=make("span");c.append(make("span","",n),v);$(".all",e).append(c);p.all.push(v)}
 p.nets.forEach((c,k)=>{c.onpointermove=ev=>{const r=c.getBoundingClientRect(),g=c.grid;if(!g||!p.last||k>1)return;const x=Math.floor((ev.clientX-r.left)/r.width*g.w),y=Math.floor((ev.clientY-r.top)/r.height*g.h),at=y*g.w+x,kind=p.last.kinds[k];if(at<0||at>=kind.of.length)return;
   tip.textContent=(k?"Pushes most for: ":"Strongest connections to: ")+kind.names[kind.of[at]]+". Active now: "+p.last.layers[k][at]+"% of the most seen.";tip.style.display="block";tip.style.left=Math.min(innerWidth-270,ev.clientX+14)+"px";tip.style.top=ev.clientY+14+"px"};c.onpointerleave=()=>tip.style.display="none"});
 return p}
// Two pictures on top of each other. The new one is drawn on the one that cannot be seen, then the graphics card blends over
// to it: smooth between pictures, and no work for the processor. --pace is the time between pictures.
function grid(box,cells,kinds,w){const S=10,h=Math.ceil(cells.length/w);if(!box.grid||box.grid.w!==w){box.replaceChildren();box.two=[0,1].map(()=>{const c=make("canvas");c.width=w*S;c.height=h*S;box.append(c);return c});box.grid={w,h};box.top=true}
 const c=box.two[+!box.top],g=c.getContext("2d");box.top=!box.top;box.two[1].style.opacity=+box.top;g.fillStyle="#191919";g.fillRect(0,0,c.width,c.height);
 cells.forEach((v,i)=>{g.fillStyle=ramp[v<=0?0:1+Math.min(12,Math.floor(v/100*13))];g.fillRect(i%w*S+1,Math.floor(i/w)*S+1,S-2,S-2)});
 g.fillStyle="#efefef";kinds.of.forEach((k,i)=>{if(i&&k!==kinds.of[i-1])g.fillRect(i%w*S-.5,Math.floor(i/w)*S,1.5,S)})}
function drawLine(p){const c=p.value,r=c.getBoundingClientRect(),d=devicePixelRatio||1;c.width=r.width*d;c.height=70*d;c.style.height="70px";const g=c.getContext("2d");g.scale(d,d);const W=r.width,H=70,y=v=>H/2-Math.max(-1.5,Math.min(1.5,v))/1.5*(H/2-6);
 g.strokeStyle="#474747";g.beginPath();g.moveTo(0,H/2);g.lineTo(W,H/2);g.stroke();g.strokeStyle="#338ced";g.lineWidth=2;g.lineJoin="round";g.beginPath();p.line.forEach((v,i)=>{const x=W-8-(p.line.length-1-i)/299*(W-8);i?g.lineTo(x,y(v)):g.moveTo(x,y(v))});g.stroke();
 const v=p.line[p.line.length-1];g.fillStyle="#191919";g.beginPath();g.arc(W-8,y(v),6,0,7);g.fill();g.fillStyle="#338ced";g.beginPath();g.arc(W-8,y(v),4,0,7);g.fill()}
function fill(p,b,wide){const e=p.e;p.last=b;
 const asks=Object.keys(b.matters),key=asks.join();
 if(p.asks!==key){if(p.ins)for(const n in p.ins)p.ins[n].r.remove();p.asks=key;p.ins=rows($(".in",e),asks)}
 for(const n in p.ins){const r=p.ins[n];r.v+=.25*(b.matters[n]-r.v);setRow(r,r.v)}
 grid(p.nets[0],b.layers[0],b.kinds[0],wide);grid(p.nets[1],b.layers[b.layers.length-1],b.kinds[b.kinds.length-1],wide);
 $(".recall",e).hidden=!b.recall;
 if(b.recall){grid(p.nets[2],b.recall,{of:[]},wide);const top=Object.entries(b.expects).filter(x=>x[0]!=="nothing new").sort((x,y)=>y[1]-x[1]).slice(0,3);
  $(".expects",e).textContent="Expects next: "+top.map(([n,v])=>`${n} ${pct(v)}`).join(", ")+`, nothing new ${pct(b.expects["nothing new"])}`}
 const name=BUTTONS[b.chose[1]];for(const n in p.outs){setRow(p.outs[n],b.families[n]);p.outs[n].r.classList.toggle("now",FAMILY[n].includes(name))}
 for(const d in p.pad){const v=b.direction[d];p.pad[d].style.background=`color-mix(in srgb,#1b64be ${Math.round(v*100)}%,#262626)`;p.pad[d].title=pct(v);p.pad[d].classList.toggle("now",+d===b.chose[0])}
 b.button.forEach((v,i)=>p.all[i].textContent=pct(v));
 p.line.push(b.value);if(p.line.length>300)p.line.shift();drawLine(p)}
