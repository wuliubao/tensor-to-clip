/* ptviz.js v0.1.0 — 「从一个张量到 CLIP」共享薄组件库
 * 提供：3D 镜头取景、常驻 1 块内存 + 5 行心跳条、代码面板与复制、SVG 小图表、
 * 一维物理内存槽（memoryStrip）、wireframe 逻辑视图壳（viewCage）、有向弧管（tube）、
 * 一页课统一骨架（PTV.lesson）与路线导航（PTV.route）。
 * 依赖：three.js r128、nnviz.js v1.1.0、mvworld.js v2.0.0；按页可选加载 matrix-code.js / wireframe.js / pleintoon.js / pomo.js。
 */
(function(root){
'use strict';
const PTV={version:'0.1.0'};
const V3=(x,y,z)=>new THREE.Vector3(x,y,z);
const clamp=(v,a,b)=>v<a?a:v>b?b:v;
PTV.V3=V3;
PTV.clamp=clamp;
PTV.tall=()=>document.querySelector('#stage')?document.querySelector('#stage').clientWidth<520:false;

/* ---------- 镜头与三维外框 ---------- */
PTV.dir=(x,y,z)=>V3(x,y,z).normalize();
PTV.b3=(x0,x1,y0,y1,z0,z1)=>({x0,x1,y0,y1,z0,z1});
PTV.sky=0;
PTV.fit=(S,boxes,dir,m={})=>{
  const tv=Math.tan(S.camera.fov*Math.PI/360),th=tv*(S.camera.aspect||1.6);
  const z=dir.clone().normalize(),x=V3(0,1,0).cross(z).normalize(),y=z.clone().cross(x);
  const nr=S.W&&S.W<520,g=(k,d)=>m[k]===undefined?d:nr&&k==='l'?Math.min(m[k],.06):m[k];
  const l=-1+2*g('l',.04),r=1-2*g('r',nr?.08:.04),b=-1+2*g('b',.06),t=1-2*Math.max(g('t',.09),PTV.sky);
  const u={x0:1e9,x1:-1e9,y0:1e9,y1:-1e9,z0:1e9,z1:-1e9};
  boxes.forEach(q=>{for(const a of 'xyz'){u[a+'0']=Math.min(u[a+'0'],q[a+'0']);u[a+'1']=Math.max(u[a+'1'],q[a+'1'])}});
  const c=V3((u.x0+u.x1)/2,(u.y0+u.y1)/2,(u.z0+u.z1)/2),p=V3();
  let A=-1e9,B=1e9,C=-1e9,D=1e9,Z=0;
  boxes.forEach(q=>{for(let i=0;i<8;i++){
    p.set(i&1?q.x1:q.x0,i&2?q.y1:q.y0,i&4?q.z1:q.z0).sub(c);
    const px=p.dot(x),py=p.dot(y),pz=p.dot(z);
    A=Math.max(A,px+pz*th*r);B=Math.min(B,px+pz*th*l);C=Math.max(C,py+pz*tv*t);D=Math.min(D,py+pz*tv*b);Z=Math.max(Z,pz);
  }});
  const d=Math.max((A-B)/(th*(r-l)),(C-D)/(tv*(t-b)),Z+1.2)*(m.k||1);
  const ox=((A-d*th*r)+(B-d*th*l))/2,oy=((C-d*tv*t)+(D-d*tv*b))/2;
  const tg=c.clone().addScaledVector(x,ox).addScaledVector(y,oy);
  return {p:tg.clone().addScaledVector(z,d),t:tg};
};

/* ---------- 选择性 wireframe 绑定：只给标了名的物体加线框，不影响其他部件 ---------- */
PTV.ensureWire=S=>{
  if(!root.Wireframe)return null;
  if(!S.wire){S.wire=root.Wireframe.stage(S,{mode:'mix',edges:'quad'});S.wire.rule=()=>false}
  return S.wire;
};
PTV.wireTag=(S,obj,mode='frag',color='#5FE3FF',width=1.4)=>{
  PTV.ensureWire(S);
  obj.userData.wire=mode;
  if(color!==undefined)obj.userData.wireColor=color;
  if(width!==undefined)obj.userData.wireWidth=width;
  return obj;
};

/* ---------- 3D 辅助零件：有向弧管、一维物理内存槽、逻辑视图线框壳 ---------- */
PTV.tube=(S,id,pts,color,opacity=.78,r=.03)=>{
  const cv=new THREE.CatmullRomCurve3(pts);
  const mat=new THREE.MeshBasicMaterial({color,transparent:true,opacity,depthWrite:false});
  const t=new THREE.Mesh(new THREE.TubeGeometry(cv,48,r,8,false),mat);
  const cone=new THREE.Mesh(new THREE.ConeGeometry(r*3.6,r*9,14),mat);
  cone.position.copy(cv.getPoint(1));
  cone.quaternion.setFromUnitVectors(V3(0,1,0),cv.getTangent(1));
  t.userData.matrixCode='tint';cone.userData.matrixCode='tint';
  S.add(id,t,cone);
  return {tube:t,cone,mat,curve:cv,setColor(c){mat.color.set(c)},setOpacity(o){mat.opacity=o}};
};

/* 一维连续物理内存条：槽底是 mvworld 石板（可被 matrix-code 渲染成绿色代码字节流），上面是 n 个连续内存格 */
PTV.memoryStrip=(S,o)=>{
  const id=o.group,n=o.n||8,x=o.x||0,y=o.y||0,z=o.z||0,cw=o.cell||.72,gap=o.gap||.08,w=n*cw+(n-1)*gap,d=o.d||.72,h=o.h||.28;
  const base=MV.island(S,{group:id,x,y:y-.06,z,w:w+.5,d:d+.48,top:'top'});
  const geo=new THREE.BoxGeometry(cw,h,d);
  const mat=new THREE.MeshLambertMaterial({color:0xffffff});
  const mesh=new THREE.InstancedMesh(geo,mat,n);
  mesh.frustumCulled=false;
  const C=NV.colors(),M=new THREE.Matrix4(),tc=new THREE.Color();
  const px=i=>x-w/2+cw/2+i*(cw+gap);
  for(let i=0;i<n;i++){
    M.makeTranslation(px(i),y+h/2,z);
    mesh.setMatrixAt(i,M);
    mesh.setColorAt(i,C.ice);
  }
  mesh.instanceMatrix.needsUpdate=true;mesh.instanceColor.needsUpdate=true;
  if(o.matrix!==undefined)mesh.userData.matrixCode=o.matrix;
  S.add(id,mesh);
  const lbs=[...Array(n)].map((_,i)=>S.label('',[px(i),y+h+.22,z],{group:id,cls:'num'}));
  const idxs=[...Array(n)].map((_,i)=>S.label(o.prefix!==undefined?o.prefix+i:`[${i}]`,[px(i),y-.22,z+d/2+.18],{group:id,cls:'sm',minPPU:28}));
  const R={mesh,base,n,px,y,z,h,w,lbs,idxs,box:PTV.b3(x-w/2-.4,x+w/2+.4,y-.4,y+h+.8,z-d/2-.3,z+d/2+.5)};
  R.pos=(i,dy=0)=>V3(px(i),y+h+dy,z);
  R.set=(vals,opts={})=>{
    const scale=opts.scale||10,hi=new Set(opts.hi||[]),dim=opts.dim;
    for(let i=0;i<n;i++){
      const v=vals[i];
      if(opts.colors&&opts.colors[i]!==undefined)tc.set(opts.colors[i]);
      else if(hi.has(i))tc.copy(C.acc);
      else NV.signColor(v,scale,tc);
      if(dim&&dim(i))tc.multiplyScalar(.22);
      mesh.setColorAt(i,tc);
      lbs[i].el.textContent=opts.fmt?opts.fmt(v,i):(typeof v==='number'?NV.fmt(v,opts.dec||0):String(v));
      lbs[i].el.style.color=hi.has(i)?'#00F2A9':'';
    }
    mesh.instanceColor.needsUpdate=true;
    return R;
  };
  return R;
};

/* 逻辑视图线框壳：用 wireframe/Lines 包住目标区域，表达“不搬数据、只换视角”或“模块蓝图” */
PTV.viewCage=(S,o)=>{
  const id=o.group,w=o.w||3,h=o.h||2,d=o.d||.9,x=o.x||0,y=o.y||0,z=o.z||0;
  const g=new THREE.BoxGeometry(w,h,d);
  const m=new THREE.Mesh(g,new THREE.MeshLambertMaterial({color:o.color||0x38BDF8}));
  m.position.set(x,y,z);
  const useWF=!!root.Wireframe;
  if(useWF){
    PTV.wireTag(S,m,o.mode||'frag',o.wireColor||'#5FE3FF',o.width||1.5);
    m.userData.wireEdges=o.edges||'quad';
  }
  const edges=new THREE.LineSegments(new THREE.EdgesGeometry(g),new THREE.LineBasicMaterial({color:o.edgeColor||0x5FE3FF,transparent:true,opacity:useWF?.35:.85}));
  edges.position.copy(m.position);
  edges.userData.matrixCode='tint';
  S.add(id,m,edges);
  const lb=o.label?S.label(o.label,[x,y+h/2+.36,z],{group:id,cls:o.cls||'ac'}):null;
  return {mesh:m,edges,lb,setBox(nx,ny,nz,nw,nh,nd){
    m.position.set(nx,ny,nz);m.scale.set(nw/w,nh/h,nd/d);
    edges.position.set(nx,ny,nz);edges.scale.set(nw/w,nh/h,nd/d);
    if(lb)lb.p.set(nx,ny+nh/2+.36,nz);
  }};
};

/* ---------- 常驻「1 块内存 + 5 行训练心跳」条 ---------- */
// o：{mem:boolean（点亮内存底行）, lines:[1..5]（点亮哪些心跳行）, hi:['Storage','zero_grad',...]（薄荷绿高亮的关键词）, note:{0:'...',1:'...',...}}
PTV.fiveLines=(el,o={})=>{
  const hi=new Set(o.hi||[]),onL=new Set(o.lines||[]);
  const mark=s=>s.replace(/Storage|dtype|shape|stride|grad_fn|loader|model\(x\)|criterion|zero_grad\(\)|backward\(\)|optimizer\.step\(\)/g,m=>hi.has(m)?`<i>${m}</i>`:m);
  const rows=[
    {k:0,cls:'mem',num:'底',code:'Tensor = Storage(连续字节) + (dtype, shape, stride, grad_fn)',lbl:'内存底基',note:o.note&&o.note[0]},
    {k:1,num:'①',code:'for x, y in loader:',lbl:'搬数据',note:o.note&&o.note[1]},
    {k:2,num:'②',code:'    pred = model(x)',lbl:'向前算',note:o.note&&o.note[2]},
    {k:3,num:'③',code:'    loss = criterion(pred, y)',lbl:'算多差',note:o.note&&o.note[3]},
    {k:4,num:'④',code:'    optimizer.zero_grad(); loss.backward()',lbl:'倒着传',note:o.note&&o.note[4]},
    {k:5,num:'⑤',code:'    optimizer.step()',lbl:'拧旋钮',note:o.note&&o.note[5]}
  ];
  el.innerHTML=rows.map(r=>{
    const on=(r.k===0&&o.mem)||onL.has(r.k);
    return `<div class="l${r.cls?' '+r.cls:''}${on?' on':''}"><span class="tag-num">${r.num}</span><code>${mark(r.code)}</code><span><b>${r.lbl}</b>${r.note?'　'+r.note:''}</span></div>`;
  }).join('');
};

/* ---------- 代码面板与复制 ---------- */
PTV.code=(el,L,on,o={})=>{
  NV.code(el,L,L.map((l,i)=>on.includes(l[3])?i:-1).filter(i=>i>=0),o);
  el.dataset.src=L.map(l=>l[0]+(l[1]?(l[0]?'  ':'')+l[1]:'')).join('\n');
};
PTV.copy=(btn,el)=>btn.addEventListener('click',async()=>{
  const t=el.dataset.src||el.textContent,back=btn.textContent;let ok=false;
  try{await navigator.clipboard.writeText(t);ok=true}catch(_){
    const a=document.createElement('textarea');a.value=t;a.style.cssText='position:fixed;opacity:0';
    document.body.append(a);a.select();try{ok=document.execCommand('copy')}catch(e){}a.remove();
  }
  btn.textContent=ok?'复制好了':'请手动复制';setTimeout(()=>btn.textContent=back,1600);
});

/* ---------- 左上角 SVG 小图表 ---------- */
PTV.chart=(svg,o)=>{
  const W=o.w||svg.clientWidth||272,H=Math.round((o.h||126)*clamp(W/272,.74,1));
  const l=o.l===undefined?34:o.l,r=W-(o.r||12),b=H-(o.b===undefined?18:o.b),t=o.t||10;
  const X=v=>l+(v-o.x[0])/Math.max(1e-9,o.x[1]-o.x[0])*(r-l);
  const Y=v=>b-(clamp(v,Math.min(o.y[0],o.y[1]),Math.max(o.y[0],o.y[1]))-o.y[0])/Math.max(1e-9,o.y[1]-o.y[0])*(b-t);
  const f=v=>v.toFixed(1);
  let h=`<line x1="${l}" x2="${r}" y1="${b}" y2="${b}" stroke="#334155"/>`;
  (o.yt||[]).forEach(q=>{const [v,s]=Array.isArray(q)?q:[q,q];h+=`<text x="${l-4}" y="${f(Y(v)+3)}" text-anchor="end" fill="#64748B">${s}</text>`;if(o.grid)h+=`<line x1="${l}" x2="${r}" y1="${f(Y(v))}" y2="${f(Y(v))}" stroke="#1E293B"/>`});
  (o.xt||[]).forEach(q=>{const [v,s]=Array.isArray(q)?q:[q,q];h+=`<text x="${f(clamp(X(v),l+4,r-4))}" y="${H-3}" text-anchor="middle" fill="#64748B">${s}</text>`});
  (o.bars||[]).forEach(q=>h+=`<rect x="${f(X(q.x0)+1)}" y="${f(Y(q.y))}" width="${f(Math.max(2,X(q.x1)-X(q.x0)-2))}" height="${f(Math.max(0,b-Y(q.y)))}" fill="${q.c}" fill-opacity="${q.o===undefined?.85:q.o}"/>`);
  (o.lines||[]).forEach(q=>{if(!q.p.length)return;const pts=q.p.map(([x,y])=>f(X(x))+','+f(Y(y))).join(' ');h+=`<polyline points="${pts}" fill="none" stroke="${q.c}" stroke-width="${q.w||1.7}" stroke-opacity="${q.o===undefined?1:q.o}" stroke-linejoin="round"${q.dash?` stroke-dasharray="${q.dash}"`:''}/>`});
  (o.dots||[]).forEach(q=>h+=`<circle cx="${f(X(q.x))}" cy="${f(Y(q.y))}" r="${q.r||3.4}" fill="${q.c}"/>`);
  svg.setAttribute('viewBox',`0 0 ${W} ${H}`);svg.innerHTML=h;
};

/* ---------- 一页课的统一骨架 ---------- */
PTV.lesson=o=>{
  const $=s=>document.querySelector(s),X={cur:0,exp:null,S:null,ctl:null},timers=[],val=v=>typeof v==='function'?v():v,TALL=PTV.tall();
  let first=true,last=0,pend=0;
  X.sc=()=>X.exp?o.exps[X.exp]:o.steps[X.cur];
  X.is=k=>X.exp===k||!X.exp&&X.cur===k;
  X.at=(f,s)=>timers.push(setTimeout(f,s*1000));
  X.clear=()=>{timers.forEach(clearTimeout);timers.length=0;if(o.stop)o.stop()};
  X.vis=g=>!!X.S&&X.S.group(g).vis;
  X.formulas=()=>{$('#sf').innerHTML=X.sc().f().filter(t=>t&&t.say!=='').map(t=>t.eq?`<div class="eq">${t.eq}</div>`:t.say!==undefined?`<div class="say">${t.say}</div>`:`<div>${NV.tex(t)}</div>`).join('')};
  X.inset=()=>{const k=X.S&&val(X.sc().inset),el=$('#inset');if(!el)return;el.hidden=!k;if(k&&o.inset)o.inset(k,$('#insetSvg'),$('#insetT'))};
  X.panel=()=>{
    last=NV.clock();const s=X.sc();
    $('#cnt').textContent=X.exp?`小实验 ${s.no} / ${Object.keys(o.exps).length}`:X.cur?`第 ${X.cur} 步 / 共 ${o.steps.length-1} 步`:'总览';
    $('#st').textContent=s.t;$('#sd').textContent=val(s.d);X.formulas();
    const w=$('#own');if(w){w.hidden=!s.own;if(s.own){const h=o.own[s.own]();if(w.dataset.h!==h){w.innerHTML=h;w.dataset.h=h}}}
    const sb=$('#sb');if(sb)sb.innerHTML=s.back?NV.backHTML(s.back):'';
    $('#fw').innerHTML='<b>往后看：</b>';$('#fw').append(val(s.fw));
    PTV.code($('#code'),o.code(),val(s.code),{alignTo:'commented',maxCol:TALL?24:46});
    if($('#five')&&o.five)PTV.fiveLines($('#five'),o.five());
  };
  X.refresh=force=>{o.draw();X.inset();o.ui();if(force||NV.clock()-last>.1)X.panel();else if(!pend)pend=setTimeout(()=>{pend=0;X.panel()},120)};
  X.shows=anim=>{
    const on=val(X.sc().on),base=o.base||[];
    o.groups.forEach(g=>{
      const v=X.S.group(g).vis;
      if(!on.includes(g)){X.S.show(g,false);return}
      if(!v)X.S.show(g,true,!anim?-1:(base.includes(g)?0:.35)+(o.delay&&o.delay(g)||0));
    });
  };
  const mid=()=>{const w=$('#stage').clientWidth;return w>=520&&w<780};
  const land=(anim,intro)=>{
    if(X.S){X.S.clearSparks();X.shows(anim);if(o.after)o.after(X.sc(),{anim,intro});X.S.fly(X.sc().cam())}
    X.refresh(true);
    if(X.S&&mid())X.S.fly(X.sc().cam());
    first=false;
  };
  X.go=(i,{anim})=>{X.clear();X.cur=i;X.exp=null;const intro=i===0&&first&&!NV.RM&&!!X.S;o.enter(X.sc(),{anim:anim||intro,intro});land(anim||intro,intro)};
  X.goExp=k=>{X.clear();X.ctl.setPlay(false);X.exp=k;X.cur=o.exps[k].step;o.enter(X.sc(),{anim:true,exp:k});land(true);$('#stage').scrollIntoView({behavior:NV.RM?'auto':'smooth',block:'center'})};
  X.again=()=>X.exp?X.goExp(X.exp):X.ctl.go(X.cur);
  [...o.steps,...Object.values(o.exps)].forEach(s=>{const c=s.cam;s.cam=()=>{
    const e=$('#inset'),b=$('#stage');
    if(e&&mid()&&val(s.inset)){const h=e.hidden;e.hidden=false;if(e.getBoundingClientRect().top-b.getBoundingClientRect().top<b.clientHeight/3)PTV.sky=.26;e.hidden=h}
    try{return c()}finally{PTV.sky=0}}});
  X.start=()=>{
    try{if(root.THREE&&THREE.OrbitControls&&root.NV&&root.MV){X.S=o.build();X.S.refit=()=>X.sc().cam();$('#load').remove()}}catch(e){X.S=null;console.error(e)}
    if(!X.S)$('#load').textContent='3D 视图加载失败，公式、代码和读数仍可使用。';
    X.ctl=NV.steps({steps:o.steps,dots:$('#dots'),prev:$('#prev'),next:$('#next'),play:$('#play'),onGo:X.go,dwell:o.dwell||12});
    PTV.route($('#route'),o.n);PTV.copy($('#copy'),$('#code'));X.ctl.start();
    const ov=$('#ov');if(ov)ov.addEventListener('click',()=>{X.ctl.setPlay(false);X.ctl.go(0)});
    const r=$('#bReset');if(r)r.addEventListener('click',X.again);
    document.querySelectorAll('[data-try]').forEach(b=>b.addEventListener('click',()=>X.goExp(b.dataset.try)));
    return X;
  };
  return X;
};

/* ---------- 路线渲染 ---------- */
PTV.route=(el,here)=>{
  if(!el)return;
  const e=NV.esc,all=[...(root.PT_ROUTE||[]),...(root.PT_BRANCH?[{h:'支线：按需穿插的专题',items:root.PT_BRANCH}]:[])];
  el.innerHTML=all.map(g=>`<h3>${e(g.h)}</h3>`+g.items.map(i=>{
    const at=i.n===here||(i.id!==undefined&&i.id===here);
    const n=typeof i.n==='number'?`第${i.n}层`:i.n;
    const b=`<b>${n}</b><span><i>${e(i.t)}</i>：${e(i.q)}<em>${e(i.d)}${at?'（这一页）':''}</em><em>${root.PT_ROUTE.lec(i)}</em></span>`;
    return at?`<p class="here">${b}</p>`:i.href?`<a href="${i.href}">${b}</a>`:`<p class="soon">${b}</p>`;
  }).join('')).join('');
};

root.PTV=PTV;
})(typeof window!=='undefined'?window:this);
