'use strict';

const byId = id => document.getElementById(id);
const labels = {yolo:'YOLO11n', resnet:'ResNet-50', vit:'ViT-B/16'};
const order = Object.keys(labels);
const requested = new Set(order);
let activeRun = [];
const colors = ['#16479a','#8e351c','#2a714d','#713c98','#99436d','#39718f'];
const MAX_FILE = 12 * 1024 * 1024;
const modelStates = new Map();
let profile = null;
let original = null;
let imageBlob = null;
let fileUrl = '';
let timer = null;
let activeView = 0;
let modelId = null;
let frameIndex = 0;
let currentListModel = null;
let serviceReady = false;
let running = false;
let samplePending = false;
let userFileName = '';

function el(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}
function setText(id, text) { byId(id).textContent = text; }
function percent(score) { return (score * 100).toFixed(1)+'%'; }
function canRun() {
  byId('run').disabled = !serviceReady || !imageBlob || !requested.size || running || samplePending;
  byId('run').textContent = requested.size===3 ? '运行三个模型' : '运行选中模型（'+requested.size+'）';
  byId('sample-image').disabled = running || !serviceReady || samplePending;
  byId('upload-input').disabled = running || samplePending;
  byId('confidence').disabled = running;
  byId('choose-all').disabled = !serviceReady || running;
  byId('choose-new').disabled = !serviceReady || running ||
    !Array.from(byId('live-models').querySelectorAll('input')).some(input=>
      input.dataset.ready==='true' && ['unet','maskrcnn','vmamba'].includes(input.value));
  byId('live-models').disabled=running;
  byId('live-models').querySelectorAll('input').forEach(input=>{
    input.disabled=running || input.dataset.ready!=='true';
  });
}
function updateService(text, state) {
  setText('service-status', text);
  byId('service-status').dataset.state = state;
}
async function checkService() {
  if (location.hostname.endsWith('.github.io')) return;
  if (location.protocol === 'file:') {
    updateService('请打开本机推理页', 'error');
    const link = el('a', '打开本机推理服务');
    link.href = 'http://127.0.0.1:8765/inference.html';
    byId('run-status').replaceChildren(link);
    canRun();
    return;
  }
  try {
    const response = await fetch('/api/status', {signal:AbortSignal.timeout(5000)});
    if (!response.ok) throw new Error('状态不可用');
    byId('launcher-entry').hidden = response.headers.get('X-Neural-Lab-Launcher') !== '1';
    const status = await response.json();
    serviceReady = status.ready;
    buildModelPicker(status.models || []);
    updateService(serviceReady ? '本机推理已就绪' : '缺少模型权重', serviceReady ? 'ready' : 'error');
    if (!serviceReady) setText('run-status', '本机缺少 '+status.missing.join('、')+' 的权重。');
  } catch {
    updateService('本机服务未连接', 'error');
    setText('run-status', '启动本机推理服务后刷新此页。');
  }
  canRun();
}
function buildModelPicker(definitions) {
  if (definitions.length===0) return;
  const suggested=new URLSearchParams(location.search).get('models')?.split(',');
  const chosen=(suggested || definitions.filter(model=>model.default).map(model=>model.id));
  requested.clear();
  order.length=0;
  const models=byId('live-models');
  models.replaceChildren(...definitions.map(model=>{
    order.push(model.id);
    labels[model.id]=model.name;
    const label=el('label');
    const checkbox=el('input');
    checkbox.type='checkbox';
    checkbox.value=model.id;
    checkbox.dataset.ready=String(model.ready);
    checkbox.checked=model.ready && chosen.includes(model.id);
    if(checkbox.checked) requested.add(model.id);
    checkbox.addEventListener('change',()=>{
      if(checkbox.checked) requested.add(model.id);
      else requested.delete(model.id);
      if(!activeRun.length) renderComparison();
      canRun();
    });
    const summary=el('span',model.name);
    summary.append(el('small',model.ready ? model.task : '权重未准备'));
    label.append(checkbox,summary);
    return label;
  }));
  if(requested.size===0) {
    for(const item of models.querySelectorAll('input')) {
      if(item.dataset.ready==='true' && definitions.some(model=>model.id===item.value && model.default)) {
        item.checked=true;
        requested.add(item.value);
      }
    }
  }
  buildModelTabs(order.filter(id=>requested.has(id)));
  renderComparison();
}
function chooseModels(keys) {
  requested.clear();
  for(const checkbox of byId('live-models').querySelectorAll('input')) {
    checkbox.checked=checkbox.dataset.ready==='true' && (!keys || keys.includes(checkbox.value));
    if(checkbox.checked) {
      requested.add(checkbox.value);
    }
  }
  if(!activeRun.length) renderComparison();
  canRun();
}
byId('choose-all').addEventListener('click',()=>chooseModels());
byId('choose-new').addEventListener('click',()=>chooseModels(['unet','maskrcnn','vmamba']));
function setImage(file, name) {
  if (!file || running) return;
  if (file.size < 1 || file.size > MAX_FILE) {
    setText('run-status',imageBlob ? '新图片需在 12 MB 以内，仍保留上次选择。' : '图片大小需在 12 MB 以内。');
    return;
  }
  if (file.type && !['image/jpeg','image/png','image/webp','application/octet-stream'].includes(file.type)) {
    setText('run-status',imageBlob ? '新图片格式超出支持范围，仍保留上次选择。' : '请选择 JPG、PNG 或 WebP。');
    return;
  }
  stopPlayback();
  clearResults();
  imageBlob = file;
  userFileName = name;
  const preview = byId('upload-preview');
  if (fileUrl) URL.revokeObjectURL(fileUrl);
  fileUrl = URL.createObjectURL(file);
  preview.src = fileUrl;
  preview.hidden = false;
  preview.onload = ()=>setText('upload-dimensions', preview.naturalWidth+' × '+preview.naturalHeight+' 像素');
  preview.onerror = ()=>{
    setText('upload-dimensions','预览无法读取');
    setText('run-status','图片无法解码，请换一张。');
    imageBlob = null;
    canRun();
  };
  setText('filename',name);
  setText('run-status','图片已选择。点击「运行三个模型」。');
  canRun();
}
byId('upload-input').addEventListener('change',event=>{
  const [file]=event.currentTarget.files;
  if (file) setImage(file,file.name);
  event.currentTarget.value='';
});
const drop = byId('drop-zone');
drop.addEventListener('dragover',event=>{
  event.preventDefault();
  if (!running && !samplePending) drop.classList.add('dragging');
});
drop.addEventListener('dragleave',()=>drop.classList.remove('dragging'));
drop.addEventListener('drop',event=>{
  event.preventDefault();
  drop.classList.remove('dragging');
  if (!samplePending) {
    const [file] = event.dataTransfer.files;
    if(file) setImage(file,file.name);
  }
});
byId('sample-image').addEventListener('click',async()=>{
  samplePending=true;
  canRun();
  try {
    const response=await fetch('bus.jpg');
    if (!response.ok) throw new Error('sample unavailable');
    setImage(await response.blob(),'公交车示例');
  } catch {
    setText('run-status','无法读取本地示例图。');
  } finally {
    samplePending=false;
    canRun();
  }
});
byId('confidence').addEventListener('input',event=>{
  setText('confidence-value',Number(event.target.value).toFixed(2));
});

const modelTabs = byId('model-tabs');
function buildModelTabs(ids) {
  modelTabs.replaceChildren(...ids.map(id=>{
    const button = el('button',labels[id],'control-btn');
    button.type='button';
    button.dataset.model=id;
    button.disabled=true;
    button.addEventListener('click',()=>{
      stopPlayback();
      stopSync();
      selectFrame(id,0);
    });
    return button;
  }));
  updateModelTabs();
}
function updateModelTabs() {
  for (const button of modelTabs.children) {
    const id=button.dataset.model;
    button.disabled=!modelStates.has(id);
    button.setAttribute('aria-pressed', String(id===modelId));
  }
}
function clearResults() {
  stopSync();
  syncPhase=0;
  modelStates.clear();
  original = null;
  profile = null;
  modelId = null;
  frameIndex = 0;
  currentListModel = null;
  activeRun=[];
  byId('stages').replaceChildren();
  byId('viewer-ready').hidden = true;
  byId('viewer-empty').hidden = false;
  updateModelTabs();
  renderSync();
  renderComparison();
}
function frameShape(frame) {
  return frame.shape ? frame.shape.slice(1).join(' × ') : '';
}

function selectFrame(id,index) {
  const model=modelStates.get(id);
  if (!model || index<0 || index>=model.frames.length) return;
  const changed=modelId!==id;
  modelId=id;
  frameIndex=index;
  activeView=0;
  if (changed) updateModelTabs();
  byId('viewer-ready').hidden=false;
  byId('viewer-empty').hidden=true;
  if (currentListModel!==id) {
    const list=byId('stages');
    list.replaceChildren(...model.frames.map((step,i)=>{
      const item=el('li');
      const button=el('button',undefined,'control-btn');
      button.type='button';
      const number=el('i',String(i+1).padStart(2,'0'));
      const label=el('span',step.title);
      if (step.shape) label.append(el('small',frameShape(step)));
      button.append(number,label);
      button.addEventListener('click',()=>{stopPlayback();selectFrame(id,i);});
      item.append(button);
      return item;
    }));
    currentListModel=id;
  }
  renderFrame();
}
function renderFrame() {
  const model=modelStates.get(modelId);
  if (!model) return;
  const frame=model.frames[frameIndex];
  setText('stage-title',frame.title);
  setText('stage-description',frame.description);
  setText('stage-shape',frameShape(frame));
  byId('stage-shape').hidden=!frame.shape;
  setText('stage-number',(frameIndex+1)+' / '+model.frames.length+' · '+labels[modelId]);
  byId('step-back').disabled=!adjacent(-1);
  byId('step-forward').disabled=!adjacent(1);
  const rail=byId('stages');
  for (let i=0;i<rail.children.length;i++) {
    const button=rail.children[i].firstElementChild;
    if (i===frameIndex) button.setAttribute('aria-current','step');
    else button.removeAttribute('aria-current');
  }
  const active=rail.children[frameIndex];
  const railBounds=rail.getBoundingClientRect(), activeBounds=active.getBoundingClientRect();
  if(activeBounds.left<railBounds.left) rail.scrollLeft+=activeBounds.left-railBounds.left-3;
  else if(activeBounds.right>railBounds.right) rail.scrollLeft+=activeBounds.right-railBounds.right+3;
  if(activeBounds.top<railBounds.top) rail.scrollTop+=activeBounds.top-railBounds.top-3;
  else if(activeBounds.bottom>railBounds.bottom) rail.scrollTop+=activeBounds.bottom-railBounds.bottom+3;

  const isResult=frame.kind==='result';
  byId('activation-content').hidden=isResult;
  byId('stage-result').hidden=!isResult;
  if (isResult) {
    byId('stage-result').replaceChildren(resultBody(model,true));
    return;
  }
  renderReference();
  const channels=byId('channels');
  channels.replaceChildren(...frame.views.map((view,i)=>new Option(view.label,String(i))));
  channels.value=String(activeView);
  byId('feature-tools').hidden=frame.kind==='input';
  renderFeature();
}
function renderReference() {
  const model=modelStates.get(modelId);
  if(!model || !original) return;
  const showOriginal = frameIndex === 0 || byId('reference-image').value === 'original';
  const label=showOriginal ? '上传原图' : '模型输入视野';
  const input=byId('original-stage-image');
  input.src=showOriginal ? original.preview : model.frames[0].views[0].image;
  input.alt=label;
  setText('reference-caption',label);
}
byId('reference-image').addEventListener('change',renderReference);
function renderFeature() {
  const frame=modelStates.get(modelId)?.frames[frameIndex];
  const view=frame?.views[activeView];
  if (!view) return;
  const image=byId('feature-image');
  image.src=view.image;
  image.alt=frame.title+'的'+view.label;
  image.classList.toggle('clean',frame.kind==='input');
  setText('feature-caption',view.label);
  byId('feature-scale').classList.toggle('signed',Boolean(view.signed));
  setText('feature-scale-label',view.signed ? '负激活　　0　　正激活' : '低幅值　　　　　　　　高幅值');
  setText('reading-note',frame.kind==='input' ? '右图是这一模型真正收到的图像视野。张量还可能经过模型所需的颜色和数值归一化。' :
    frame.kind==='vector' ? '网格按顺序排列特征向量。格子位置不对应原图像素。' :
      '平均幅值取各通道绝对值的均值。单通道展示按空间变化选出的代表通道。色彩按当前图单独缩放，适合观察同一步里哪里响应较强。');
}
byId('channels').addEventListener('change',event=>{
  activeView=Number(event.target.value);
  renderFeature();
});

function available() { return order.filter(id=>modelStates.has(id)); }
function adjacent(direction) {
  if (!modelId) return null;
  const ids=available();
  const position=ids.indexOf(modelId);
  const next=frameIndex+direction;
  if (next>=0 && next<modelStates.get(modelId).frames.length) return [modelId,next];
  const sibling=ids[position+direction];
  if (!sibling) return null;
  return [sibling,direction===1 ? 0 : modelStates.get(sibling).frames.length-1];
}
function follow(direction) {
  const destination=adjacent(direction);
  if(!destination) return false;
  selectFrame(...destination);
  return true;
}
function stopPlayback() {
  if (timer!==null) window.clearInterval(timer);
  timer=null;
  const button=byId('play');
  button.setAttribute('aria-pressed','false');
  button.textContent='▶ 自动播放';
}
function startPlayback() {
  if (!available().length) return;
  stopSync();
  stopPlayback();
  if (!modelId || !adjacent(1)) selectFrame(available()[0],0);
  byId('play').setAttribute('aria-pressed','true');
  setText('play','⏸ 暂停');
  timer=window.setInterval(()=>{
    if (!follow(1) || !adjacent(1)) stopPlayback();
  },Number(byId('speed').value));
}
byId('step-back').addEventListener('click',()=>{stopPlayback();follow(-1);});
byId('step-forward').addEventListener('click',()=>{stopPlayback();follow(1);});
byId('play').addEventListener('click',()=>{if(timer!==null) stopPlayback();else startPlayback();});
byId('speed').addEventListener('change',()=>{if(timer!==null) startPlayback();});

function resultBody(model,expanded=false) {
  const container=el('div');
  const result=model.result;
  if (result.type==='classification') {
    const ranking=el('ol',undefined,'ranking');
    for (const entry of result.classes) {
      const row=el('li');
      const line=el('div',undefined,'rank-row');
      line.append(el('span',entry.label,'result-item'),el('strong',percent(entry.score),'rank-score'));
      const track=el('div',undefined,'rank-track');
      track.setAttribute('aria-hidden','true');
      const meter=el('span');
      meter.style.width=100*entry.score+'%';
      track.append(meter);
      row.append(line,track);
      ranking.append(row);
    }
    container.append(el('p',result.labelSet+' 前 5 个类别','result-note'),ranking);
  } else if (result.type==='segmentation') {
    const scene=el('div',undefined,'box-image');
    const img=el('img');
    img.src=original.preview;
    img.alt='语义分割对应的原图';
    const mask=el('img',undefined,'semantic-mask');
    mask.src=result.mask;
    mask.alt='按类别着色的真实语义分割掩码';
    scene.append(img,mask);
    const list=el('ul',undefined,'det-list');
    for(const item of result.classes) {
      const swatch=el('i',undefined,'class-swatch');
      swatch.style.background=item.color;
      const row=el('li');
      row.append(swatch,document.createTextNode(item.label+' · '+percent(item.score)+' 像素'));
      list.append(row);
    }
    const description=result.classes.length ? '前景类别与像素占比' : '未预测到前景类别';
    container.append(el('p',result.domain ? result.domain+' · '+description : description,'result-note'),scene,list);
    if(result.note) container.append(el('p',result.note,'result-note'));
  } else {
    const instance=result.type==='instances';
    const detections=result.boxes;
    const scene=el('div',undefined,'box-image');
    const img=el('img');
    img.src=original.preview;
    img.alt=instance ? '实例分割结果叠加在原图上' : '检测结果叠加在原图上';
    scene.append(img);
    let mask;
    if(instance && result.mask) {
      mask=el('img',undefined,'semantic-mask');
      mask.src=result.mask;
      mask.alt='单独着色的物体实例掩码';
      scene.append(mask);
    }
    const drawnBoxes=[];
    detections.forEach((item,i)=>{
      const [x1,y1,x2,y2]=item.xyxy;
      const box=el('div',undefined,'det-box');
      box.setAttribute('aria-hidden','true');
      box.classList.toggle('right-label',x1/original.width>.65);
      box.style.setProperty('--box-color',item.color || colors[item.classId%colors.length]);
      const pos={
        left:100*x1/original.width,top:100*y1/original.height,
        width:100*(x2-x1)/original.width,height:100*(y2-y1)/original.height,
      };
      for (const [key,value] of Object.entries(pos)) box.style[key]=Math.max(0,value)+'%';
      box.append(el('span',(i+1)+' '+item.label+' '+percent(item.score)));
      scene.append(box);
      drawnBoxes.push(box);
    });
    const unit=instance ? ' 个实例掩码' : ' 个检测框';
    const summary=el('p',detections.length ? detections.length+unit+' · 检测阈值 '+result.confidence :
      '该分数阈值下没有保留的结果。','result-note');
    container.append(summary,scene);
    if(instance && mask) {
      const label=el('label','查看 ','instance-picker');
      const select=el('select');
      select.setAttribute('aria-label','选择要查看的实例');
      select.append(new Option('全部实例','all'),...detections.map((item,i)=>
        new Option((i+1)+' '+item.label+' '+percent(item.score),String(i))));
      select.addEventListener('change',()=>{
        const chosen=select.value==='all' ? null : Number(select.value);
        mask.src=chosen===null ? result.mask : detections[chosen].mask;
        drawnBoxes.forEach((box,i)=>{box.hidden=chosen!==null && i!==chosen;});
      });
      label.append(select);
      container.append(label);
    }
    if (expanded && detections.length) {
      const list=el('ol',undefined,'det-list');
      for (const item of detections) list.append(el('li',item.label+' · '+percent(item.score)));
      container.append(list);
    }
  }
  return container;
}
function renderComparison() {
  const ids=activeRun.length ? activeRun : order.filter(id=>requested.has(id));
  const modelCards=ids.map(id=>{
    const card=el('article',undefined,'result-card');
    const model=modelStates.get(id);
    card.append(el('h3',labels[id]));
    if (model) card.append(resultBody(model));
    else card.append(el('p','等待模型结果'));
    return card;
  });
  byId('comparison-cards').replaceChildren(...modelCards);
}
function receiveEvent(event) {
  if (event.type==='image') {
    original=event;
    setText('upload-dimensions',event.width+' × '+event.height+' 像素');
  } else if (event.type==='start') {
    setText('run-status','正在运行 '+labels[event.id]+'…');
  } else if (event.type==='model') {
    modelStates.set(event.id,event);
    if (!modelId) selectFrame(event.id,0);
    updateModelTabs();
    renderSync();
    renderComparison();
  } else if (event.type==='error') {
    profile.errors.push(event.message);
  } else if(event.type==='done') {
    profile.done=true;
  }
}
async function readEvents(response) {
  if (!response.body) throw new Error('无法读取本机服务返回的数据。');
  const reader=response.body.getReader();
  const decode=new TextDecoder();
  let buffer='';
  while (true) {
    const {value,done}=await reader.read();
    buffer+=decode.decode(value,{stream:!done});
    const lines=buffer.split('\n');
    buffer=lines.pop();
    for (const line of lines) if (line) receiveEvent(JSON.parse(line));
    if (done) break;
  }
  if(buffer.trim()) receiveEvent(JSON.parse(buffer));
  if(!profile.done) throw new Error('推理连接提前结束，已完成的模型仍可查看。');
}

async function run() {
  if (!imageBlob || running || !serviceReady || !requested.size) return;
  stopPlayback();
  clearResults();
  activeRun=order.filter(id=>requested.has(id));
  buildModelTabs(activeRun);
  renderComparison();
  running=true;
  profile={done:false,errors:[]};
  setText('run-status','准备运行 '+userFileName+'…');
  canRun();
  try {
    const response=await fetch('/api/infer',{
      method:'POST',body:imageBlob,
      headers:{'Content-Type':imageBlob.type || 'application/octet-stream',
        'X-Confidence-Threshold':byId('confidence').value,'X-Models':activeRun.join(',')},
    });
    if (!response.ok) {
      const result=await response.json().catch(()=>({}));
      throw new Error(result.message || '本机服务未能处理图片。');
    }
    await readEvents(response);
    const count=modelStates.size;
    setText('run-status',count+' / '+activeRun.length+' 个模型已完成。'+profile.errors.join(' '));
    if (count && byId('auto-play').checked) {
      selectFrame(available()[0],0);
      startSync();
      byId('sync-viewer').scrollIntoView({block:'start'});
    }
  } catch(error) {
    setText('run-status',error.message || '推理失败，请重试。');
  } finally {
    running=false;
    canRun();
  }
}

const phases = ['统一输入','浅层特征','中层特征','深层特征','输出前特征','最终结果'];
let syncPhase=0;
let syncTimer=null;
const phaseButtons=byId('sync-phases');

function stopSync() {
  if(syncTimer!==null) window.clearInterval(syncTimer);
  syncTimer=null;
  byId('sync-play').setAttribute('aria-pressed','false');
  setText('sync-play','▶ 同步播放');
}
function selectPhase(index) {
  syncPhase=Math.max(0,Math.min(phases.length-1,index));
  renderSync();
}
function startSync() {
  if(!modelStates.size) return;
  stopPlayback();
  stopSync();
  if(syncPhase===phases.length-1) selectPhase(0);
  byId('sync-play').setAttribute('aria-pressed','true');
  setText('sync-play','⏸ 暂停');
  syncTimer=window.setInterval(()=>{
    selectPhase(syncPhase+1);
    if(syncPhase===phases.length-1) stopSync();
  },Number(byId('sync-speed').value));
}
for(const [i,name] of phases.entries()) {
  const item=el('li');
  const button=el('button',name,'control-btn');
  button.type='button';
  button.dataset.phase=i;
  button.addEventListener('click',()=>{stopSync();selectPhase(i);});
  item.append(button);
  phaseButtons.append(item);
}
byId('sync-prev').addEventListener('click',()=>{stopSync();selectPhase(syncPhase-1);});
byId('sync-next').addEventListener('click',()=>{stopSync();selectPhase(syncPhase+1);});
byId('sync-play').addEventListener('click',()=>{if(syncTimer===null) startSync(); else stopSync();});
byId('sync-speed').addEventListener('change',()=>{if(syncTimer!==null) startSync();});
byId('sync-mode').addEventListener('change',renderSync);
byId('sync-channel').addEventListener('change',renderSync);
byId('sync-opacity').addEventListener('input',event=>{
  const value=Number(event.target.value);
  setText('sync-opacity-value',value+'%');
  byId('sync-cards').style.setProperty('--heat-opacity',String(value/100));
});

function imageElement(src,alt,className) {
  const image=el('img',undefined,className);
  image.src=src;
  image.alt=alt;
  return image;
}
function rectangle(node,mapping) {
  for(const [property,value] of Object.entries({
    left:mapping.x,top:mapping.y,width:mapping.width,height:mapping.height,
  })) node.style[property]=100*value+'%';
}
function syncVisual(model,frame,mode,channelIndex) {
  const input=model.frames[0];
  const mapping=input.projection;
  const view=frame.views[channelIndex] || frame.views[0];
  if(mode==='overlay' && mapping) {
    const stage=el('div',undefined,'overlay-viewport');
    stage.append(imageElement(original.preview,'对齐坐标的上传原图','overlay-original'));
    if(frame.kind==='feature') {
      const overlay=imageElement(view.image,model.name+' '+frame.title+' '+view.label,'overlay-activation');
      rectangle(overlay,mapping);
      stage.append(overlay);
    }
    if(mapping.kind==='crop') {
      const outline=el('div',undefined,'overlay-crop-outline');
      outline.setAttribute('aria-hidden','true');
      rectangle(outline,mapping);
      stage.append(outline);
    }
    const note = mapping.kind==='crop' ? '虚线框是有效裁剪视野' :
      mapping.kind==='pad' ? '已将模型填充区移出原图范围' : '整图对齐';
    return [stage,note+(frame.kind==='feature' ? ' · '+view.label : '')];
  }
  const useHeat=mode==='heat' && frame.kind==='feature';
  const visual=el('div',undefined,'stage-visual'+(useHeat ? ' heat' : ''));
  visual.append(imageElement(useHeat ? view.image : input.views[0].image,
                             useHeat ? model.name+' '+view.label : model.name+'实际输入'));
  return [visual,useHeat ? view.label : '模型实际输入视野'];
}
function renderSync() {
  const ready=Boolean(modelStates.size && original);
  byId('sync-empty').hidden=ready;
  byId('sync-ready').hidden=!ready;
  const root=byId('sync-cards');
  if(!ready) { root.replaceChildren(); return; }
  setText('sync-position',(syncPhase+1)+' / '+phases.length+' · '+phases[syncPhase]);
  byId('sync-prev').disabled=syncPhase===0;
  byId('sync-next').disabled=syncPhase===phases.length-1;
  Array.from(phaseButtons.children).forEach((item,i)=>{
    if(i===syncPhase) item.firstElementChild.setAttribute('aria-current','step');
    else item.firstElementChild.removeAttribute('aria-current');
  });
  const showingFinal=syncPhase===phases.length-1;
  for(const control of ['sync-opacity','sync-mode','sync-channel']) byId(control).disabled=showingFinal;
  setText('sync-note',showingFinal ? '检测框、语义掩码、实例掩码和分类分数各自按任务展示。' :
    '未被中心裁剪覆盖的地方保留原图。特征图映回原图时会移走填充区。颜色用于比较响应位置。');
  const mode=byId('sync-mode').value;
  const channelIndex=Number(byId('sync-channel').value);
  byId('sync-scale').classList.toggle('signed',channelIndex>0);
  setText('sync-scale-label',channelIndex>0 ? '负激活　　　0　　　正激活' : '低幅值　　　　　　　高幅值');
  const previousScroll=root.scrollLeft;
  root.replaceChildren(...available().map(id=>{
    const model=modelStates.get(id), index=model.phases[syncPhase], frame=model.frames[index];
    const card=el('article',undefined,'sync-card');
    card.dataset.model=id;
    const title=el('h3',model.name);
    const caption=el('p',frame.title,'stage-caption');
    if(frame.shape) caption.append(el('code',frameShape(frame)));
    card.append(title,caption);
    if(showingFinal) card.append(resultBody(model));
    else {
      const [visual,note]=syncVisual(model,frame,mode,channelIndex);
      card.append(visual,el('p',note,'visual-meta'));
    }
    const detail=el('button','查看这一层 ↘','control-btn');
    detail.type='button';
    detail.addEventListener('click',()=>{
      stopSync();
      selectFrame(id,index);
      byId('viewer').scrollIntoView({block:'start'});
    });
    card.append(detail);
    return card;
  }));
  root.scrollLeft=previousScroll;
}

buildModelTabs(order);
byId('run').addEventListener('click',run);
renderComparison();
canRun();
checkService();
