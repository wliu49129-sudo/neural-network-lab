'use strict';

const get = id => document.getElementById(id);
const index = new Map(atlasModels.map(model=>[model.id,model]));
const live = new Map([
  ['yolo11','yolo'],['resnet','resnet'],['vit','vit'],['alexnet','alexnet'],
  ['efficientnet','efficientnet'],['swin','swin'],['faster-rcnn','faster'],['deeplabv3','deeplab'],
  ['unet','unet'],['mask-rcnn','maskrcnn'],['vmamba','vmamba']
]);
const presets = [
  ['三种视觉路径',['yolo11','resnet','vit']],
  ['前景、实例与分类',['unet','mask-rcnn','vmamba']],
  ['实时检测与两阶段检测',['yolo11','faster-rcnn','ssd','yolo26']],
  ['分类骨干',['alexnet','efficientnet','resnet','swin']],
  ['分割结构',['fcn','unet','deeplabv3','mask-rcnn']],
  ['图像生成',['gan','vae','ddpm','flux']],
  ['图文与语言',['clip','llava','qwen-vl','deepseek-r1']]
];
const fromUrl=new URLSearchParams(location.search).get('models')?.split(',').filter(id=>index.has(id));
let chosen = [...new Set(fromUrl?.length ? fromUrl.slice(0,4) : presets[0][1])];
let query = '';
let track = 'all';

function make(name, text, css) {
  const node=document.createElement(name);
  if(text!==undefined) node.textContent=text;
  if(css) node.className=css;
  return node;
}
function link(text,url) {
  const node=make('a',text);
  node.href=url;
  return node;
}
function normalize(value) { return value.normalize('NFKC').toLowerCase().replace(/[\s\-_/]/g,''); }

function compareCard(model) {
  const profile=architectureProfiles.get(model.id);
  const card=make('article',undefined,'compare-model');
  card.dataset.model=model.id;
  card.style.setProperty('--accent',atlasTracks[model.tracks[0]].color);
  const title=make('div',undefined,'compare-card-title');
  const remove=make('button','移除','compare-remove');
  remove.type='button';
  remove.setAttribute('aria-label','移除 '+model.name);
  remove.addEventListener('click',()=>change(model.id));
  title.append(make('h3',model.name),remove);
  card.append(title);
  for(const key of model.tracks) card.append(make('span',atlasTracks[key].short,'compare-pill'));
  if(live.has(model.id)) card.append(make('span','本机可运行','compare-pill compare-live-pill'));
  card.append(make('p',model.hook,'compare-mechanism'));
  const facts=make('dl',undefined,'compare-facts');
  for(const [label,text] of [
    ['输入 → 输出',model.flow],
    ['核心做法',model.core],
    ['适用任务',model.use],
    ['对照与边界',model.note]
  ]) {
    const fact=make('div'); fact.append(make('dt',label),make('dd',text)); facts.append(fact);
  }
  card.append(facts);
  const layers=make('details',undefined,'compare-shapes');
  layers.append(make('summary','查看阶段和尺寸'));
  layers.append(make('p',profile.scope,'compare-summary'));
  const sequence=make('ul');
  for (const step of profile.steps) {
    const item=make('li');
    item.append(document.createTextNode(step.name+' · '),make('code',step.out.size));
    sequence.append(item);
  }
  layers.append(sequence); card.append(layers);
  const links=make('div',undefined,'compare-links');
  links.append(link('图谱详情 ↗','models.html#model-'+model.id));
  const source=link('论文或官方资料 ↗',model.citation);
  source.target='_blank'; source.rel='noopener noreferrer';
  links.append(source); card.append(links);
  return card;
}
function refreshSelected(writeUrl=true) {
  const cards=get('compare-columns');
  cards.replaceChildren(...chosen.map(id=>compareCard(index.get(id))));
  const keys=chosen.filter(id=>live.has(id)).map(id=>live.get(id));
  const action=get('compare-live');
  action.hidden=!keys.length;
  const base=location.protocol==='file:' ? 'http://127.0.0.1:8765/inference.html' : 'inference.html';
  action.href=base+'?models='+keys.join(',');
  action.textContent=location.hostname.endsWith('.github.io')
    ? '查看已选模型的本机运行步骤 ↗'
    : '运行已选的 '+keys.length+' 个本机模型 ↗';
  get('select-status').textContent='已选 '+chosen.length+' / 4 项，其中 '+keys.length+' 个可做图片实测。';
  if(writeUrl) {
    const url=new URL(location.href);
    if(chosen.length) url.searchParams.set('models',chosen.join(','));
    else url.searchParams.delete('models');
    try { history.replaceState(null,'',url); }
    catch {} // The comparison remains usable when a local-file browser blocks URL changes.
  }
  renderCatalog();
}
function change(id) {
  if(chosen.includes(id)) chosen=chosen.filter(key=>key!==id);
  else if(chosen.length<4) chosen.push(id);
  else {
    get('select-status').textContent='已选 4 项。移除一个，再加入 '+index.get(id).name+'。';
    return;
  }
  refreshSelected();
}
function renderCatalog() {
  const list=get('compare-catalog');
  const visible=atlasModels.filter(model=>{
    const haystack=normalize([model.name,model.keywords,model.use,...model.tracks.map(t=>atlasTracks[t].title)].join(' '));
    return (track==='all' || model.tracks.includes(track)) && (!query || haystack.includes(query));
  });
  get('catalog-status').textContent=visible.length+' / '+atlasModels.length+' 项';
  list.replaceChildren(...visible.map(model=>{
    const card=make('article',undefined,'catalog-card');
    const title=make('h3',model.name);
    card.append(title,make('p',model.hook));
    const actions=make('div',undefined,'catalog-links');
    const button=make('button',chosen.includes(model.id) ? '已加入' : '加入对比');
    button.type='button'; button.dataset.model=model.id;
    button.setAttribute('aria-label',(chosen.includes(model.id) ? '移除 ' : '加入 ')+model.name);
    button.setAttribute('aria-pressed',String(chosen.includes(model.id)));
    button.addEventListener('click',()=>{
      change(model.id);
      list.querySelector('[data-model="'+model.id+'"]')?.focus({preventScroll:true});
    });
    actions.append(button,link('详情','models.html#model-'+model.id));
    if(live.has(model.id)) actions.append(make('span','本机可运行','compare-pill compare-live-pill'));
    card.append(actions);
    return card;
  }));
}
get('catalog-track').replaceChildren(new Option('全部路线','all'),
  ...Object.entries(atlasTracks).map(([key,item])=>new Option(item.title,key)));
get('catalog-track').addEventListener('change',event=>{track=event.target.value;renderCatalog();});
get('compare-search').addEventListener('input',event=>{query=normalize(event.target.value);renderCatalog();});
get('compare-presets').append(...presets.map(([name,ids])=>{
  const button=make('button',name);
  button.type='button';
  button.addEventListener('click',()=>{chosen=[...ids];refreshSelected();});
  return button;
}));
refreshSelected(false);
