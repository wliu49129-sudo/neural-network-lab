'use strict';

const byId = id => document.getElementById(id);
const trackFilter = byId('track-filter');
const search = byId('model-search');
const chronology = byId('chronology');
const modelPanel = byId('model-detail');
const periodNav = byId('year-nav');
const modelIndex = new Map(atlasModels.map(model => [model.id,model]));
const trackEntries = Object.entries(atlasTracks);
let currentTrack = 'all';
let selectedModel = 'alexnet';
let previousEntry = null;

function tag(name,text,className) {
  const node=document.createElement(name);
  if(text!==undefined) node.textContent=text;
  if(className) node.className=className;
  return node;
}
function anchor(text,href,className) {
  const node=tag('a',text,className);
  node.href=href;
  return node;
}
function setTone(node,track) {
  node.style.setProperty('--accent',track.color);
  node.style.setProperty('--tint',track.light);
}
function normalized(value) {
  return value.normalize('NFKC').toLowerCase().replace(/[\s\-_./]/g,'');
}
function searchText(model) {
  return normalized([
    model.name,model.year??'基础概念',model.hook,model.flow,model.core,model.keywords,
    ...model.tracks.map(track=>atlasTracks[track].title)
  ].join(' '));
}
const modelSearch = new Map(atlasModels.map(model=>[model.id,searchText(model)]));
function matchesPeriod(model,period) {
  return period.start===null ? model.year===null :
    model.year!==null && model.year>=period.start && model.year<=period.end;
}
function updateView() {
  const words=search.value.trim().split(/\s+/).map(normalized).filter(Boolean);
  const results=atlasModels.filter(model=>{
    const trackMatches=currentTrack==='all' || model.tracks.includes(currentTrack);
    return trackMatches && words.every(word=>modelSearch.get(model.id).includes(word));
  });
  const sections=[];
  const years=[];
  for(const period of atlasPeriods) {
    const models=results.filter(model=>matchesPeriod(model,period));
    if(!models.length) continue;
    const section=tag('section',undefined,'year-group');
    section.id='year-'+period.id;
    section.append(tag('h3',period.label),tag('p',period.text));
    const list=tag('div',undefined,'model-list');
    for(const model of models) {
      const track=atlasTracks[model.tracks[0]];
      const link=anchor(undefined,'#model-'+model.id,'model-link');
      link.id='entry-'+model.id;
      link.dataset.model=model.id;
      setTone(link,track);
      if(model.id===selectedModel) link.setAttribute('aria-current','true');
      link.append(tag('span',track.short,'model-tag'),tag('strong',model.name),tag('small',model.hook));
      list.append(link);
    }
    section.append(list); sections.push(section);
    years.push(anchor(period.label,'#year-'+period.id));
  }
  chronology.replaceChildren(...(sections.length ? sections : [
    tag('p','没有找到模型。可以改用较短的关键词，或清除任务筛选。','empty')
  ]));
  periodNav.replaceChildren(...years);
  periodNav.hidden=!years.length;
  byId('search-status').textContent=(currentTrack==='all' && words.length===0 ?
    '收录 '+atlasModels.length+' 个模型与概念' : '找到 '+results.length+' / '+atlasModels.length+' 个条目');
  for(const button of trackFilter.children) {
    button.setAttribute('aria-pressed',String(button.dataset.track===currentTrack));
  }
  const back=modelPanel.querySelector('.back');
  if(back) back.href=returnHref();
}
function returnHref() {
  if(previousEntry && byId(previousEntry)) return '#'+previousEntry;
  const visible=byId('entry-'+selectedModel);
  return visible ? '#'+visible.id : '#timeline';
}
function selectTrack(track,clear=false) {
  if(track!=='all' && !atlasTracks[track]) return;
  currentTrack=track;
  if(clear) search.value='';
  updateView();
}
for(const [key,track] of [['all',{title:'全部'}],...trackEntries]) {
  const button=tag('button',track.title,'filter-btn');
  button.type='button'; button.dataset.track=key;
  if(key!=='all') setTone(button,track);
  button.addEventListener('click',()=>selectTrack(key));
  trackFilter.append(button);
}
search.addEventListener('input',updateView);
search.addEventListener('keydown',event=>{
  if(event.key==='Enter') chronology.querySelector('.model-link')?.click();
});
byId('clear-search').addEventListener('click',()=>{
  selectTrack('all',true);
  search.focus();
});
chronology.addEventListener('click',event=>{
  const link=event.target.closest('.model-link');
  if(link) previousEntry=link.id;
});
function fact(title,text) {
  const node=tag('div',undefined,'fact');
  node.append(tag('h4',title),tag('p',text));
  return node;
}
function renderModel(id) {
  const model=modelIndex.get(id);
  if(!model) return;
  selectedModel=id;
  const track=atlasTracks[model.tracks[0]];
  modelPanel.id='model-'+id;
  modelPanel.scrollTop=0;
  setTone(modelPanel,track);
  const back=anchor('↑ 回到模型列表',returnHref(),'back');
  const meta=tag('div',undefined,'detail-meta');
  meta.append(tag('span',model.year===null ? '基础概念' : String(model.year)));
  for(const key of model.tracks) meta.append(tag('span',atlasTracks[key].title));
  const links=tag('div',undefined,'detail-links');
  const source=anchor('论文或官方资料 ↗',model.citation);
  source.target='_blank'; source.rel='noopener noreferrer';
  links.append(source,anchor('回课程看相关原理 ↗',track.course),
    anchor('加入模型对比 ↗','model-compare.html?models='+model.id));
  const related=tag('div',undefined,'detail-links related');
  for(const key of model.related) {
    const entry=modelIndex.get(key);
    if(entry) related.append(anchor(entry.name,'#model-'+key));
  }
  modelPanel.replaceChildren(back,meta,tag('h3',model.name),tag('p',model.hook,'lead'),
    architecturePreview(model.id),tag('div',model.flow,'model-flow'),fact('核心做法',model.core),
    fact('用途与学习重点',model.use),fact('对照与适用范围',model.note),links,related);
  for(const card of chronology.querySelectorAll('.model-link')) {
    if(card.dataset.model===id) card.setAttribute('aria-current','true');
    else card.removeAttribute('aria-current');
  }
}
function followModelHash() {
  const match=/^#model-([a-z0-9-]+)$/.exec(location.hash);
  if(!match || !modelIndex.has(match[1])) return;
  renderModel(match[1]);
  requestAnimationFrame(()=>{
    const bounds=modelPanel.getBoundingClientRect();
    if(innerWidth<=820 || bounds.top<0 || bounds.top>innerHeight*.55) {
      modelPanel.scrollIntoView({block:'start'});
    }
  });
}
window.addEventListener('hashchange',followModelHash);

const archDialog=byId('arch-dialog');
const stepList=byId('arch-steps');
let activeArchitecture=null;
let architectureStep=0;
let architectureTrigger=null;

function archButton(text,id,index,className) {
  const button=tag('button',text,className);
  button.type='button';
  button.dataset.openArch=id;
  button.dataset.archIndex=index;
  return button;
}

function architecturePreview(id) {
  const profile=architectureProfiles.get(id);
  const block=tag('section',undefined,'arch-preview');
  const heading=tag('div',undefined,'arch-preview-top');
  heading.append(tag('h4','可点击结构图'),archButton('逐层查看 '+profile.steps.length+' 步 ↗',id,0));
  const row=tag('div',undefined,'arch-preview-steps');
  const indices=[0,1,profile.steps.length-1];
  for(const [position,index] of indices.entries()) {
    if(position>0) {
      const separation=tag('span',position===2 && profile.steps.length>3 ? '… →' : '→');
      separation.setAttribute('aria-hidden','true');
      row.append(separation);
    }
    row.append(archButton(profile.steps[index].name,id,index));
  }
  block.append(heading,tag('p',profile.scope),row);
  return block;
}

function tensorFigure(item,label) {
  const figure=tag('figure',undefined,'arch-tensor');
  const glyph=tag('div',undefined,'arch-tensor-glyph '+item.kind);
  glyph.setAttribute('aria-hidden','true');
  if(item.side) {
    const side=Math.round(23+75*Math.sqrt(Math.min(item.side,640)/640));
    glyph.style.setProperty('--glyph-width',side+'px');
    glyph.style.setProperty('--glyph-height',Math.max(23,Math.round(side*.8))+'px');
  } else if(item.kind==='tokens' || item.kind==='text' || item.kind==='vector') {
    glyph.style.setProperty('--glyph-height',item.kind==='vector' ? '23px' : '45px');
  }
  figure.append(glyph,tag('figcaption',label),tag('strong',item.size));
  return figure;
}

function showArchitectureStep(index) {
  if(!activeArchitecture) return;
  const {steps}=activeArchitecture;
  architectureStep=Math.max(0,Math.min(steps.length-1,index));
  const stage=steps[architectureStep];
  const past=steps[architectureStep-1];
  byId('arch-stage').textContent=stage.name;
  byId('arch-count').textContent=(architectureStep+1)+' / '+steps.length;
  const plot=byId('arch-visual');
  plot.classList.toggle('solo',!past);
  const picture=tensorFigure(stage.out,past ? '当前输出' : '当前输入');
  if(past) {
    const arrow=tag('span','→','arch-arrow');
    arrow.setAttribute('aria-hidden','true');
    plot.replaceChildren(tensorFigure(past.out,'上一步结果'),arrow,picture);
  } else plot.replaceChildren(picture);
  byId('arch-explanation').textContent=stage.description;
  byId('arch-equation').textContent=stage.equation || '';
  const branches=byId('arch-branches');
  branches.hidden=stage.branches.length===0;
  branches.replaceChildren(...stage.branches.map(({name,size,note})=>{
    const box=tag('div',undefined,'arch-branch');
    box.append(tag('b',name),tag('span',size),tag('p',note));
    return box;
  }));
  byId('arch-prev').disabled=architectureStep===0;
  byId('arch-next').disabled=architectureStep===steps.length-1;
  byId('arch-live').textContent='第 '+(architectureStep+1)+' 步，'+stage.name+'，'+stage.out.size;
  for(const [i,item] of Array.from(stepList.children).entries()) {
    const button=item.firstElementChild;
    button.setAttribute('aria-pressed',String(i===architectureStep));
  }
  const active=stepList.children[architectureStep];
  if(active && stepList.scrollWidth>stepList.clientWidth) {
    const left=active.getBoundingClientRect().left-stepList.getBoundingClientRect().left;
    const right=left+active.offsetWidth;
    if(left<0) stepList.scrollLeft+=left-4;
    else if(right>stepList.clientWidth) stepList.scrollLeft+=right-stepList.clientWidth+4;
  }
}

function openArchitecture(id,index,trigger) {
  const profile=architectureProfiles.get(id);
  if(!profile) return;
  activeArchitecture=profile;
  architectureTrigger=trigger;
  byId('arch-name').textContent=profile.title;
  byId('arch-scope').textContent=profile.scope;
  byId('arch-source').href=profile.source;
  byId('arch-profile-note').textContent='C、H、W 表示通道、高度、宽度；序列尺寸通常写作 token 数 × 向量宽度。带字母的尺寸随配置或输入变化。图块用来说明形状。';
  stepList.replaceChildren(...profile.steps.map((stage,i)=>{
    const item=tag('li');
    const button=tag('button');
    button.type='button';
    const label=tag('span');
    label.append(tag('span',stage.name,'arch-step-name'),tag('span',stage.out.size,'arch-step-size'));
    button.append(tag('span',String(i+1).padStart(2,'0'),'arch-step-index'),label);
    button.addEventListener('click',()=>showArchitectureStep(i));
    item.append(button);
    return item;
  }));
  if(!archDialog.open) archDialog.showModal();
  archDialog.scrollTop=0;
  stepList.scrollLeft=0;
  showArchitectureStep(index);
}
document.addEventListener('click',event=>{
  const trigger=event.target.closest('[data-open-arch]');
  if(trigger) openArchitecture(trigger.dataset.openArch,Number(trigger.dataset.archIndex)||0,trigger);
});
byId('arch-prev').addEventListener('click',()=>showArchitectureStep(architectureStep-1));
byId('arch-next').addEventListener('click',()=>showArchitectureStep(architectureStep+1));
archDialog.addEventListener('keydown',event=>{
  if(event.key==='ArrowLeft' || event.key==='ArrowRight') {
    event.preventDefault();
    showArchitectureStep(architectureStep+(event.key==='ArrowRight' ? 1 : -1));
  }
});
archDialog.addEventListener('close',()=>{
  if(architectureTrigger?.isConnected) architectureTrigger.focus({preventScroll:true});
});

updateView();
renderModel(selectedModel);
followModelHash();
