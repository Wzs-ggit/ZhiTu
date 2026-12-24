'use strict';
const $ = id => document.getElementById(id);
const icons = {
 image:'M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2ZM3 17l5-5 4 4 4-6 5 6M10 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 1 1 3 0',
 paper:'M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8ZM14 2v6h6M8 12h8M8 16h6',
 star:'M12 2 15 8.4 22 9.4 17 14.4 18.2 21.5 12 18.1 5.8 21.5 7 14.4 2 9.4 9 8.4Z',
 folder:'M3 18V6q0-2 2-2h5l2 3h7q2 0 2 2v1M3 19l2-7h17l-2 7q-.3 1-2 1H5q-2 0-2-1',
 trash:'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7M14 10v7',
 help:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M9 9a3 3 0 1 1 4 3c-1 .5-1 1-1 2M12 17h.01',
 monitor:'M4 3h16q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V5q0-2 2-2ZM12 17v4M8 21h8',
 panel:'M4 3h16q2 0 2 2v14q0 2-2 2H4q-2 0-2-2V5q0-2 2-2ZM9 3v18',
 right:'m9 6 6 6-6 6',left:'m15 6-6 6 6 6',plus:'M5 12h14M12 5v14',
 spark:'M9 4q0 9 8 9-8 0-8 9 0-9-8-9 8 0 8-9ZM19 2v6M16 5h6M19 17v4M17 19h4',
 search:'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5',
 x:'m6 6 12 12M18 6 6 18',down:'m6 9 6 6 6-6',
 sort:'M7 4v16m-4-4 4 4 4-4M13 5h8m-8 5h6m-6 5h4',
 grid:'M3 3h7v7H3ZM14 3h7v7h-7ZM3 14h7v7H3ZM14 14h7v7h-7Z',
 list:'M8 5h13M8 12h13M8 19h13M3 5h.5M3 12h.5M3 19h.5',
 clock:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 6v6l4 2',
 copy:'M9 9h12v12H9ZM15 5V3H3v12h2',open:'M14 3h7v7M10 14 21 3M9 4H4v16h16v-5'
};
const icon = (id,size=19) => '<svg aria-hidden="true" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[id]+'"/></svg>';
document.querySelectorAll('[data-i]').forEach(e=>e.innerHTML=icon(e.dataset.i,({trash:15,right:15,down:14,spark:26,search:21})[e.dataset.i]));
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const names = {image:'图片库',paper:'论文库',star:'我的收藏'};
const prompts = {
 image:['以文搜图','描述你想找的图片，例如「海边的日落」',['吃草的斑马','雪地滑雪','街边的咖啡']],
 paper:['语义搜论文','输入研究问题、论文标题或关键词',['Transformer 的核心架构是什么？','图像分割','强化学习']],
 star:['我的收藏','按文件名筛选收藏',[]]
};
const state = {view:'image', items:[], defaults:{}, hits:null, visible:24, shown:[], search:'', busy:false,
 layouts:{image:'grid',paper:'list',star:'grid'}, current:0};
const saved = new Set(JSON.parse(localStorage.getItem('zhitu.favs')||'[]'));
let historyItems = JSON.parse(localStorage.getItem('zhitu.history')||'[]');
let timer;
function toast(text){
 $('toast').textContent=text; $('toast').hidden=false; clearTimeout(timer);
 timer=setTimeout(()=>$('toast').hidden=true,3400);
}
async function api(action,data={}){
 const res=await fetch('/api/'+action,{method:'POST',headers:{'Content-Type':'application/json','X-Zhitu':'local'},body:JSON.stringify(data)});
 if(res.status===403) throw Error('请使用本机启动地址打开应用');
 const result=await res.json();
 if(!res.ok) throw Error(result.error||'请求失败');
 return result;
}
function acceptCatalog(data){
 state.items=data.items;state.defaults=data.defaults;
 for(const r of data.rows||[]) if(r.old_id && saved.delete(r.old_id)) saved.add(r.new_id);
 persist();
}
function persist(){
 localStorage.setItem('zhitu.favs',JSON.stringify([...saved]));
 for(const kind of Object.keys(names)){
   $(kind+'Count').textContent=state.items.filter(x=>kind==='star'?saved.has(x.id):kind===x.kind).length;
 }
 $('total').textContent=state.items.length+' 个文件 · 仅此设备';
}
function showHistory(){
 localStorage.setItem('zhitu.history',JSON.stringify(historyItems));
 $('clearHistory').hidden=!historyItems.length;
 $('recent').innerHTML=historyItems.map((x,i)=>'<button data-num="'+i+'" title="'+esc(names[x.view]+' · '+x.q)+'">'+icon('clock',16)+'<span>'+esc(x.q)+'</span></button>').join('')||'<p>暂无搜索记录</p>';
}
function select(view){
 if(state.busy) return toast('正在处理，请稍候');
 if(matchMedia('(max-width:900px)').matches) document.body.classList.remove('fold');
 state.view=view;state.hits=null;state.visible=24;state.search='';
 const [heading,placeholder,examples]=prompts[view];
 $('headline').textContent=heading;$('query').value='';$('query').placeholder=placeholder;$('reset').hidden=true;
 $('title').textContent=names[view];document.title=names[view]+' · 知图';
 $('examples').innerHTML=examples.length?'试试：'+examples.map(t=>'<button>'+esc(t)+'</button>').join(''):'点击文件上的星标，即可收藏或取消收藏。';
 $('go').textContent=view==='star'?'筛选':'搜索';
 document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('on',b.dataset.view===view));
 setupSort();render();window.scrollTo(0,0);
}
function setupSort(){
 $('sort').innerHTML='<option value="default">'+(state.search?'相关度优先':'默认排序')+'</option><option value="name">文件名称</option><option value="date">最近修改</option><option value="size">文件大小</option>';
}
// Curated opening gallery for the bundled photos only. Never changes search ranking.
const cover=['404','034','605','382','599','094','315','081','030','394','520','025','471','127','529','074'];
function coverOrder(row){
 if(!/[/\\]coco128[/\\]images[/\\]train2017[/\\]000000000\d{3}\.jpg$/i.test(row.path)) return -1;
 const n=cover.indexOf(row.name.slice(-7,-4));return n<0?cover.length:n;
}
function starButton(row){
 const yes=saved.has(row.id),label=yes?'取消收藏':'收藏';
 return '<button class="fav '+(yes?'saved':'')+'" data-fav="'+row.id+'" aria-pressed="'+yes+'" aria-label="'+label+'" title="'+label+'">'+icon('star',17)+'</button>';
}
const sizeText=n=>n>=1048576?(n/1048576).toFixed(1)+' MB':Math.ceil(n/1024)+' KB';
function card(row,i){
 const pg=row.page||1;
 const score=row.score==null?'':'<span class="score">'+(row.page?'第 '+pg+' 页 · ':'')+row.score.toFixed(4)+'</span>';
 return '<article class="card '+row.kind+'"><button class="preview" data-open="'+i+'" aria-label="预览 '+esc(row.name)+'"><img loading="lazy" alt="" src="/thumb/'+row.id+'?p='+pg+'&v='+row.modified+'"></button>'+
 '<button class="details" data-open="'+i+'" title="'+esc(row.path)+'"><i>'+icon(row.kind,16)+'</i><span class="name">'+esc(row.name)+'</span>'+score+
 (row.snippet?'<span class="snippet">'+esc(row.snippet)+'</span>':'')+'<span class="meta">'+sizeText(row.size)+' · '+esc(row.path)+'</span></button>'+starButton(row)+'</article>';
}
function render(){
 const mode=state.layouts[state.view];
 for(const id of ['grid','list']) $(id).classList.toggle('on',id===mode);
 $('results').className=mode;
 let rows=state.hits?.slice()||state.items.filter(x=>state.view==='star'?saved.has(x.id):x.kind===state.view);
 if(state.view==='star'&&state.search) rows=rows.filter(r=>r.name.toLowerCase().includes(state.search.toLowerCase()));
 if($('sort').value==='name') rows.sort((a,b)=>a.name.localeCompare(b.name,'zh',{numeric:true}));
 else if($('sort').value==='date') rows.sort((a,b)=>b.modified-a.modified);
 else if($('sort').value==='size') rows.sort((a,b)=>b.size-a.size);
 else if(!state.search&&state.view==='image') rows.sort((a,b)=>coverOrder(a)-coverOrder(b));
 state.shown=rows;
 $('label').textContent=state.search?'搜索结果':({image:'全部图片',paper:'全部论文',star:'全部收藏'})[state.view];
 $('count').textContent=rows.length;$('back').hidden=!state.search;$('more').hidden=rows.length<=state.visible;
 $('results').innerHTML=rows.slice(0,state.visible).map(card).join('');
 if(!rows.length){
   const empty=state.view==='star';
   $('results').innerHTML='<div class="empty">'+icon(empty?'star':'folder',34)+'<h3>'+(state.search?'未找到相关文件':empty?'还没有收藏':'资料库是空的')+'</h3>'+
   (empty?'点击卡片右上角的星标收藏文件':'导入本地文件夹，建立索引后即可搜索。<br><button class="secondary" id="startImport">导入资料</button>')+'</div>';
 }
}
async function runSearch(q){
 if(state.busy)return;
 q=q.trim();if(!q){select(state.view);$('query').focus();return}
 $('query').value=q;$('reset').hidden=false;
 if(state.view==='star'){state.search=q;state.visible=24;render();return}
 state.busy=true;$('go').disabled=true;$('query').readOnly=true;$('sort').disabled=true;$('more').hidden=true;
 $('results').innerHTML='<div class="empty"><span class="spin"></span><h3>正在检索本地资料…</h3>首次加载模型需要一些时间</div>';
 try{
   const data=await api('search',{kind:state.view,query:q,limit:12});
   const byId=new Map(state.items.map(x=>[x.id,x]));
   state.hits=data.items.map(x=>({...byId.get(x.id),...x}));state.search=q;state.visible=24;
   historyItems=[{view:state.view,q},...historyItems.filter(x=>x.view!==state.view||x.q!==q)].slice(0,6);
   showHistory();setupSort();
 }catch(e){state.hits=null;state.search='';setupSort();toast(e.message)}
 finally{state.busy=false;$('go').disabled=false;$('query').readOnly=false;$('sort').disabled=false;render()}
}
function favorite(key){
 if(!saved.delete(key))saved.add(key);
 persist(); render();
}
const dialog=$('dialog');
function modal(title,body,viewer=false){
 dialog.className=viewer?'viewer':'';
 dialog.innerHTML='<div class="dhead"><h2>'+esc(title)+'</h2><button class="close" aria-label="关闭">'+icon('x')+'</button></div>'+body;
 dialog.querySelector('.close').onclick=()=>dialog.close();
 if(!dialog.open)dialog.showModal();
}
function viewItem(n){
 const set=state.shown, r=set[n];if(!r)return;
 state.current=n;
 const url='/file/'+r.id+(r.page?'#page='+r.page:'');
 const media=r.kind==='paper'?'<iframe src="'+url+'" title="论文预览"></iframe>':'<img src="'+url+'" alt="'+esc(r.name)+'">';
 modal(r.kind==='image'?'图片预览':'论文预览',media+'<h3>'+esc(r.name)+'</h3><p class="notice">'+esc(r.path)+'</p>'+
 (r.snippet?'<p>'+(r.page?'第 '+r.page+' 页 · ':'')+esc(r.snippet)+'</p>':'')+
 '<div class="actions"><button class="arrow" id="prev" aria-label="上一个">'+icon('left')+'</button><span>'+(n+1)+' / '+set.length+'</span><button class="arrow" id="next" aria-label="下一个">'+icon('right')+'</button>'+
 starButton(r)+'<button class="secondary" id="copy">'+icon('copy',16)+'复制路径</button><a class="primary" target="_blank" rel="noopener" href="'+url+'">'+icon('open',16)+'打开原件</a></div>',true);
 $('prev').onclick=()=>viewItem((n+set.length-1)%set.length);
 $('next').onclick=()=>viewItem((n+1)%set.length);
 $('copy').onclick=async()=>{try{await navigator.clipboard.writeText(r.path);$('copy').textContent='已复制'}catch{$('copy').textContent='请手动复制上方路径'}};
 dialog.querySelector('.fav').onclick=()=>{favorite(r.id);if(state.view==='star'){dialog.close()}else viewItem(n)};
}
$('results').onclick=e=>{
 const f=e.target.closest('[data-fav]'),o=e.target.closest('[data-open]');
 if(f)favorite(f.dataset.fav);else if(o)viewItem(Number(o.dataset.open));else if(e.target.id==='startImport')openForm(false);
};
$('menu').onclick=$('shade').onclick=()=>document.body.classList.toggle('fold');
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>select(b.dataset.view));
$('search').onsubmit=e=>{e.preventDefault();runSearch($('query').value)};
$('query').oninput=()=>{ $('reset').hidden=!$('query').value; if(!$('query').value&&state.search&&!state.busy){select(state.view);$('query').focus()} };
$('examples').onclick=e=>{if(e.target.closest('button'))runSearch(e.target.textContent)};
$('back').onclick=$('reset').onclick=()=>select(state.view);
$('recent').onclick=e=>{const b=e.target.closest('button');if(b&&!state.busy){const x=historyItems[b.dataset.num];select(x.view);runSearch(x.q)}};
$('clearHistory').onclick=()=>{historyItems=[];showHistory()};
$('sort').onchange=render;
for(const id of ['grid','list']) $(id).onclick=()=>{if(!state.busy){state.layouts[state.view]=id;render()}};
$('more').onclick=()=>{state.visible+=24;render()};
document.addEventListener('keydown',e=>{
 if(dialog.open&&e.key==='Escape'&&!state.busy){
   e.preventDefault();dialog.close();
 }else if(dialog.open&&dialog.className==='viewer'){
   if(e.key==='ArrowLeft')$('prev').click(); if(e.key==='ArrowRight')$('next').click();
 }else if(!dialog.open&&e.target.tagName!=='INPUT'){
   if(e.key==='/'){e.preventDefault();$('query').focus()}
   if(e.key==='Escape')select(state.view);
 }
});
$('help').onclick=()=>modal('使用帮助','<p><b>导入资料</b><br>选择图片或论文文件夹，系统会递归建立本地索引。文件更新后重新导入，只处理有变化的文件。</p><p><b>语义检索</b><br>按 / 聚焦搜索框，输入中英文描述，按 Enter 检索前 12 个结果。分数只用于同一次查询内排序，不是概率。按 Esc 清空检索。</p><p><b>预览与收藏</b><br>点击卡片查看原图或 PDF，左右方向键切换。星标和最近搜索保存在当前浏览器。</p><p><b>智能归档</b><br>选择单篇 PDF 或整个目录，预览主题和路径。确认后会移动原文件，并同步本地索引。</p>');

function field(id,label,hint){
 return '<label for="'+id+'">'+label+'</label><div class="field"><input id="'+id+'" placeholder="'+hint+'"><button class="secondary" type="button" data-pick="'+id+'">'+icon('folder',16)+'选择</button></div>';
}
function openForm(filing){
 if(state.busy)return toast('上一项任务仍在处理中');
 document.body.classList.remove('fold');
 const tabs=filing?['批量整理','单篇添加']:['图片文件夹','论文文件夹'];
 modal(filing?'智能归档':'导入资料','<div class="segments">'+tabs.map(t=>'<button>'+t+'</button>').join('')+'</div>'+
 '<form id="entry">'+field('src','来源路径','选择或粘贴本地路径')+
 (filing?'<label for="topics">主题（以逗号分隔）</label><input id="topics" required value="CV, NLP, Multimodal, GenAI, RL, Robotics">'+field('out','归档到（可选）','默认在原目录下按主题创建文件夹'):'')+
 '<p class="notice">'+(filing?'先预览分类和目标位置。只有确认后才会移动原文件。':'递归扫描子文件夹，跳过已索引且未变化的文件。原文件不会移动。')+'</p>'+
 '<div id="feedback" role="status"></div><div class="actions"><button class="secondary" id="cancel" type="button">取消</button><button class="primary" id="submit">'+(filing?'预览归档':'开始导入')+'</button></div></form>');
 let second=false,plan=null;
 const source=$('src'),feedback=$('feedback'),submit=$('submit');
 source.required=true;
 function invalidate(){
   plan=null;feedback.innerHTML='';submit.disabled=false;submit.textContent=filing?'预览归档':'开始导入';
 }
 $('entry').oninput=invalidate;
 const buttons=[...dialog.querySelectorAll('.segments button')];
 buttons.forEach((b,i)=>b.onclick=()=>{
   second=!!i; buttons.forEach(btn=>btn.classList.toggle('on',btn===b));
   source.value=filing?'':state.defaults[second?'paper':'image']||'';
   source.placeholder=filing&&second?'选择单篇 PDF 文件':'选择或粘贴文件夹路径'; invalidate();
 });
 buttons[!filing&&state.view==='paper'?1:0].click();
 $('cancel').onclick=()=>dialog.close();
 dialog.querySelectorAll('[data-pick]').forEach(b=>b.onclick=async()=>{
   const input=$(b.dataset.pick);
   b.disabled=true;
   try{const res=await api('pick',{file:filing&&second&&input===source});if(res.path){input.value=res.path;invalidate()}}
   catch(e){feedback.textContent=e.message}
   finally{b.disabled=false}
 });
 $('entry').onsubmit=async e=>{
   e.preventDefault();if(state.busy)return;
   const action=filing?(plan?'confirm':'preview'):'index';
   const kind=filing||second?'paper':'image';
   const data={path:source.value,kind,single:second,topics:$('topics')?.value,output:$('out')?.value,token:plan};
   state.busy=true;
   const controls=[...dialog.querySelectorAll('input,button')];
   controls.forEach(el=>el.disabled=true);
   dialog.oncancel=ev=>ev.preventDefault();
   feedback.innerHTML='<span class="spin"></span> 正在处理，首次加载模型可能需要一些时间…';
   const poll=setInterval(async()=>{
     try{const p=await api('progress');if(p.total&&state.busy)feedback.textContent='处理中 '+(p.done+1)+' / '+p.total+' · '+p.name}catch{}
   },800);
   try{
     const res=await api(action,data);
     const rows=res.rows,errors=rows.filter(r=>r.error);
     const failed=errors.map(r=>'<div class="error">'+esc(r.path)+'：'+esc(r.error)+'</div>').join('');
     if(action==='preview'){
       plan=res.token;
       const moved=rows.filter(r=>r.destination&&r.path!==r.destination).length;
       feedback.innerHTML='<b>共 '+rows.length+' 篇 · 将移动 '+moved+' 篇</b><div class="review">'+failed+rows.filter(r=>r.destination).map(r=>'<div>'+esc(r.path)+'<small>→ '+esc(r.destination)+(r.path===r.destination?'（已归档）':'')+'</small></div>').join('')+'</div>'+
        (errors.length?'<p class="error">存在无法处理的文件，请处理后重新预览。</p>':'');
       submit.textContent=plan?'确认归档 '+rows.length+' 篇':'重新预览';
     }else{
       acceptCatalog(res);state.busy=false;select(kind);
       const stats=Object.entries({indexed:'新增或更新',cached:'已跳过',moved:'已移动',unchanged:'位置不变'}).map(([k,t])=>[t,rows.filter(r=>r.status===k).length]).filter(([,n])=>n).map(([t,n])=>t+' '+n).join(' · ');
       if(errors.length||!rows.length){
         plan=null;submit.textContent=filing?'重新预览':'重新导入';
         feedback.innerHTML='<p>'+esc(stats)+(rows.length?' · 失败 '+errors.length:'未找到对应类型的文件，请检查目录。')+'</p><div class="review">'+failed+'</div>';
       }else{dialog.close();toast(stats)}
     }
   }catch(err){invalidate();feedback.innerHTML='<p class="error">'+esc(err.message)+'</p>'}
   finally{
     clearInterval(poll);state.busy=false;controls.forEach(el=>el.disabled=false);dialog.oncancel=null;
   }
 };
}
$('archive').onclick=()=>openForm(true);
$('import').onclick=()=>openForm(false);
showHistory();
api('catalog').then(data=>{acceptCatalog(data);select(state.items.length&&!Number($('imageCount').textContent)?'paper':'image')})
.catch(e=>{$('results').innerHTML='<div class="empty">'+esc(e.message)+'，请刷新重试。</div>'});
