// Public notices only. No project token, private endpoint or task payload goes to GitHub.
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const marker = 'synchro-hub-v1';
  const types = ['fabrique_corpus','etage_int4','evaluation'];
  const labels = ['Corpus','Modèle','Évaluation'];
  const repoPattern = /^[A-Za-z0-9-]+\/[A-Za-z0-9_.-]+$/;
  let notices = [], sequence = 0;
  function notice(project, description) {
    const open = project.taches.filter(t=>t.statut==='disponible');
    return {version:marker, id:project.identite.projet_id, name:project.identite.nom.slice(0,100),
      summary:description.trim().slice(0,500),
      tasks:types.map(type=>open.filter(t=>t.type===type).length)};
  }
  function parse(issue) {
    if (typeof issue?.body!=='string' || typeof issue.html_url!=='string' || issue.pull_request || issue.state!=='open') return;
    const match=/^https:\/\/github\.com\/([a-z0-9_.-]+\/[a-z0-9_.-]+)\/issues\/\d+$/i.exec(issue.html_url);
    const block=issue.body?.match(/^```json\r?\n([^\n]+)\r?\n```/m);
    if (!match || !block || block[1].length>5000) return;
    let item;
    try { item=JSON.parse(block[1]); } catch { return; }
    if(item?.version!==marker || typeof item.id!=='string' || !/^[\w-]{1,64}$/.test(item.id) ||
      typeof item.name!=='string' || !item.name.trim() || item.name.length>100 ||
      typeof item.summary!=='string' || item.summary.length>500 || !Array.isArray(item.tasks) ||
      item.tasks.length!==types.length || !item.tasks.every(x=>Number.isSafeInteger(x)&&x>=0)) return;
    return {...item,repo:match[1],link:issue.html_url};
  }
  function text(tag,value,raw=false) {
    const el=document.createElement(tag);
    if(raw)el.setAttribute('translate','no');
    el.textContent=value;
    return el;
  }
  function draw() {
    const list=$('hub-list');
    list.replaceChildren();
    const type=types.indexOf($('hub-filter').value);
    for(const n of notices.filter(n=>type<0||n.tasks[type]>0)){
      const card=document.createElement('article');
      card.className='co-note stack';
      const link=text('a','Contacter sur GitHub ↗');
      link.href=n.link;link.target='_blank';link.rel='noopener noreferrer';
      card.append(text('small',n.repo+' · '+n.id,true),text('strong',n.name,true),text('p',n.summary,true));
      const counts=document.createElement('div');
      counts.className='actions';
      n.tasks.forEach((v,i)=>{counts.append(text('span',labels[i]),text('b',String(v)));});
      card.append(counts,link);
      list.append(card);
    }
    if(!list.children.length)list.append(text('p','Aucune annonce correspondante.'));
  }
  $('hub-search').onclick=async()=>{
    const request=++sequence;
    const repo=$('hub-repo').value.trim();
    if(repo&&!repoPattern.test(repo)){
      $('hub-state').textContent='Utilise le format propriétaire/dépôt.';return;
    }
    $('hub-state').textContent='Recherche en cours…';
    $('hub-list').replaceChildren();notices=[];
    try {
      const query='"'+marker+'" in:body is:issue is:open'+(repo?' repo:'+repo:'');
      const response=await fetch('https://api.github.com/search/issues?per_page=100&sort=updated&q='+encodeURIComponent(query),
        {credentials:'omit',referrerPolicy:'no-referrer',redirect:'error',signal:AbortSignal.timeout(15000)});
      if(!response.ok)throw Error();
      const data=await response.json();
      if(request!==sequence)return;
      notices=data.items.map(parse).filter(Boolean);
      $('hub-state').textContent='Annonces publiques · les disponibilités sont à confirmer auprès du coordinateur.';
      draw();
    }catch{
      if(request===sequence)$('hub-state').textContent='GitHub indisponible ou limite de requêtes atteinte. Réessaie plus tard.';
    }
  };
  $('hub-filter').onchange=draw;
  window.synchroHub = {prepare(project) {
    const summary=$('hub-summary'), target=$('hub-target');
    if(summary.dataset.project!==project.identite.projet_id){
      summary.value='';summary.dataset.project=project.identite.projet_id;
    }
    const preview=()=>{
      const item=notice(project,summary.value);
      const body='**Synchro Hub** · '+item.name+'\n\n'+item.summary+
        '\n\nCorpus · '+item.tasks[0]+' | INT4 · '+item.tasks[1]+' | Evaluation · '+item.tasks[2]+
        '\n\nAsk to join below. Exchange credentials privately.\n\n```json\n'+JSON.stringify(item)+'\n```';
      $('hub-preview').textContent=body;
      const link=$('hub-publish');
      link.hidden=true;link.removeAttribute('href');
      const repo=target.value.trim(), token=$('collab-jeton').textContent.trim();
      if(!token||!repoPattern.test(repo)||repo.includes(token)||!item.summary||!item.tasks.some(Boolean)||
        /(?:gh[pousr]_|github_pat_|hf_|sk-|bearer\s|https?:|\/home\/|\/run\/media\/)/i.test(item.name+' '+item.summary) ||
        (item.name+' '+item.summary).includes(token))return;
      const params=new URLSearchParams({title:'[Synchro Hub] '+item.name,body});
      link.href='https://github.com/'+repo+'/issues/new?'+params;
      link.hidden=false;
    };
    target.oninput=summary.oninput=preview;
    preview();
  }};
})();
